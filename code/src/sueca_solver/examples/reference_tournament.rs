#[allow(dead_code)]
mod strategy;

use std::io;
use std::time::Instant;

use rand::{Rng, SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use strategy::{PairedDifferences, TIE_POINTS, play_legal, random_deal, team_points};
use sueca_solver::heuristic::{RolloutPolicy, select_card_with_policy};
use sueca_solver::neural::{
    BeliefDiagnostics, NeuralNet, NeuralSelectMode, PlayHistory, canonical_card,
    exact_public_marginals_for_game, rel_seat, solve_belief_pimc_serial_with_diag,
};
use sueca_solver::pimc::{
    PimcObjective, net_match_points, select_best_move,
    solve_pimc_rollout_stats_serial_legacy_with_policy,
    solve_pimc_rollout_stats_serial_with_policy,
};
use sueca_solver::simulator::SuecaSimulatorGame;

use RolloutPolicy::{FeedAndLead, HeuristicCurrent};

type Deal = (SuecaSimulatorGame, u64);

#[derive(Clone, Copy)]
enum Player<'a> {
    Heuristic(RolloutPolicy),
    Corrected(RolloutPolicy, usize),
    Legacy(RolloutPolicy, usize),
    Direct(&'a NeuralNet),
    Belief(&'a NeuralNet, usize, f64),
}

impl Player<'_> {
    fn label(self) -> String {
        match self {
            Self::Heuristic(policy) => format!("{policy:?}"),
            Self::Corrected(policy, worlds) => format!("Corrected PIMC({worlds}, {policy:?})"),
            Self::Legacy(policy, worlds) => format!("Legacy PIMC({worlds}, {policy:?})"),
            Self::Direct(_) => "NeuralDirect(QHybrid)".to_owned(),
            Self::Belief(_, worlds, beta) => {
                format!("NeuralBeliefPIMC({worlds}, beta={beta:.2}, os=1, FeedAndLead)")
            }
        }
    }

    fn select(
        self,
        game: &SuecaSimulatorGame,
        history: &PlayHistory,
        seed: u64,
    ) -> (u8, Option<BeliefDiagnostics>) {
        let legal = game.state.legal_moves();
        if legal.is_power_of_two() {
            return (legal.trailing_zeros() as u8, None);
        }
        let (stats, diagnostics) = match self {
            Self::Heuristic(policy) => {
                return (
                    select_card_with_policy(game, game.state.current_player, policy),
                    None,
                );
            }
            Self::Direct(net) => {
                return (
                    net.select_card_neural(game, history, NeuralSelectMode::QHybrid),
                    None,
                );
            }
            Self::Corrected(policy, worlds) => (
                solve_pimc_rollout_stats_serial_with_policy(game, worlds, seed, policy),
                None,
            ),
            Self::Legacy(policy, worlds) => (
                solve_pimc_rollout_stats_serial_legacy_with_policy(game, worlds, seed, policy),
                None,
            ),
            Self::Belief(net, worlds, beta) => {
                let (stats, diagnostics) = solve_belief_pimc_serial_with_diag(
                    net,
                    game,
                    history,
                    worlds,
                    seed,
                    beta,
                    1,
                    FeedAndLead,
                );
                (stats, Some(diagnostics))
            }
        };
        // Match the objective switch used by neural_eval and the teacher.
        let objective = if game.state.trick_number < 5 {
            PimcObjective::CardPoints
        } else {
            PimcObjective::StrictWin
        };
        let card =
            select_best_move(&stats, objective).expect("non-terminal state has a legal move");
        (card, diagnostics)
    }
}

fn locked_deals(rng: &mut StdRng, count: usize) -> Vec<Deal> {
    (0..count)
        .map(|_| (random_deal(rng), rng.random()))
        .collect()
}

#[derive(Default)]
struct BeliefScores {
    cards: usize,
    correct: [usize; 3],
    loss: [f64; 3],
}

impl BeliefScores {
    fn add(&mut self, owner: usize, predictions: [[f64; 3]; 3]) {
        self.cards += 1;
        for (model, probs) in predictions.into_iter().enumerate() {
            let prediction = (0..3)
                .max_by(|&a, &b| probs[a].total_cmp(&probs[b]).then_with(|| b.cmp(&a)))
                .unwrap();
            self.correct[model] += usize::from(prediction == owner);
            self.loss[model] -= probs[owner].max(f64::from(f32::MIN_POSITIVE)).ln();
        }
    }
}

fn belief_for_deal(
    net: &NeuralNet,
    (mut game, seed): Deal,
    players: [Player<'_>; 2],
) -> [BeliefScores; 2] {
    let mut history = PlayHistory::new();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut scopes = [BeliefScores::default(), BeliefScores::default()];
    while !game.state.is_terminal() {
        let ego = game.state.current_player;
        let hidden_seats = [1, 2, 3].map(|relative| rel_seat(relative, ego) as usize);
        let non_forced = game.state.trick_number < 9 && game.state.legal_moves().count_ones() > 1;
        let public = exact_public_marginals_for_game(&game, &history)
            .expect("the actual deal is feasible under its public information");
        let full = net.forward(&game, &history);
        let no_history = net.forward_without_history(&game, &history);
        for (owner, seat) in hidden_seats.into_iter().enumerate() {
            let mut hand = game.state.hands[seat];
            while hand != 0 {
                let card = hand.trailing_zeros() as usize;
                hand &= hand - 1;
                let canon = canonical_card(card as u8, game.state.trump) as usize;
                let exact = hidden_seats.map(|seat| public[card][seat]);
                assert!(exact[owner] > 0.0, "true card owner is publicly feasible");
                let predictions = [
                    exact,
                    full.belief_probs[canon].map(f64::from),
                    no_history.belief_probs[canon].map(f64::from),
                ];
                if non_forced {
                    scopes[0].add(owner, predictions);
                }
                scopes[1].add(owner, predictions);
            }
        }
        let (card, _) = players[usize::from(ego % 2)].select(&game, &history, rng.random());
        history.push(card, ego);
        play_legal(&mut game, card);
    }
    scopes
}

#[derive(Default)]
struct DealMean {
    count: usize,
    mean: f64,
    m2: f64,
}

impl DealMean {
    fn add(&mut self, value: f64) {
        self.count += 1;
        let delta = value - self.mean;
        self.mean += delta / self.count as f64;
        self.m2 += delta * (value - self.mean);
    }

    fn summary(&self) -> String {
        if self.count < 2 {
            return format!("{:.6} [n/a]", self.mean);
        }
        let half_width =
            1.96 * (self.m2.max(0.0) / (self.count - 1) as f64 / self.count as f64).sqrt();
        format!(
            "{:.6} [{:.6}, {:.6}]",
            self.mean,
            self.mean - half_width,
            self.mean + half_width,
        )
    }
}

#[derive(Default)]
struct BeliefReport {
    cards: usize,
    accuracy: [DealMean; 3],
    loss: [DealMean; 3],
    public_gain: DealMean,
    history_gain: DealMean,
}

impl BeliefReport {
    fn add(&mut self, scores: BeliefScores) {
        if scores.cards == 0 {
            return;
        }
        self.cards += scores.cards;
        let loss = scores.loss.map(|total| total / scores.cards as f64);
        for (i, &mean_loss) in loss.iter().enumerate() {
            self.accuracy[i].add(100.0 * scores.correct[i] as f64 / scores.cards as f64);
            self.loss[i].add(mean_loss);
        }
        self.public_gain.add(loss[0] - loss[1]);
        self.history_gain.add(loss[2] - loss[1]);
    }

    fn print(&self, label: &str) {
        println!(
            "  {label} ({} deals, {} unseen-card predictions)",
            self.public_gain.count, self.cards
        );
        for (i, model) in [
            "Exact public",
            "Neural full (void-masked)",
            "Neural no-history (void-masked)",
        ]
        .into_iter()
        .enumerate()
        {
            println!(
                "    {model:<32} log-loss {:<30} accuracy {:.3}%",
                self.loss[i].summary(),
                self.accuracy[i].mean,
            );
        }
        println!(
            "    Incremental log-loss improvement (public exact − neural full)  {}",
            self.public_gain.summary()
        );
        println!(
            "    GRU history gain (neural no-history − neural full)              {}",
            self.history_gain.summary()
        );
    }
}

fn run_belief_audit(net: &NeuralNet, deals: &[Deal], players: [Player<'_>; 2], label: &str) {
    let start = Instant::now();
    let scores: Vec<_> = deals
        .par_iter()
        .map(|&deal| belief_for_deal(net, deal, players))
        .collect();
    let mut reports = [BeliefReport::default(), BeliefReport::default()];
    for deal in scores {
        for (report, scope) in reports.iter_mut().zip(deal) {
            report.add(scope);
        }
    }
    println!("\n{label}");
    reports[0].print("Non-forced decisions, tricks 0–8");
    reports[1].print("All decisions, tricks 0–9");
    eprintln!("{label} | Wall clock {:.3}s", start.elapsed().as_secs_f64());
}

#[derive(Default)]
struct SearchTotals {
    decisions: usize,
    ess: f64,
    unique_worlds: usize,
}

impl SearchTotals {
    fn add(&mut self, diagnostics: BeliefDiagnostics) {
        if diagnostics.total_worlds > 0 {
            self.decisions += 1;
            self.ess += diagnostics.ess;
            self.unique_worlds += diagnostics.unique_worlds;
        }
    }

    fn merge(&mut self, other: Self) {
        self.decisions += other.decisions;
        self.ess += other.ess;
        self.unique_worlds += other.unique_worlds;
    }
}

fn play_match(
    (mut game, seed): Deal,
    players: [Player<'_>; 2],
    orientation: u8,
) -> (u8, SearchTotals) {
    let mut history = PlayHistory::new();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut totals = SearchTotals::default();
    while !game.state.is_terminal() {
        let seat = game.state.current_player;
        let player = players[usize::from((seat % 2) ^ orientation)];
        let (card, diagnostics) = player.select(&game, &history, rng.random());
        if let Some(diagnostics) = diagnostics {
            totals.add(diagnostics);
        }
        history.push(card, seat);
        play_legal(&mut game, card);
    }
    (team_points(&game.state, orientation), totals)
}

fn run_matchup(deals: &[Deal], challenger: Player<'_>, opponent: Player<'_>) {
    let start = Instant::now();
    let outcomes: Vec<_> = deals
        .par_iter()
        .map(|&deal| {
            [0, 1].map(|orientation| play_match(deal, [challenger, opponent], orientation))
        })
        .collect();

    let mut points = PairedDifferences::default();
    let mut wins = PairedDifferences::default();
    let mut losses = PairedDifferences::default();
    let mut win_margin = PairedDifferences::default();
    let mut match_points = PairedDifferences::default();
    let mut search = SearchTotals::default();
    let mut ties = 0;
    for [(a, search_a), (b, search_b)] in outcomes {
        let deal_wins = f64::from(a > TIE_POINTS) + f64::from(b > TIE_POINTS);
        let deal_losses = f64::from(a < TIE_POINTS) + f64::from(b < TIE_POINTS);
        ties += usize::from(a == TIE_POINTS) + usize::from(b == TIE_POINTS);
        points.add((f64::from(a) + f64::from(b)) / 2.0);
        wins.add(deal_wins / 2.0);
        losses.add(deal_losses / 2.0);
        win_margin.add((deal_wins - deal_losses) / 2.0);
        match_points.add((f64::from(net_match_points(a)) + f64::from(net_match_points(b))) / 2.0);
        search.merge(search_a);
        search.merge(search_b);
    }

    let n = deals.len();
    let label = format!("{} vs {}", challenger.label(), opponent.label());
    println!("\n{label} ({n} paired deals)");
    println!("  Challenger card points  {}", points.summary(n, 1.0));
    println!("  Challenger strict wins  {}%", wins.summary(n, 100.0));
    println!("  Opponent strict wins    {}%", losses.summary(n, 100.0));
    println!("  Ties                    {ties}/{}", 2 * n);
    println!(
        "  Win margin              {} pp",
        win_margin.summary(n, 100.0)
    );
    println!("  Net match points        {}", match_points.summary(n, 1.0));
    if search.decisions > 0 {
        let decisions = search.decisions as f64;
        println!(
            "  Belief PIMC diagnostics  mean ESS {:.3}, mean unique worlds {:.3} ({} searches)",
            search.ess / decisions,
            search.unique_worlds as f64 / decisions,
            search.decisions,
        );
    }
    eprintln!("{label} | Wall clock {:.3}s", start.elapsed().as_secs_f64());
}

fn main() -> io::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let usage =
        "usage: reference_tournament <weights_path> [belief_deals] [tourney_deals] [worlds] [seed]";
    let path = args.next().expect(usage);
    let mut parse = |default: u64| {
        args.next().map_or(default, |arg| {
            arg.to_str()
                .and_then(|value| value.parse().ok())
                .expect(usage)
        })
    };
    let belief_deals = usize::try_from(parse(500)).expect(usage);
    let tourney_deals = usize::try_from(parse(3_000)).expect(usage);
    let worlds = usize::try_from(parse(128)).expect(usage);
    let seed = parse(20_261_225);
    assert!(
        args.next().is_none() && belief_deals > 0 && tourney_deals > 0 && worlds > 0,
        "{usage}"
    );
    assert!(u32::try_from(worlds).is_ok(), "world count exceeds u32");

    let net = NeuralNet::load(path)?;
    let mut rng = StdRng::seed_from_u64(seed);
    let deals = locked_deals(&mut StdRng::seed_from_u64(rng.random()), tourney_deals);
    let feed = Player::Heuristic(FeedAndLead);
    let pimc32 = Player::Corrected(FeedAndLead, 32);
    let direct = Player::Direct(&net);

    println!("Sueca reference tournament | seed={seed} | worlds={worlds}");
    println!("\nMulti-population belief audit ({belief_deals} fresh deals per population)");
    println!("Log-loss in nats. Accuracy and log-loss average unseen cards within each deal.");
    println!("Log-loss intervals use deal-clustered normal 95% confidence intervals.");
    for (label, players) in [
        ("FeedAndLead self-play", [feed, feed]),
        (
            "Corrected PIMC(32, FeedAndLead) self-play",
            [pimc32, pimc32],
        ),
        ("Frozen NeuralDirect(QHybrid) self-play", [direct, direct]),
        (
            "Mixed (NeuralDirect(QHybrid) team 0 vs Corrected PIMC(32, FeedAndLead) team 1)",
            [direct, pimc32],
        ),
    ] {
        let audit_deals = locked_deals(&mut StdRng::seed_from_u64(rng.random()), belief_deals);
        run_belief_audit(&net, &audit_deals, players, label);
    }

    let corrected = Player::Corrected(FeedAndLead, worlds);
    let legacy = Player::Legacy(FeedAndLead, worlds);
    let belief = |beta| Player::Belief(&net, worlds, beta);
    println!("\nCorrected reference tournament ({tourney_deals} fresh locked deals)");
    println!("Both seat orientations per deal. Deal-clustered normal 95% confidence intervals.");
    for (challenger, opponent) in [
        (corrected, legacy),
        (
            Player::Corrected(HeuristicCurrent, worlds),
            Player::Legacy(HeuristicCurrent, worlds),
        ),
        (direct, corrected),
        (direct, legacy),
        (direct, belief(0.50)),
        (belief(0.10), corrected),
        (belief(0.25), corrected),
        (belief(0.50), corrected),
    ] {
        run_matchup(&deals, challenger, opponent);
    }
    Ok(())
}
