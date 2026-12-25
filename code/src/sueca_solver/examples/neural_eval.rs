#[allow(dead_code)]
mod strategy;

#[allow(dead_code)]
#[path = "neural_dataset.rs"]
mod dataset;

use std::fs::File;
use std::io::{self, BufReader};
use std::path::Path;
use std::time::Instant;

use dataset::{Record, hidden_owners, late_strict_win, read_header};
use rand::{Rng, SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use strategy::{PairedDifferences, TIE_POINTS, play_legal, random_deal, team_points};
use sueca_solver::heuristic::{RolloutPolicy, select_card_with_policy};
use sueca_solver::neural::{
    NeuralNet, NeuralObservation, NeuralSelectMode, PlayHistory, solve_belief_pimc_serial,
};
use sueca_solver::pimc::{
    net_match_points, select_best_move, solve_pimc_rollout_stats_serial_with_policy,
};
use sueca_solver::simulator::SuecaSimulatorGame;

const BELIEF_DEALS: usize = 500;

#[derive(Clone, Copy)]
enum Player<'a> {
    Heuristic(RolloutPolicy),
    Pimc(RolloutPolicy, usize),
    Direct(&'a NeuralNet, NeuralSelectMode),
    Belief(&'a NeuralNet, usize, f64, usize),
}

impl Player<'_> {
    fn label(self) -> String {
        match self {
            Self::Heuristic(RolloutPolicy::HeuristicCurrent) => "Heuristic(current)".to_owned(),
            Self::Heuristic(policy) => format!("{policy:?}"),
            Self::Pimc(policy, worlds) => format!("PIMC({worlds}, {policy:?})"),
            Self::Direct(_, mode) => format!("NeuralDirect({mode:?})"),
            Self::Belief(_, worlds, beta, oversample) => {
                format!(
                    "NeuralBeliefPIMC({worlds}, beta={beta:.2}, oversample={oversample}, FeedAndLead)"
                )
            }
        }
    }

    fn select_card(self, game: &SuecaSimulatorGame, history: &PlayHistory, seed: u64) -> u8 {
        let legal = game.state.legal_moves();
        if legal.is_power_of_two() {
            return legal.trailing_zeros() as u8;
        }
        let stats = match self {
            Self::Heuristic(policy) => {
                return select_card_with_policy(game, game.state.current_player, policy);
            }
            Self::Direct(net, mode) => return net.select_card_neural(game, history, mode),
            Self::Pimc(policy, worlds) => {
                solve_pimc_rollout_stats_serial_with_policy(game, worlds, seed, policy)
            }
            Self::Belief(net, worlds, beta, oversample) => solve_belief_pimc_serial(
                net,
                game,
                history,
                worlds,
                seed,
                beta,
                oversample,
                RolloutPolicy::FeedAndLead,
            ),
        };
        select_best_move(&stats, late_strict_win(game))
            .expect("non-terminal state has a legal move")
    }
}

fn play_match(
    mut game: SuecaSimulatorGame,
    challenger: Player<'_>,
    opponent: Player<'_>,
    orientation: u8,
    seed: u64,
) -> u8 {
    let mut history = PlayHistory::new();
    let mut rng = StdRng::seed_from_u64(seed);
    while !game.state.is_terminal() {
        let seat = game.state.current_player;
        let player = if seat % 2 == orientation {
            challenger
        } else {
            opponent
        };
        let card = player.select_card(&game, &history, rng.random());
        history.push(card, seat);
        play_legal(&mut game, card);
    }
    team_points(&game.state, orientation)
}

fn run_matchup(deals: &[(SuecaSimulatorGame, u64)], challenger: Player<'_>, opponent: Player<'_>) {
    let start = Instant::now();
    let outcomes: Vec<_> = deals
        .par_iter()
        .map(|&(game, seed)| {
            [0, 1].map(|orientation| play_match(game, challenger, opponent, orientation, seed))
        })
        .collect();
    let elapsed = start.elapsed();

    let mut points = PairedDifferences::default();
    let mut wins = PairedDifferences::default();
    let mut losses = PairedDifferences::default();
    let mut win_margin = PairedDifferences::default();
    let mut match_points = PairedDifferences::default();
    let mut ties = 0;
    for [a, b] in outcomes {
        let deal_wins = f64::from(a > TIE_POINTS) + f64::from(b > TIE_POINTS);
        let deal_losses = f64::from(a < TIE_POINTS) + f64::from(b < TIE_POINTS);
        ties += usize::from(a == TIE_POINTS) + usize::from(b == TIE_POINTS);
        points.add((f64::from(a) + f64::from(b)) / 2.0);
        wins.add(deal_wins / 2.0);
        losses.add(deal_losses / 2.0);
        win_margin.add((deal_wins - deal_losses) / 2.0);
        match_points.add((f64::from(net_match_points(a)) + f64::from(net_match_points(b))) / 2.0);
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
    eprintln!("{label} | Wall clock {:.3}s", elapsed.as_secs_f64());
}

#[derive(Default)]
struct BeliefStats {
    cards: usize,
    correct: [usize; 2],
    cross_entropy: [f64; 2],
}

impl BeliefStats {
    fn add(&mut self, owner: usize, probabilities: [[f32; 3]; 2]) {
        self.cards += 1;
        for (i, probs) in probabilities.into_iter().enumerate() {
            let prediction = (0..3)
                .max_by(|&a, &b| probs[a].total_cmp(&probs[b]).then_with(|| b.cmp(&a)))
                .unwrap();
            self.correct[i] += usize::from(prediction == owner);
            self.cross_entropy[i] -= f64::from(probs[owner])
                .max(f64::from(f32::MIN_POSITIVE))
                .ln();
        }
    }

    fn merge(&mut self, other: Self) {
        self.cards += other.cards;
        for i in 0..2 {
            self.correct[i] += other.correct[i];
            self.cross_entropy[i] += other.cross_entropy[i];
        }
    }

    fn print(&self, phase: &str) {
        let n = self.cards as f64;
        println!(
            "{phase:<15} {:>8} {:>11.3}% {:>12.6} {:>11.3}% {:>12.6}",
            self.cards,
            100.0 * self.correct[0] as f64 / n,
            self.cross_entropy[0] / n,
            100.0 * self.correct[1] as f64 / n,
            self.cross_entropy[1] / n,
        );
    }
}

fn belief_for_deal(net: &NeuralNet, mut game: SuecaSimulatorGame) -> [BeliefStats; 3] {
    let mut history = PlayHistory::new();
    let mut phases: [BeliefStats; 3] = Default::default();
    while !game.state.is_terminal() {
        let observation = NeuralObservation::encode(&game, &history);
        let (output, raw) = net.forward_with_unmasked_beliefs(&observation);
        let phase = match observation.trick_number {
            0..=2 => 0,
            3..=4 => 1,
            _ => 2,
        };
        let owners = hidden_owners(&game);
        let mut unseen = observation.unseen_mask;
        while unseen != 0 {
            let card = unseen.trailing_zeros() as usize;
            unseen &= unseen - 1;
            let owner = usize::from(owners[card]) - 1;
            phases[phase].add(owner, [raw[card], output.belief_probs[card]]);
        }

        let seat = game.state.current_player;
        let card = select_card_with_policy(&game, seat, RolloutPolicy::FeedAndLead);
        history.push(card, seat);
        play_legal(&mut game, card);
    }
    phases
}

fn evaluate_beliefs(net: &NeuralNet, deals: &[SuecaSimulatorGame]) {
    let start = Instant::now();
    let measurements: Vec<_> = deals
        .par_iter()
        .map(|&game| belief_for_deal(net, game))
        .collect();
    let mut phases: [BeliefStats; 3] = Default::default();
    for deal in measurements {
        for (phase, stats) in phases.iter_mut().zip(deal) {
            phase.merge(stats);
        }
    }
    println!(
        "Belief on {} held-out FeedAndLead self-play deals",
        deals.len()
    );
    println!(
        "Uniform three-seat baseline  accuracy {:.3}%, cross-entropy {:.6}",
        100.0 / 3.0,
        3.0_f64.ln()
    );
    println!(
        "{:<15} {:>8} {:>12} {:>12} {:>12} {:>12}",
        "Tricks (0–9)", "Cards", "Raw accuracy", "Raw log-loss", "Void-masked", "Mask log-loss"
    );
    let mut overall = BeliefStats::default();
    for (phase, stats) in ["Early (0–2)", "Mid (3–4)", "Late (5–9)"]
        .into_iter()
        .zip(phases)
    {
        stats.print(phase);
        overall.merge(stats);
    }
    overall.print("All");
    eprintln!(
        "Belief evaluation | Wall clock {:.3}s",
        start.elapsed().as_secs_f64()
    );
}

fn parity(weights: &Path, dataset: &Path) -> io::Result<()> {
    let net = NeuralNet::load(weights)?;
    let file = File::open(dataset)?;
    let bytes = file.metadata()?.len();
    let mut reader = BufReader::new(file);
    let count = read_header(&mut reader, bytes)?;
    for index in 0..count.min(8) {
        let record = Record::read_from(&mut reader)?;
        let output = net.forward_observation(&record.observation);
        // The training model masks illegal policy logits in its forward pass.
        let policy: [f32; 4] = std::array::from_fn(|card| {
            if record.observation.legal_mask & (1 << card) != 0 {
                output.policy_logits[card]
            } else {
                -1e9
            }
        });
        println!(
            "{}",
            serde_json::json!({
                "record": index,
                "belief0": output.belief_probs[0],
                "q_pts0_4": output.q_pts[..4],
                "q_win0_4": output.q_win_prob[..4],
            "policy0_4": policy,
                "value": [output.state_win_prob, output.state_pts_ev],
                "value4": [
                    output.state_win_prob,
                    output.state_tie_prob,
                    output.state_loss_prob,
                    output.state_pts_ev,
                ],
            })
        );
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let usage = "usage: neural_eval <weights_path> [deals] [worlds] [seed]\n       neural_eval parity <weights_path> <dataset_path>";
    let first = args.next().expect(usage);
    if first == "parity" {
        let weights = args.next().expect(usage);
        let dataset = args.next().expect(usage);
        assert!(args.next().is_none(), "{usage}");
        return parity(Path::new(&weights), Path::new(&dataset));
    }

    let mut parse = |default: u64| {
        args.next().map_or(default, |arg| {
            arg.to_str()
                .and_then(|value| value.parse().ok())
                .expect(usage)
        })
    };
    let count = usize::try_from(parse(2_000)).expect(usage);
    let worlds = usize::try_from(parse(32)).expect(usage);
    let seed = parse(941_203);
    assert!(args.next().is_none() && count > 0 && worlds > 0, "{usage}");
    assert!(
        u32::try_from(worlds).is_ok() && worlds.checked_mul(4).is_some(),
        "world count is too large"
    );

    let net = NeuralNet::load(first)?;
    let mut rng = StdRng::seed_from_u64(seed);
    let held_out: Vec<_> = (0..BELIEF_DEALS).map(|_| random_deal(&mut rng)).collect();
    let deals: Vec<_> = (0..count)
        .map(|_| (random_deal(&mut rng), rng.random()))
        .collect();
    println!("Neural Sueca evaluation | worlds={worlds} | seed={seed}");
    evaluate_beliefs(&net, &held_out);

    use RolloutPolicy::{FeedAndLead, HeuristicCurrent};
    let hybrid = Player::Direct(&net, NeuralSelectMode::QHybrid);
    let policy = Player::Direct(&net, NeuralSelectMode::Policy);
    let pimc_current = Player::Pimc(HeuristicCurrent, worlds);
    let pimc_feed = Player::Pimc(FeedAndLead, worlds);
    let belief = |beta, oversample| Player::Belief(&net, worlds, beta, oversample);
    println!("\nBoth seat orientations per deal. Deal-clustered normal 95% confidence intervals.");
    for (challenger, opponent) in [
        (hybrid, Player::Heuristic(HeuristicCurrent)),
        (hybrid, Player::Heuristic(FeedAndLead)),
        (policy, Player::Heuristic(FeedAndLead)),
        (hybrid, pimc_current),
        (hybrid, pimc_feed),
        (belief(0.25, 1), pimc_feed),
        (belief(0.50, 1), pimc_feed),
        (belief(0.50, 4), pimc_feed),
        (belief(0.50, 4), pimc_current),
    ] {
        run_matchup(&deals, challenger, opponent);
    }
    Ok(())
}
