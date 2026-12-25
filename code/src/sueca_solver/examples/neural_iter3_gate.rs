#[allow(dead_code)]
mod strategy;

use std::io;
use std::path::PathBuf;
use std::time::Instant;

use rand::{Rng, SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use strategy::{TIE_POINTS, play_legal, random_deal, team_points};
use sueca_solver::heuristic::{RolloutPolicy::FeedAndLead, select_card_with_policy};
use sueca_solver::iter3::{FastRolloutNet, PerfectCriticNet, solve_critic_depth1_pimc_serial};
use sueca_solver::neural::{
    NeuralNet, NeuralObservation, NeuralSelectMode::QHybrid, PlayHistory, canonical_card,
    exact_public_marginals_for_game, rel_seat, solve_belief_pimc_serial,
};
use sueca_solver::pimc::{
    PimcObjective, net_match_points, select_best_move, solve_pimc_rollout_stats_serial_with_policy,
};
use sueca_solver::simulator::SuecaSimulatorGame;

const POPULATION_WORLDS: usize = 32;
const ORIENTATIONS: [usize; 2] = [0, 1];
const BALANCED_SEATS: [usize; 4] = [0, 2, 1, 3];
const BELIEF_MODELS: [&str; 5] = ["Exact public", "v3_s1", "v3_s2", "v3_ctrl_s1", "v2b_s1"];

type Deal = (SuecaSimulatorGame, u64);
type MatchMetrics = [f64; 4];
type BeliefMetrics = [f64; 2];

#[derive(Clone, Copy)]
enum Player<'a> {
    Feed,
    Direct(&'a NeuralNet),
    Corrected(usize),
    Belief(&'a NeuralNet, usize, f64),
    Critic(
        &'a NeuralNet,
        &'a FastRolloutNet,
        &'a PerfectCriticNet,
        usize,
        f64,
    ),
}

impl Player<'_> {
    fn select(self, game: &SuecaSimulatorGame, history: &PlayHistory, seed: u64) -> u8 {
        let legal = game.state.legal_moves();
        if legal.is_power_of_two() {
            return legal.trailing_zeros() as u8;
        }
        let stats = match self {
            Self::Feed => {
                return select_card_with_policy(game, game.state.current_player, FeedAndLead);
            }
            Self::Direct(net) => return net.select_card_neural(game, history, QHybrid),
            Self::Corrected(worlds) => {
                solve_pimc_rollout_stats_serial_with_policy(game, worlds, seed, FeedAndLead)
            }
            Self::Belief(net, worlds, beta) => {
                solve_belief_pimc_serial(net, game, history, worlds, seed, beta, 1, FeedAndLead)
            }
            Self::Critic(net, rollout, critic, worlds, beta) => solve_critic_depth1_pimc_serial(
                net, rollout, critic, game, history, worlds, seed, beta,
            ),
        };
        let objective = if game.state.trick_number < 5 {
            PimcObjective::CardPoints
        } else {
            PimcObjective::StrictWin
        };
        select_best_move(&stats, objective).expect("non-terminal decision has a legal move")
    }
}

fn deal_subseeds(seed: u64) -> [u64; 4] {
    let mut rng = StdRng::seed_from_u64(seed);
    // Reserve distinct high bits for each pool, away from the earlier tournament's seed.
    std::array::from_fn(|i| ((i as u64 + 1) << 61) | (rng.random::<u64>() >> 3))
}

fn locked_deals(seed: u64, count: usize) -> Vec<Deal> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..count)
        .map(|_| (random_deal(&mut rng), rng.random()))
        .collect()
}

fn advance(game: &mut SuecaSimulatorGame, history: &mut PlayHistory, card: u8) {
    let seat = game.state.current_player;
    play_legal(game, card);
    history.push(card, seat);
}

#[derive(Clone, Copy)]
struct Matchup<'a> {
    focal: Player<'a>,
    partner: Player<'a>,
    opponent: Player<'a>,
    focal_seats: &'static [usize],
}

impl<'a> Matchup<'a> {
    fn teams(challenger: Player<'a>, opponent: Player<'a>) -> Self {
        Self {
            focal: challenger,
            partner: challenger,
            opponent,
            focal_seats: &ORIENTATIONS,
        }
    }

    fn balanced(focal: Player<'a>, partner: Player<'a>, opponent: Player<'a>) -> Self {
        Self {
            focal,
            partner,
            opponent,
            focal_seats: &BALANCED_SEATS,
        }
    }

    fn assignment(self, focal_seat: usize) -> [Player<'a>; 4] {
        let mut players = [self.opponent; 4];
        players[focal_seat] = self.focal;
        players[focal_seat ^ 2] = self.partner;
        players
    }

    fn outcome(self, deal: Deal) -> MatchMetrics {
        let mut sum = [0.0; 4];
        for &seat in self.focal_seats {
            let metrics = play_match(deal, self.assignment(seat), seat as u8);
            for (total, value) in sum.iter_mut().zip(metrics) {
                *total += value;
            }
        }
        sum.map(|value| value / self.focal_seats.len() as f64)
    }
}

fn play_match((mut game, seed): Deal, players: [Player<'_>; 4], focal_seat: u8) -> MatchMetrics {
    let mut history = PlayHistory::new();
    let mut rng = StdRng::seed_from_u64(seed);
    while !game.state.is_terminal() {
        let player = players[usize::from(game.state.current_player)];
        let card = player.select(&game, &history, rng.random());
        advance(&mut game, &mut history, card);
    }
    let points = team_points(&game.state, focal_seat);
    let win = f64::from(points > TIE_POINTS);
    let loss = f64::from(points < TIE_POINTS);
    [
        f64::from(points),
        win,
        win - loss,
        f64::from(net_match_points(points)),
    ]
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

    fn interval(&self, scale: f64) -> Option<[f64; 2]> {
        if self.count < 2 {
            return None;
        }
        let n = self.count as f64;
        let half_width = 1.96 * (self.m2.max(0.0) / ((n - 1.0) * n)).sqrt();
        Some([
            (self.mean - half_width) * scale,
            (self.mean + half_width) * scale,
        ])
    }

    fn summary(&self, scale: f64) -> String {
        let mean = self.mean * scale;
        match self.interval(scale) {
            Some([lower, upper]) => format!("{mean:.6} [{lower:.6}, {upper:.6}]"),
            None if self.count == 1 => format!("{mean:.6} [n/a]"),
            None => "n/a".to_owned(),
        }
    }

    fn print_upper_bar(&self, label: &str, scale: f64, bar: f64, unit: &str) {
        match self.interval(scale) {
            Some([_, upper]) => {
                let result = if upper < bar { "PASS" } else { "FAIL" };
                println!(
                    "    {label} upper 95% bound {upper:+.6} {unit} | Required < {bar:+} {unit} | {result}"
                );
            }
            None => println!("    {label} upper 95% bound < {bar:+} {unit} | n/a"),
        }
    }
}

fn add<const N: usize>(means: &mut [DealMean; N], values: [f64; N]) {
    for (mean, value) in means.iter_mut().zip(values) {
        mean.add(value);
    }
}

fn difference<const N: usize>(left: [f64; N], right: [f64; N]) -> [f64; N] {
    std::array::from_fn(|i| left[i] - right[i])
}

fn print_match(label: &str, estimates: &[DealMean; 4], paired_difference: bool) {
    println!("{label} ({} deals)", estimates[0].count);
    let win_unit = if paired_difference { " pp" } else { "%" };
    for ((metric, scale, unit), estimate) in [
        ("Card points", 1.0, ""),
        ("Strict wins", 100.0, win_unit),
        ("Win margin", 100.0, " pp"),
        ("Net match points", 1.0, ""),
    ]
    .into_iter()
    .zip(estimates)
    {
        println!("  {metric:<17} {}{unit}", estimate.summary(scale));
    }
}

fn matchup(deals: &[Deal], label: &str, matchup: Matchup<'_>) {
    let start = Instant::now();
    // Indexed collection preserves deal order for the floating-point reduction.
    let outcomes: Vec<_> = deals
        .par_iter()
        .map(|&deal| matchup.outcome(deal))
        .collect();
    let mut means = Default::default();
    for outcome in outcomes {
        add(&mut means, outcome);
    }
    print_match(label, &means, false);
    eprintln!("{label} | {:.3}s wall clock", start.elapsed().as_secs_f64());
}

fn paired_contrast(
    deals: &[Deal],
    arms: [(&str, Matchup<'_>); 2],
    gap_label: &str,
) -> [DealMean; 4] {
    let start = Instant::now();
    let outcomes: Vec<_> = deals
        .par_iter()
        .map(|&deal| arms.map(|(_, matchup)| matchup.outcome(deal)))
        .collect();
    let [mut left, mut right, mut gap] = std::array::from_fn(|_| Default::default());
    for [a, b] in outcomes {
        add(&mut left, a);
        add(&mut right, b);
        add(&mut gap, difference(a, b));
    }
    print_match(arms[0].0, &left, false);
    print_match(arms[1].0, &right, false);
    print_match(gap_label, &gap, true);
    eprintln!(
        "{gap_label} | {:.3}s wall clock",
        start.elapsed().as_secs_f64()
    );
    gap
}

#[derive(Default)]
struct BeliefScores {
    cards: usize,
    totals: [BeliefMetrics; 5],
}

impl BeliefScores {
    fn record(&mut self, owner: usize, predictions: [[f64; 3]; 5]) {
        self.cards += 1;
        for (total, probs) in self.totals.iter_mut().zip(predictions) {
            let predicted = (0..3)
                .max_by(|&a, &b| probs[a].total_cmp(&probs[b]).then_with(|| b.cmp(&a)))
                .unwrap();
            total[0] -= probs[owner].max(f64::from(f32::MIN_POSITIVE)).ln();
            total[1] += f64::from(predicted == owner);
        }
    }
}

fn audit_deal((mut game, seed): Deal, nets: [&NeuralNet; 4], player: Player<'_>) -> BeliefScores {
    let mut scores = BeliefScores::default();
    let mut history = PlayHistory::new();
    let mut rng = StdRng::seed_from_u64(seed);
    while !game.state.is_terminal() {
        if game.state.trick_number <= 8 && game.state.legal_moves().count_ones() > 1 {
            let ego = game.state.current_player;
            let seats = [1, 2, 3].map(|rel| usize::from(rel_seat(rel, ego)));
            let exact = exact_public_marginals_for_game(&game, &history)
                .expect("the actual deal is feasible under its public information");
            let observation = NeuralObservation::encode(&game, &history);
            let beliefs = nets.map(|net| net.forward_observation(&observation).belief_probs);
            for (owner, seat) in seats.into_iter().enumerate() {
                let mut hand = game.state.hands[seat];
                while hand != 0 {
                    let card = hand.trailing_zeros() as u8;
                    hand &= hand - 1;
                    let public = seats.map(|seat| exact[usize::from(card)][seat]);
                    assert!(public[owner] > 0.0, "true card owner is publicly feasible");
                    let canon = usize::from(canonical_card(card, game.state.trump));
                    let [s1, s2, ctrl_s1, v2b] =
                        std::array::from_fn(|i| beliefs[i][canon].map(f64::from));
                    scores.record(owner, [public, s1, s2, ctrl_s1, v2b]);
                }
            }
        }
        let card = player.select(&game, &history, rng.random());
        advance(&mut game, &mut history, card);
    }
    scores
}

#[derive(Default)]
struct BeliefReport {
    cards: usize,
    models: [[DealMean; 2]; 5],
    minus_public: [[DealMean; 2]; 4],
    minus_v2b: [[DealMean; 2]; 3],
}

impl BeliefReport {
    fn add(&mut self, deal: BeliefScores) {
        if deal.cards == 0 {
            return;
        }
        self.cards += deal.cards;
        let means = deal
            .totals
            .map(|total| total.map(|value| value / deal.cards as f64));
        for (estimates, values) in self.models.iter_mut().zip(means) {
            add(estimates, values);
        }
        let [public, s1, s2, ctrl_s1, v2b] = means;
        for (estimates, model) in self.minus_public.iter_mut().zip([s1, s2, ctrl_s1, v2b]) {
            add(estimates, difference(model, public));
        }
        for (estimates, model) in self.minus_v2b.iter_mut().zip([s1, s2, ctrl_s1]) {
            add(estimates, difference(model, v2b));
        }
    }

    fn print(&self, label: &str) {
        println!(
            "{label} ({} deals, {} unseen-card predictions)",
            self.models[0][0].count, self.cards
        );
        let print_row = |label, [loss, accuracy]: &[DealMean; 2], unit| {
            println!(
                "  {label:<25} log-loss {} nats | accuracy {} {unit}",
                loss.summary(1.0),
                accuracy.summary(100.0),
            );
        };
        for (i, model) in BELIEF_MODELS.into_iter().enumerate() {
            print_row(model, &self.models[i], "%");
            if i > 0 {
                print_row("Model minus exact public", &self.minus_public[i - 1], "pp");
            }
            if (1..=3).contains(&i) {
                let estimates = &self.minus_v2b[i - 1];
                print_row("Model minus v2b_s1", estimates, "pp");
                estimates[0].print_upper_bar("Log-loss delta", 1.0, 0.005, "nats");
            }
        }
    }
}

fn audit_population(deals: &[Deal], nets: [&NeuralNet; 4], label: &str, player: Player<'_>) {
    let start = Instant::now();
    let scores: Vec<_> = deals
        .par_iter()
        .map(|&deal| audit_deal(deal, nets, player))
        .collect();
    let mut report = BeliefReport::default();
    for deal in scores {
        report.add(deal);
    }
    report.print(label);
    eprintln!("{label} | {:.3}s wall clock", start.elapsed().as_secs_f64());
}

struct Tournament {
    direct_deals: usize,
    search_deals: usize,
    partner_pimc_deals: usize,
    audit_deals: usize,
    worlds: usize,
    beta: f64,
    seed: u64,
}

impl Tournament {
    fn run(
        self,
        [v1, v2b, ctrl_s1, ctrl_s2, s1, s2]: [&NeuralNet; 6],
        rollout: &FastRolloutNet,
        critic: &PerfectCriticNet,
    ) {
        let start = Instant::now();
        let Self {
            direct_deals,
            search_deals,
            partner_pimc_deals,
            audit_deals,
            worlds,
            beta,
            seed,
        } = self;
        let [direct_seed, search_seed, partner_seed, audit_seed] = deal_subseeds(seed);
        let direct = locked_deals(direct_seed, direct_deals);
        let search = locked_deals(search_seed, search_deals);
        let partner_pimc = locked_deals(partner_seed, partner_pimc_deals);
        let audit = locked_deals(audit_seed, audit_deals);

        let [
            v1_direct,
            v2b_direct,
            ctrl_s1_direct,
            ctrl_s2_direct,
            s1_direct,
            s2_direct,
        ] = [v1, v2b, ctrl_s1, ctrl_s2, s1, s2].map(Player::Direct);
        let corrected = Player::Corrected(worlds);
        let corrected32 = Player::Corrected(POPULATION_WORLDS);
        let [v1_belief, v2b_belief, s1_belief] =
            [v1, v2b, s1].map(|net| Player::Belief(net, worlds, beta));
        let [v2b_critic, s1_critic] =
            [v2b, s1].map(|net| Player::Critic(net, rollout, critic, worlds, beta));

        println!(
            "Astra Iteration 3 promotion gates | seed={seed} | direct_deals={direct_deals} | search_deals={search_deals} | partner_pimc_deals={partner_pimc_deals} | audit_deals={audit_deals} | worlds={worlds} | beta={beta}"
        );
        println!(
            "Team matchups play both orientations per deal. All intervals are deal-clustered normal 95% confidence intervals."
        );

        println!("\nGate 1 · Direct improvement");
        for (label, challenger, opponent) in [
            ("v3_s1 QHybrid vs v2b_s1 QHybrid", s1_direct, v2b_direct),
            ("v3_s2 QHybrid vs v2b_s1 QHybrid", s2_direct, v2b_direct),
            ("v3_s1 QHybrid vs v1 QHybrid", s1_direct, v1_direct),
            ("v3_s2 QHybrid vs v1 QHybrid", s2_direct, v1_direct),
        ] {
            matchup(&direct, label, Matchup::teams(challenger, opponent));
        }

        println!("\nGate 2 · Escape from heuristic bias");
        println!("Each v3 seed faces its matched 640k control.");
        for (label, challenger, opponent) in [
            (
                "v3_s1 QHybrid vs v3_ctrl_s1 QHybrid",
                s1_direct,
                ctrl_s1_direct,
            ),
            (
                "v3_s2 QHybrid vs v3_ctrl_s2 QHybrid",
                s2_direct,
                ctrl_s2_direct,
            ),
            (
                "v3_ctrl_s1 QHybrid vs v2b_s1 QHybrid",
                ctrl_s1_direct,
                v2b_direct,
            ),
        ] {
            matchup(&direct, label, Matchup::teams(challenger, opponent));
        }
        let corrected_label = format!("Corrected PIMC({worlds}, FeedAndLead)");
        let v2b_belief_label = format!("v2b_s1 Belief({worlds}, {beta}, FeedAndLead)");
        for (label, challenger, opponent) in [
            (
                format!("v3_s1 QHybrid vs {corrected_label}"),
                s1_direct,
                corrected,
            ),
            (
                format!("v3_ctrl_s1 QHybrid vs {corrected_label}"),
                ctrl_s1_direct,
                corrected,
            ),
            (
                format!("v3_s1 QHybrid vs {v2b_belief_label}"),
                s1_direct,
                v2b_belief,
            ),
        ] {
            matchup(&partner_pimc, &label, Matchup::teams(challenger, opponent));
        }

        println!("\nGate 3 · Teacher improvement");
        for (deals, label, challenger, opponent) in [
            (
                search.as_slice(),
                format!("CriticDepth1PIMC(v2b_s1, {worlds}, {beta}) vs {v2b_belief_label}"),
                v2b_critic,
                v2b_belief,
            ),
            (
                search.as_slice(),
                format!(
                    "CriticDepth1PIMC(v2b_s1, {worlds}, {beta}) vs v1 Belief({worlds}, {beta}, FeedAndLead)"
                ),
                v2b_critic,
                v1_belief,
            ),
            (
                partner_pimc.as_slice(),
                format!("CriticDepth1PIMC(v3_s1, {worlds}, {beta}) vs {v2b_belief_label}"),
                s1_critic,
                v2b_belief,
            ),
            (
                partner_pimc.as_slice(),
                format!("v3_s1 Belief({worlds}, {beta}, FeedAndLead) vs {v2b_belief_label}"),
                s1_belief,
                v2b_belief,
            ),
        ] {
            matchup(deals, &label, Matchup::teams(challenger, opponent));
        }

        println!("\nGate 4 · Partner diversity against v2b_s1 opponents");
        println!("Each focal player plays all four seats per deal.");
        for (label, partner, deals) in [
            ("FeedAndLead", Player::Feed, direct.as_slice()),
            (
                "Corrected PIMC(32, FeedAndLead)",
                corrected32,
                partner_pimc.as_slice(),
            ),
            ("Independent v3_s2 QHybrid", s2_direct, direct.as_slice()),
        ] {
            paired_contrast(
                deals,
                [
                    (
                        &format!("v3_s1 with {label}"),
                        Matchup::balanced(s1_direct, partner, v2b_direct),
                    ),
                    (
                        &format!("v2b_s1 with {label}"),
                        Matchup::balanced(v2b_direct, partner, v2b_direct),
                    ),
                ],
                &format!("Paired v3_s1 minus v2b_s1 with {label}"),
            );
        }

        println!("\nGate 5 · Anti-convention cross-play vs self-play");
        let gap = paired_contrast(
            &direct,
            [
                (
                    "(v3_s1, v3_s1) self-play vs (v2b_s1, v2b_s1)",
                    Matchup::teams(s1_direct, v2b_direct),
                ),
                (
                    "(v3_s1, v3_s2) cross-play vs (v2b_s1, v2b_s1)",
                    Matchup::balanced(s1_direct, s2_direct, v2b_direct),
                ),
            ],
            "Paired self-play minus cross-play gap",
        );
        gap[2].print_upper_bar("Win margin gap", 100.0, 1.5, "pp");

        println!("\nGate 6 · Belief audit, non-forced decisions on tricks 0–8");
        println!(
            "Log-loss and accuracy are scored on actual hidden owners and averaged within deal."
        );
        let v2b_population_label = format!("v2b_s1 Belief(32, {beta}, FeedAndLead) self-play");
        for (label, player) in [
            ("v1 Direct self-play", v1_direct),
            ("Corrected PIMC(32, FeedAndLead) self-play", corrected32),
            ("v2b_s1 Direct self-play", v2b_direct),
            (
                &v2b_population_label,
                Player::Belief(v2b, POPULATION_WORLDS, beta),
            ),
        ] {
            audit_population(&audit, [s1, s2, ctrl_s1, v2b], label, player);
        }
        eprintln!(
            "Promotion gates | {:.3}s wall clock",
            start.elapsed().as_secs_f64()
        );
    }
}

const USAGE: &str = "usage: neural_iter3_gate <v1> <v2b_s1> <v3_ctrl_s1> <v3_ctrl_s2> <v3_s1> <v3_s2> <rollout_net> <critic_net> [direct_deals=10000] [search_deals=10000] [partner_pimc_deals=3000] [audit_deals=1000] [worlds=128] [beta=0.50] [seed=20261310]";

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

struct Args(std::iter::Peekable<std::iter::Skip<std::env::ArgsOs>>);

impl Args {
    fn path(&mut self, name: &str) -> io::Result<PathBuf> {
        self.0
            .next()
            .map(PathBuf::from)
            .ok_or_else(|| invalid(format!("missing {name}\n{USAGE}")))
    }

    fn number<T: std::str::FromStr>(&mut self, name: &str, default: T) -> io::Result<T> {
        self.0.next().map_or(Ok(default), |arg| {
            arg.to_str()
                .and_then(|value| value.parse().ok())
                .ok_or_else(|| invalid(format!("invalid {name}")))
        })
    }

    fn positive(&mut self, name: &str, default: u32) -> io::Result<usize> {
        let value = self.number(name, default)?;
        if value == 0 {
            return Err(invalid(format!("{name} must be positive")));
        }
        Ok(value as usize)
    }
}

fn main() -> io::Result<()> {
    let mut args = Args(std::env::args_os().skip(1).peekable());
    if matches!(
        args.0.peek().and_then(|arg| arg.to_str()),
        Some("-h" | "--help")
    ) {
        println!("{USAGE}");
        return Ok(());
    }

    let [v1, v2b, ctrl_s1, ctrl_s2, s1, s2] = [
        args.path("v1")?,
        args.path("v2b_s1")?,
        args.path("v3_ctrl_s1")?,
        args.path("v3_ctrl_s2")?,
        args.path("v3_s1")?,
        args.path("v3_s2")?,
    ];
    let rollout = args.path("rollout_net")?;
    let critic = args.path("critic_net")?;
    let tournament = Tournament {
        direct_deals: args.positive("direct_deals", 10_000)?,
        search_deals: args.positive("search_deals", 10_000)?,
        partner_pimc_deals: args.positive("partner_pimc_deals", 3000)?,
        audit_deals: args.positive("audit_deals", 1000)?,
        worlds: args.positive("worlds", 128)?,
        beta: args.number("beta", 0.50)?,
        seed: args.number("seed", 20_261_310)?,
    };
    if !tournament.beta.is_finite() || tournament.beta < 0.0 {
        return Err(invalid("beta must be finite and nonnegative"));
    }
    if args.0.next().is_some() {
        return Err(invalid(format!("unexpected argument\n{USAGE}")));
    }
    tournament.run(
        [
            &NeuralNet::load(v1)?,
            &NeuralNet::load(v2b)?,
            &NeuralNet::load(ctrl_s1)?,
            &NeuralNet::load(ctrl_s2)?,
            &NeuralNet::load(s1)?,
            &NeuralNet::load(s2)?,
        ],
        &FastRolloutNet::load(rollout)?,
        &PerfectCriticNet::load(critic)?,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_seat_balanced_partner_assignments_cover_all_seats() {
        let net = NeuralNet::new_zeros();
        let matchup = Matchup::balanced(Player::Feed, Player::Corrected(32), Player::Direct(&net));
        let mut focal_counts = [0; 4];
        for &seat in matchup.focal_seats {
            let assignment = matchup.assignment(seat);
            for (i, player) in assignment.into_iter().enumerate() {
                match player {
                    Player::Feed => {
                        assert_eq!(i, seat);
                        focal_counts[i] += 1;
                    }
                    Player::Corrected(32) => assert_eq!(i, seat ^ 2),
                    Player::Direct(_) => assert_ne!(i % 2, seat % 2),
                    _ => panic!("unexpected player at seat {i}"),
                }
            }
        }
        assert_eq!(focal_counts, [1; 4]);
    }

    #[test]
    fn paired_belief_delta_is_zero_for_identical_models() {
        let s1 = NeuralNet::new_zeros();
        let v2b = NeuralNet::new_zeros();
        let mut report = BeliefReport::default();
        for deal in locked_deals(42, 2) {
            report.add(audit_deal(deal, [&s1, &s1, &s1, &v2b], Player::Feed));
        }
        let [loss, accuracy] = &report.minus_v2b[0];
        assert_eq!(loss.mean, 0.0);
        assert_eq!(loss.interval(1.0), Some([0.0, 0.0]));
        assert_eq!(accuracy.interval(100.0), Some([0.0, 0.0]));
    }
}
