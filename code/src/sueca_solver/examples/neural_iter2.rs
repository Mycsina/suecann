#[allow(dead_code)]
mod strategy;

// Include the original dataset implementation so both examples use the same encoder.
#[allow(dead_code)]
#[path = "."]
mod dataset {
    include!("neural_dataset.rs");

    use sueca_solver::pimc::PimcMoveStats;

    pub(super) fn single_record(
        game: &SuecaSimulatorGame,
        history: &PlayHistory,
        final_own_points: u8,
        stats: Vec<PimcMoveStats>,
    ) -> Record {
        let observation = NeuralObservation::encode(game, history);
        let hidden_owner = hidden_owners(game);
        let trump = game.state.trump;
        let best = select_best_move(&stats, late_strict_win(game))
            .expect("sampled decision has a legal move");
        let mut q_points = [0.0; 40];
        let mut q_win = [0.0; 40];
        for stat in stats {
            let card = usize::from(canonical_card(stat.card, trump));
            q_points[card] = (stat.points_ev / 120.0) as f32;
            q_win[card] = stat.strict_win_prob as f32;
        }
        Record {
            observation,
            best_card: canonical_card(best, trump),
            final_own_points,
            final_win: u8::from(final_own_points > TIE_POINTS),
            hidden_owner,
            q_points,
            q_win,
        }
    }

    pub(super) fn matched_records(
        game: &SuecaSimulatorGame,
        history: &PlayHistory,
        final_own_points: u8,
        stats: [Vec<PimcMoveStats>; 2],
    ) -> [Record; 2] {
        stats.map(|s| single_record(game, history, final_own_points, s))
    }

    pub(super) struct DatasetWriter(BufWriter<File>);

    impl DatasetWriter {
        pub(super) fn create(path: &std::path::Path) -> io::Result<Self> {
            let mut writer = BufWriter::new(File::create_new(path)?);
            write_header(&mut writer, 0)?;
            Ok(Self(writer))
        }

        pub(super) fn write(&mut self, record: &Record) -> io::Result<()> {
            self.0.write_all(&record.to_bytes())
        }

        pub(super) fn finish(mut self, count: u32) -> io::Result<()> {
            self.0.seek(SeekFrom::Start(COUNT_OFFSET))?;
            self.0.write_all(&count.to_le_bytes())?;
            self.0.flush()
        }
    }

    #[cfg(test)]
    #[test]
    fn matched_records_round_trip() {
        let game = random_deal(&mut StdRng::seed_from_u64(42));
        let history = PlayHistory::new();
        let stats = |offset: u32| {
            let cards = game.state.legal_moves();
            let card = (0..40)
                .filter(|&card| cards & (1 << card) != 0)
                .nth(offset as usize)
                .unwrap();
            vec![PimcMoveStats {
                card,
                worlds: 1,
                points_ev: 60.0 + f64::from(offset),
                points_se: 0.0,
                strict_win_prob: f64::from(offset),
                tie_prob: 0.0,
                match_points_ev: -1.0 + 2.0 * f64::from(offset),
            }]
        };
        let [control, neural] = matched_records(&game, &history, 71, [stats(0), stats(1)]);
        let mut bytes = Vec::new();
        write_header(&mut bytes, 2).unwrap();
        let c = control.to_bytes();
        let n = neural.to_bytes();
        assert_eq!(RECORD_BYTES, 487);
        assert_eq!(&c[..85], &n[..85]);
        assert_ne!(c[85], n[85]);
        assert_eq!(&c[86..167], &n[86..167]);
        assert_ne!(&c[167..327], &n[167..327]);
        assert_ne!(&c[327..487], &n[327..487]);
        bytes.extend(c);
        bytes.extend(n);
        let mut input = bytes.as_slice();
        assert_eq!(read_header(&mut input, bytes.len() as u64).unwrap(), 2);
        assert_eq!(Record::read_from(&mut input).unwrap(), control);
        assert_eq!(Record::read_from(&mut input).unwrap(), neural);
        assert!(input.is_empty());
    }
}

use std::ffi::OsString;
use std::io;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use rayon::prelude::*;
use strategy::{TIE_POINTS, play_legal, random_deal, team_points};
use sueca_solver::heuristic::{RolloutPolicy::FeedAndLead, select_card_with_policy};
use sueca_solver::neural::{
    NeuralNet, NeuralObservation, NeuralSelectMode::QHybrid, PlayHistory, canonical_card,
    exact_public_marginals_for_game, rel_seat, solve_belief_pimc_serial,
    solve_neural_depth1_pimc_serial, solve_neural_rollout_pimc_serial,
};
use sueca_solver::pimc::{
    PimcMoveStats, net_match_points, select_best_move, solve_pimc_rollout_stats_serial_with_policy,
};
use sueca_solver::simulator::SuecaSimulatorGame;

const BETA: f64 = 0.50;
const POPULATION_WORLDS: usize = 32;
const AUDIT_DEALS: usize = 500;

type Deal = (SuecaSimulatorGame, u64);
type Metrics = [f64; 4];

#[derive(Clone, Copy)]
enum Continuation {
    Rollout,
    Depth1,
}

impl Continuation {
    fn label(self) -> &'static str {
        match self {
            Self::Rollout => "rollout",
            Self::Depth1 => "depth1",
        }
    }

    fn solve(
        self,
        net: &NeuralNet,
        game: &SuecaSimulatorGame,
        history: &PlayHistory,
        worlds: usize,
        seed: u64,
    ) -> Vec<PimcMoveStats> {
        let solve = match self {
            Self::Rollout => solve_neural_rollout_pimc_serial,
            Self::Depth1 => solve_neural_depth1_pimc_serial,
        };
        solve(net, game, history, worlds, seed, BETA, QHybrid)
    }
}

#[derive(Clone, Copy)]
enum Player<'a> {
    Feed,
    Corrected(usize),
    Direct(&'a NeuralNet),
    Belief(&'a NeuralNet, usize),
    NeuralSearch(&'a NeuralNet, usize, Continuation),
}

type Lineup<'a> = [Player<'a>; 4];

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
            Self::Belief(net, worlds) => {
                solve_belief_pimc_serial(net, game, history, worlds, seed, BETA, 1, FeedAndLead)
            }
            Self::NeuralSearch(net, worlds, mode) => mode.solve(net, game, history, worlds, seed),
        };
        select_best_move(&stats, dataset::late_strict_win(game))
            .expect("non-terminal decision has a legal move")
    }
}

fn locked_deals(rng: &mut StdRng, count: usize) -> Vec<Deal> {
    (0..count)
        .map(|_| (random_deal(rng), rng.random()))
        .collect()
}

fn advance(game: &mut SuecaSimulatorGame, history: &mut PlayHistory, card: u8) {
    let seat = game.state.current_player;
    play_legal(game, card);
    history.push(card, seat);
}

fn sample_eligible(game: &SuecaSimulatorGame) -> bool {
    game.state.trick_number < 9 && game.state.legal_moves().count_ones() >= 2
}

fn score(points: u8) -> Metrics {
    let win = f64::from(points > TIE_POINTS);
    let loss = f64::from(points < TIE_POINTS);
    [
        f64::from(points),
        win,
        win - loss,
        f64::from(net_match_points(points)),
    ]
}

fn play_match(
    (mut game, seed): Deal,
    players: Lineup<'_>,
    orientation: u8,
    measure: bool,
) -> (Metrics, DecisionTiming) {
    let mut history = PlayHistory::new();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut timing = DecisionTiming::default();
    while !game.state.is_terminal() {
        let player = players[usize::from(game.state.current_player ^ orientation)];
        let decision_seed = rng.random();
        let start = measure.then(Instant::now);
        let card = player.select(&game, &history, decision_seed);
        if let Some(start) = start {
            timing.elapsed += start.elapsed();
        }
        timing.count += 1;
        advance(&mut game, &mut history, card);
    }
    (score(team_points(&game.state, orientation)), timing)
}

#[derive(Default)]
struct DecisionTiming {
    count: usize,
    elapsed: Duration,
}

impl DecisionTiming {
    fn add(&mut self, other: Self) {
        self.count += other.count;
        self.elapsed += other.elapsed;
    }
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

    fn summary(&self, scale: f64) -> String {
        if self.count == 0 {
            return "n/a".to_owned();
        }
        let mean = scale * self.mean;
        if self.count == 1 {
            return format!("{mean:.6} [n/a]");
        }
        let n = self.count as f64;
        let half_width = 1.96 * scale * (self.m2.max(0.0) / ((n - 1.0) * n)).sqrt();
        format!(
            "{mean:.6} [{:.6}, {:.6}]",
            mean - half_width,
            mean + half_width
        )
    }
}

#[derive(Default)]
struct MatchReport {
    metrics: [DealMean; 4],
    timing: DecisionTiming,
}

impl MatchReport {
    fn add(&mut self, values: Metrics) {
        for (estimate, value) in self.metrics.iter_mut().zip(values) {
            estimate.add(value);
        }
    }

    fn print(&self, label: &str, difference: bool) {
        let n = self.metrics[0].count;
        let win_unit = if difference { "pp" } else { "%" };
        println!("{label} ({n} paired deals)");
        for ((metric, scale, unit), estimate) in [
            ("Card points", 1.0, ""),
            ("Strict wins", 100.0, win_unit),
            ("Win margin", 100.0, "pp"),
            ("Net match points", 1.0, ""),
        ]
        .into_iter()
        .zip(&self.metrics)
        {
            println!("  {metric:<17} {}{unit}", estimate.summary(scale));
        }
    }
}

fn paired_outcome(deal: Deal, lineup: Lineup<'_>, measure: bool) -> (Metrics, DecisionTiming) {
    let [(a, mut timing), (b, timing_b)] =
        [0, 1].map(|orientation| play_match(deal, lineup, orientation, measure));
    timing.add(timing_b);
    (std::array::from_fn(|i| (a[i] + b[i]) / 2.0), timing)
}

fn matchup(deals: &[Deal], label: &str, lineup: Lineup<'_>, measure: bool) {
    let start = Instant::now();
    let outcomes: Vec<_> = deals
        .par_iter()
        .map(|&deal| paired_outcome(deal, lineup, measure))
        .collect();
    let mut report = MatchReport::default();
    for (outcome, timing) in outcomes {
        report.add(outcome);
        report.timing.add(timing);
    }
    report.print(label, false);
    if measure {
        let count = report.timing.count;
        let ms = 1000.0 * report.timing.elapsed.as_secs_f64() / count as f64;
        eprintln!(
            "{label} | {count} decisions | {ms:.6} mean ms/decision | {:.3}s wall clock",
            start.elapsed().as_secs_f64()
        );
    }
}

fn paired_contrast(deals: &[Deal], arms: [(&str, Lineup<'_>); 2], difference_label: &str) {
    let outcomes: Vec<_> = deals
        .par_iter()
        .map(|&deal| arms.map(|(_, lineup)| paired_outcome(deal, lineup, false).0))
        .collect();
    let [mut left, mut right, mut difference] = std::array::from_fn(|_| MatchReport::default());
    for [a, b] in outcomes {
        left.add(a);
        right.add(b);
        difference.add(std::array::from_fn(|i| a[i] - b[i]));
    }
    left.print(arms[0].0, false);
    right.print(arms[1].0, false);
    difference.print(difference_label, true);
}

fn teams<'a>(challenger: Player<'a>, opponent: Player<'a>) -> Lineup<'a> {
    [challenger, opponent, challenger, opponent]
}

fn compare_search(
    net: &NeuralNet,
    n_deals: usize,
    neural_worlds: usize,
    ref_worlds: usize,
    seed: u64,
) {
    let deals = locked_deals(&mut StdRng::seed_from_u64(seed), n_deals);
    let rollout = Player::NeuralSearch(net, neural_worlds, Continuation::Rollout);
    let depth1 = Player::NeuralSearch(net, neural_worlds, Continuation::Depth1);
    let belief = Player::Belief(net, ref_worlds);
    let direct = Player::Direct(net);
    println!(
        "Compare search | seed={seed} | neural_worlds={neural_worlds} | ref_worlds={ref_worlds} | beta={BETA:.2}"
    );
    println!("Both seat orientations per deal. Deal-clustered normal 95% confidence intervals.");
    for (name, challenger, opponent_name, opponent) in [
        (
            "NeuralRolloutPIMC",
            rollout,
            "NeuralBeliefPIMC(FeedAndLead)",
            belief,
        ),
        (
            "NeuralDepth1PIMC",
            depth1,
            "NeuralBeliefPIMC(FeedAndLead)",
            belief,
        ),
        (
            "NeuralRolloutPIMC",
            rollout,
            "NeuralDirect(QHybrid)",
            direct,
        ),
        ("NeuralDepth1PIMC", depth1, "NeuralDirect(QHybrid)", direct),
    ] {
        matchup(
            &deals,
            &format!("{name} vs {opponent_name}"),
            teams(challenger, opponent),
            true,
        );
    }
}

struct MatchedGenerator<'a> {
    net: &'a NeuralNet,
    samples: usize,
    control_worlds: usize,
    neural_worlds: usize,
    mode: Continuation,
}

impl MatchedGenerator<'_> {
    fn generate_deal(&self, deal_idx: usize, seed: u64) -> Vec<[dataset::Record; 2]> {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut game = random_deal(&mut rng);
        let mut history = PlayHistory::new();
        let mut decisions = Vec::new();
        let direct = Player::Direct(self.net);
        let corrected = Player::Corrected(POPULATION_WORLDS);
        let players = match deal_idx % 10 {
            0..=3 => [direct, direct],
            4..=5 => [direct, corrected],
            6..=7 => [corrected, corrected],
            _ => [direct, Player::Feed],
        };
        while !game.state.is_terminal() {
            if sample_eligible(&game) {
                decisions.push((game, history));
            }
            let player = players[usize::from(game.state.current_player % 2)];
            let card = player.select(&game, &history, rng.random());
            advance(&mut game, &mut history, card);
        }

        decisions.shuffle(&mut rng);
        decisions.truncate(self.samples);
        decisions.sort_unstable_by_key(|(_, history)| history.len);
        decisions
            .into_iter()
            .map(|(decision, history)| {
                let q_seed = rng.random();
                let control = solve_belief_pimc_serial(
                    self.net,
                    &decision,
                    &history,
                    self.control_worlds,
                    q_seed,
                    BETA,
                    1,
                    FeedAndLead,
                );
                let neural =
                    self.mode
                        .solve(self.net, &decision, &history, self.neural_worlds, q_seed);
                let final_points = team_points(&game.state, decision.state.current_player);
                dataset::matched_records(&decision, &history, final_points, [control, neural])
            })
            .collect()
    }

    fn generate_belief_deal(&self, deal_idx: usize, seed: u64) -> Vec<dataset::Record> {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut game = random_deal(&mut rng);
        let mut history = PlayHistory::new();
        let mut decisions = Vec::new();
        let direct = Player::Direct(self.net);
        let corrected = Player::Corrected(POPULATION_WORLDS);
        let players = match deal_idx % 10 {
            0..=3 => [direct, direct],
            4..=5 => [direct, corrected],
            6..=7 => [corrected, corrected],
            _ => [direct, Player::Feed],
        };
        while !game.state.is_terminal() {
            if sample_eligible(&game) {
                decisions.push((game, history));
            }
            let player = players[usize::from(game.state.current_player % 2)];
            let card = player.select(&game, &history, rng.random());
            advance(&mut game, &mut history, card);
        }

        decisions.shuffle(&mut rng);
        decisions.truncate(self.samples);
        decisions.sort_unstable_by_key(|(_, history)| history.len);
        decisions
            .into_iter()
            .map(|(decision, history)| {
                let q_seed = rng.random();
                let stats = solve_belief_pimc_serial(
                    self.net,
                    &decision,
                    &history,
                    self.control_worlds,
                    q_seed,
                    BETA,
                    1,
                    FeedAndLead,
                );
                let final_points = team_points(&game.state, decision.state.current_player);
                dataset::single_record(&decision, &history, final_points, stats)
            })
            .collect()
    }

    fn write_belief(&self, path: PathBuf, deals: usize, seed: u64) -> io::Result<()> {
        if !deals
            .checked_mul(self.samples.min(36))
            .is_some_and(|count| u32::try_from(count).is_ok())
        {
            return Err(invalid("potential record count exceeds u32"));
        }
        let mut out = dataset::DatasetWriter::create(&path)?;
        let start = Instant::now();
        let mut rng = StdRng::seed_from_u64(seed);
        let mut count = 0u32;
        for first in (0..deals).step_by(256) {
            let seeds: Vec<u64> = (first..(first + 256).min(deals))
                .map(|_| rng.random())
                .collect();
            let records: Vec<_> = seeds
                .par_iter()
                .enumerate()
                .map(|(offset, &seed)| self.generate_belief_deal(first + offset, seed))
                .collect();
            for rec in records.iter().flatten() {
                out.write(rec)?;
                count += 1;
            }
        }
        out.finish(count)?;
        println!(
            "Wrote {count} belief-PIMC SUECADS1 records from {deals} deals | worlds={} | beta={BETA:.2} | seed={seed}",
            self.control_worlds,
        );
        eprintln!(
            "Belief generation | {:.3}s wall clock",
            start.elapsed().as_secs_f64()
        );
        Ok(())
    }

    fn write(&self, paths: [PathBuf; 2], deals: usize, seed: u64) -> io::Result<()> {
        if paths[0] == paths[1] {
            return Err(invalid("control and neural output paths must be distinct"));
        }
        if !deals
            .checked_mul(self.samples.min(36))
            .is_some_and(|count| u32::try_from(count).is_ok())
        {
            return Err(invalid("potential record count exceeds u32"));
        }
        let mut control = dataset::DatasetWriter::create(&paths[0])?;
        let mut neural = dataset::DatasetWriter::create(&paths[1])?;
        let start = Instant::now();
        let mut rng = StdRng::seed_from_u64(seed);
        let mut count = 0u32;
        // Bound memory use without changing any deal's seed or output position.
        for first in (0..deals).step_by(256) {
            let seeds: Vec<u64> = (first..(first + 256).min(deals))
                .map(|_| rng.random())
                .collect();
            let records: Vec<_> = seeds
                .par_iter()
                .enumerate()
                .map(|(offset, &seed)| self.generate_deal(first + offset, seed))
                .collect();
            for [c, n] in records.iter().flatten() {
                control.write(c)?;
                neural.write(n)?;
                count += 1;
            }
        }
        control.finish(count)?;
        neural.finish(count)?;
        println!(
            "Wrote {count} matched SUECADS1 records per file from {deals} deals | mode={} | control_worlds={} | neural_worlds={} | seed={seed}",
            self.mode.label(),
            self.control_worlds,
            self.neural_worlds,
        );
        eprintln!(
            "Matched generation | {:.3}s wall clock",
            start.elapsed().as_secs_f64()
        );
        Ok(())
    }
}

const BELIEF_MODELS: [&str; 4] = ["Exact public", "v2_s1", "v2_control", "v1"];

#[derive(Default)]
struct BeliefScores {
    cards: usize,
    loss: [f64; 4],
    correct: [usize; 4],
}

impl BeliefScores {
    fn add(&mut self, owner: usize, predictions: [[f64; 3]; 4]) {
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

fn audit_deal((mut game, seed): Deal, nets: [&NeuralNet; 3], player: Player<'_>) -> BeliefScores {
    let mut scores = BeliefScores::default();
    let mut history = PlayHistory::new();
    let mut rng = StdRng::seed_from_u64(seed);
    while !game.state.is_terminal() {
        if sample_eligible(&game) {
            let ego = game.state.current_player;
            let seats = [1, 2, 3].map(|rel| usize::from(rel_seat(rel, ego)));
            let exact = exact_public_marginals_for_game(&game, &history)
                .expect("the actual deal is feasible under its public information");
            let observation = NeuralObservation::encode(&game, &history);
            let beliefs = nets.map(|net| net.forward_observation(&observation).belief_probs);
            for (owner, seat) in seats.into_iter().enumerate() {
                let mut hand = game.state.hands[seat];
                while hand != 0 {
                    let card = hand.trailing_zeros() as usize;
                    hand &= hand - 1;
                    let public = seats.map(|seat| exact[card][seat]);
                    assert!(public[owner] > 0.0, "true card owner is publicly feasible");
                    let canon = canonical_card(card as u8, game.state.trump) as usize;
                    scores.add(
                        owner,
                        [
                            public,
                            beliefs[0][canon].map(f64::from),
                            beliefs[1][canon].map(f64::from),
                            beliefs[2][canon].map(f64::from),
                        ],
                    );
                }
            }
        }
        let card = player.select(&game, &history, rng.random());
        advance(&mut game, &mut history, card);
    }
    scores
}

#[derive(Default)]
struct BeliefEstimate {
    loss: DealMean,
    accuracy: DealMean,
    loss_difference: DealMean,
    accuracy_difference: DealMean,
}

fn audit_population(deals: &[Deal], nets: [&NeuralNet; 3], label: &str, player: Player<'_>) {
    let start = Instant::now();
    let scores: Vec<_> = deals
        .par_iter()
        .map(|&deal| audit_deal(deal, nets, player))
        .collect();
    let mut estimates: [BeliefEstimate; 4] = std::array::from_fn(|_| BeliefEstimate::default());
    let mut cards = 0;
    for deal in scores.into_iter().filter(|deal| deal.cards > 0) {
        cards += deal.cards;
        let loss = deal.loss.map(|v| v / deal.cards as f64);
        let accuracy = deal.correct.map(|v| v as f64 / deal.cards as f64);
        for (i, estimate) in estimates.iter_mut().enumerate() {
            estimate.loss.add(loss[i]);
            estimate.accuracy.add(accuracy[i]);
            estimate.loss_difference.add(loss[i] - loss[0]);
            estimate.accuracy_difference.add(accuracy[i] - accuracy[0]);
        }
    }
    println!(
        "{label} ({} deals, {cards} unseen-card predictions)",
        estimates[0].loss.count
    );
    for (i, (model, estimate)) in BELIEF_MODELS.into_iter().zip(estimates).enumerate() {
        println!(
            "  {model:<13} log-loss {} nats | accuracy {}%",
            estimate.loss.summary(1.0),
            estimate.accuracy.summary(100.0)
        );
        if i > 0 {
            println!(
                "    Model minus exact public | log-loss {} nats | accuracy {} pp",
                estimate.loss_difference.summary(1.0),
                estimate.accuracy_difference.summary(100.0),
            );
        }
    }
    eprintln!("{label} | {:.3}s wall clock", start.elapsed().as_secs_f64());
}

fn gate(
    [v1, control, s1, s2]: [&NeuralNet; 4],
    direct_count: usize,
    search_count: usize,
    worlds: usize,
    seed: u64,
) {
    let start = Instant::now();
    let mut rng = StdRng::seed_from_u64(seed);
    let [direct_seed, search_seed, audit_seed] = std::array::from_fn(|_| rng.random::<u64>());
    let direct = locked_deals(&mut StdRng::seed_from_u64(direct_seed), direct_count);
    let search = locked_deals(&mut StdRng::seed_from_u64(search_seed), search_count);
    let audit = locked_deals(&mut StdRng::seed_from_u64(audit_seed), AUDIT_DEALS);
    let [v1_direct, control_direct, s1_direct, s2_direct] =
        [v1, control, s1, s2].map(Player::Direct);
    let corrected = Player::Corrected(worlds);
    let corrected32 = Player::Corrected(POPULATION_WORLDS);
    let v1_teacher = Player::Belief(v1, worlds);
    let s1_teacher = Player::Belief(s1, worlds);

    println!(
        "Astra promotion gates | seed={seed} | direct_deals={direct_count} | search_deals={search_count} | worlds={worlds} | beta={BETA:.2}"
    );
    println!(
        "Matchups use both seat orientations. All intervals are deal-clustered normal 95% confidence intervals."
    );

    println!("\nGate 1 · Direct improvement");
    matchup(
        &direct,
        "v2_s1 QHybrid vs v1 QHybrid",
        teams(s1_direct, v1_direct),
        false,
    );
    matchup(
        &direct,
        "v2_s2 QHybrid vs v1 QHybrid",
        teams(s2_direct, v1_direct),
        false,
    );

    println!("\nGate 2 · Escape from heuristic bias");
    matchup(
        &direct,
        "v2_s1 QHybrid vs v2_control QHybrid",
        teams(s1_direct, control_direct),
        false,
    );
    matchup(
        &direct,
        "v2_control QHybrid vs v1 QHybrid",
        teams(control_direct, v1_direct),
        false,
    );
    for (name, player) in [("v2_s1", s1_direct), ("v2_control", control_direct)] {
        matchup(
            &search,
            &format!("{name} QHybrid vs Corrected PIMC({worlds}, FeedAndLead)"),
            teams(player, corrected),
            false,
        );
    }

    println!("\nGate 3 · Teacher improvement at matched compute");
    matchup(
        &search,
        &format!(
            "v2_s1 NeuralBeliefPIMC({worlds}, FeedAndLead) vs v1 NeuralBeliefPIMC({worlds}, FeedAndLead)"
        ),
        teams(s1_teacher, v1_teacher),
        false,
    );
    matchup(
        &search,
        &format!("v2_s1 QHybrid vs v1 NeuralBeliefPIMC({worlds}, FeedAndLead)"),
        teams(s1_direct, v1_teacher),
        false,
    );

    println!("\nGate 4 · Partner diversity, single-seat adoption against v1 opponents");
    for (name, partner, deals) in [
        ("FeedAndLead", Player::Feed, direct.as_slice()),
        (
            "Corrected PIMC(32, FeedAndLead)",
            corrected32,
            search.as_slice(),
        ),
        ("Independent v2_s2 QHybrid", s2_direct, direct.as_slice()),
    ] {
        paired_contrast(
            deals,
            [
                (
                    &format!("v2_s1 with {name} partner"),
                    [s1_direct, v1_direct, partner, v1_direct],
                ),
                (
                    &format!("v1 with {name} partner"),
                    [v1_direct, v1_direct, partner, v1_direct],
                ),
            ],
            &format!("Paired v2_s1 minus v1 with {name} partner"),
        );
    }

    println!("\nGate 5 · Anti-convention cross-play vs self-play");
    paired_contrast(
        &direct,
        [
            (
                "(v2_s1, v2_s1) self-play vs (v1, v1)",
                teams(s1_direct, v1_direct),
            ),
            (
                "(v2_s1, v2_s2) cross-play vs (v1, v1)",
                [s1_direct, v1_direct, s2_direct, v1_direct],
            ),
        ],
        "Paired self-play minus cross-play gap",
    );

    println!("\nGate 6 · Belief audit, non-forced decisions on tricks 0–8");
    println!("Log-loss and accuracy are scored on actual hidden owners and averaged within deal.");
    let nets = [s1, control, v1];
    audit_population(
        &audit,
        nets,
        "NeuralDirect(v1, QHybrid) self-play",
        v1_direct,
    );
    audit_population(
        &audit,
        nets,
        "Corrected PIMC(32, FeedAndLead) self-play",
        corrected32,
    );
    eprintln!(
        "Promotion gates | {:.3}s wall clock",
        start.elapsed().as_secs_f64()
    );
}

const USAGE: &str = "usage:
  neural_iter2 compare-search <weights_path> [deals] [neural_worlds] [ref_worlds] [seed]
  neural_iter2 generate-matched <v1_weights> <control_out.bin> <neural_out.bin> [deals] [samples_per_deal] [control_worlds] [neural_worlds] [mode] [seed]
  neural_iter2 generate-belief <v1_weights> <out.bin> [deals] [samples_per_deal] [worlds] [seed]
  neural_iter2 gate <v1_weights> <v2_control_weights> <v2_s1_weights> <v2_s2_weights> [direct_deals] [search_deals] [worlds] [seed]";

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

struct Args(std::iter::Skip<std::env::ArgsOs>);

impl Args {
    fn path(&mut self, name: &str) -> io::Result<PathBuf> {
        self.0
            .next()
            .map(PathBuf::from)
            .ok_or_else(|| invalid(format!("missing {name}\n{USAGE}")))
    }

    fn number(&mut self, name: &str, default: u64) -> io::Result<u64> {
        self.0.next().map_or(Ok(default), |arg| {
            arg.to_str()
                .and_then(|value| value.parse().ok())
                .ok_or_else(|| invalid(format!("{name} must be an unsigned integer")))
        })
    }

    fn positive(&mut self, name: &str, default: u64) -> io::Result<usize> {
        let value = self.number(name, default)?;
        usize::try_from(value)
            .ok()
            .filter(|&value| value > 0)
            .ok_or_else(|| invalid(format!("{name} must be a positive usize")))
    }

    fn worlds(&mut self, name: &str, default: u64) -> io::Result<usize> {
        let value = self.positive(name, default)?;
        u32::try_from(value).map_err(|_| invalid(format!("{name} exceeds u32")))?;
        Ok(value)
    }

    fn finish(&mut self) -> io::Result<()> {
        self.0.next().map_or(Ok(()), |_| {
            Err(invalid(format!("unexpected argument\n{USAGE}")))
        })
    }
}

fn main() -> io::Result<()> {
    let mut args = Args(std::env::args_os().skip(1));
    let command = args.0.next();
    match command.as_ref().and_then(|command| command.to_str()) {
        Some("compare-search") => {
            let path = args.path("weights_path")?;
            let deals = args.positive("deals", 500)?;
            let neural_worlds = args.worlds("neural_worlds", 32)?;
            let ref_worlds = args.worlds("ref_worlds", 128)?;
            let seed = args.number("seed", 20_261_226)?;
            args.finish()?;
            compare_search(
                &NeuralNet::load(path)?,
                deals,
                neural_worlds,
                ref_worlds,
                seed,
            );
        }
        Some("generate-matched") => {
            let weights = args.path("v1_weights")?;
            let paths = [args.path("control_out.bin")?, args.path("neural_out.bin")?];
            let deals = args.positive("deals", 10_000)?;
            let samples = args.positive("samples_per_deal", 4)?;
            let control_worlds = args.worlds("control_worlds", 64)?;
            let neural_worlds = args.worlds("neural_worlds", 16)?;
            let mode = args.0.next().unwrap_or_else(|| OsString::from("rollout"));
            let mode = match mode.to_str() {
                Some("rollout") => Continuation::Rollout,
                Some("depth1") => Continuation::Depth1,
                _ => return Err(invalid("mode must be rollout or depth1")),
            };
            let seed = args.number("seed", 20_261_228)?;
            args.finish()?;
            let net = NeuralNet::load(weights)?;
            MatchedGenerator {
                net: &net,
                samples,
                control_worlds,
                neural_worlds,
                mode,
            }
            .write(paths, deals, seed)?;
        }
        Some("generate-belief") => {
            let weights = args.path("v1_weights")?;
            let path = args.path("out.bin")?;
            let deals = args.positive("deals", 80_000)?;
            let samples = args.positive("samples_per_deal", 8)?;
            let worlds = args.worlds("worlds", 128)?;
            let seed = args.number("seed", 20_261_230)?;
            args.finish()?;
            let net = NeuralNet::load(weights)?;
            MatchedGenerator {
                net: &net,
                samples,
                control_worlds: worlds,
                neural_worlds: 0,
                mode: Continuation::Rollout,
            }
            .write_belief(path, deals, seed)?;
        }
        Some("gate") => {
            let paths = [
                args.path("v1_weights")?,
                args.path("v2_control_weights")?,
                args.path("v2_s1_weights")?,
                args.path("v2_s2_weights")?,
            ];
            let direct_deals = args.positive("direct_deals", 10_000)?;
            let search_deals = args.positive("search_deals", 3_000)?;
            let worlds = args.worlds("worlds", 128)?;
            let seed = args.number("seed", 20_261_227)?;
            args.finish()?;
            let [v1, control, s1, s2] = paths.map(NeuralNet::load);
            gate(
                [&v1?, &control?, &s1?, &s2?],
                direct_deals,
                search_deals,
                worlds,
                seed,
            );
        }
        Some("--help" | "-h") => println!("{USAGE}"),
        _ => return Err(invalid(USAGE)),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sueca_solver::neural::NeuralRolloutState;

    fn fixture_net() -> NeuralNet {
        let path = std::env::temp_dir().join(format!(
            "sueca-neural-iter2-test-{}-{:016x}.bin",
            std::process::id(),
            rand::random::<u64>(),
        ));
        NeuralNet::new_zeros().save(&path).unwrap();
        let mut bytes = std::fs::read(&path).unwrap();
        let mut rng = StdRng::seed_from_u64(42);
        for weight in bytes[12..].chunks_exact_mut(4) {
            weight.copy_from_slice(&rng.random_range(-0.02f32..0.02).to_le_bytes());
        }
        std::fs::write(&path, bytes).unwrap();
        let net = NeuralNet::load(&path);
        std::fs::remove_file(&path).unwrap();
        net.unwrap()
    }

    #[test]
    fn cached_rollout_and_history_play_the_same_four_deals() {
        let net = fixture_net();
        let deals = locked_deals(&mut StdRng::seed_from_u64(20_261_226), 4);
        for (initial, _) in deals {
            let [mut replay, mut cached] = [initial; 2];
            let [mut replay_history, mut cached_history] = [PlayHistory::new(); 2];
            let mut rollout = NeuralRolloutState::new();
            let mut played = 0;
            while !replay.state.is_terminal() {
                let seat = cached.state.current_player;
                let trump = cached.state.trump;
                let position = cached.state.cards_played_in_trick;
                let card = net.select_card_neural(&replay, &replay_history, QHybrid);
                let cached_card =
                    net.select_card_fast(&rollout.h[usize::from(seat)], &cached, played, QHybrid);
                assert_eq!(card, cached_card);
                advance(&mut replay, &mut replay_history, card);
                advance(&mut cached, &mut cached_history, cached_card);
                rollout.step(&net, cached_card, seat, trump, position);
                played |= 1 << canonical_card(cached_card, trump);
                assert_eq!(replay_history.cards, cached_history.cards);
                assert_eq!(replay_history.seats, cached_history.seats);
                assert_eq!(replay_history.len, cached_history.len);
                assert_eq!(
                    rollout.h,
                    NeuralRolloutState::from_history(&net, &cached_history, trump).h
                );
                assert_eq!(
                    cached_history.remaining_hand_sizes(),
                    cached.state.hands.map(|hand| hand.count_ones() as u8)
                );
            }
            assert_eq!(replay_history.len, 40);
            assert!(rollout.h.iter().flatten().any(|&value| value != 0.0));
            assert_eq!(team_points(&replay.state, 0), team_points(&cached.state, 0));
        }
    }
}
