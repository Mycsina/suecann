#[allow(dead_code)]
mod strategy;

use std::cmp::Reverse;
use std::collections::BTreeMap;

use rand::{Rng, SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use strategy::{PairedDifferences, TIE_POINTS, play_legal, random_deal, team_points};
use sueca_solver::engine::{CARD_POINTS, CARD_RANK, CARD_SUIT, GameState};
use sueca_solver::heuristic::select_card_heuristic;
use sueca_solver::pimc::{
    PimcObjective, net_match_points, select_best_move, solve_pimc_rollout_stats_serial,
};
use sueca_solver::simulator::SuecaSimulatorGame;

const STEP_STRIDE: u64 = 0x9E37_79B9_7F4A_7C15;
const DEAL_STRIDE: u64 = 0x517C_C1B7_2722_0A95;
const TEST_SEED_MASK: u64 = 0xCAFE_BABE_1234_5678;
const FEATURE_COUNT: usize = 16;
type Features = [i16; FEATURE_COUNT];
const FEATURE_NAMES: [&str; FEATURE_COUNT] = [
    "trick_number",
    "own_trumps",
    "outstanding_trumps",
    "hold_trump_master",
    "own_trump_top_rank",
    "has_nt_master",
    "num_nt_masters",
    "master_suit_len",
    "master_is_ace",
    "opp_void_master_suit",
    "partner_void_master_suit",
    "shortest_nt_len",
    "shortest_nt_min_pts",
    "longest_nt_len",
    "own_score",
    "tricks_remaining",
];

fn suit_mask(suit: u8) -> u64 {
    0x3ff << (10 * suit)
}

fn ego_hand(game: &SuecaSimulatorGame) -> u64 {
    game.state.hands[usize::from(game.state.current_player)]
}

fn unplayed_mask(game: &SuecaSimulatorGame) -> u64 {
    let [a, b, c, d] = game.state.hands;
    a | b | c | d
}

fn highest(cards: u64) -> Option<u8> {
    (cards != 0).then(|| 63 - cards.leading_zeros() as u8)
}

fn lowest(cards: u64) -> Option<u8> {
    (cards != 0).then(|| cards.trailing_zeros() as u8)
}

fn is_master(unplayed: u64, card: u8) -> bool {
    highest(unplayed & suit_mask(CARD_SUIT[usize::from(card)])) == Some(card)
}

fn non_trump_suits(game: &SuecaSimulatorGame) -> impl Iterator<Item = (u8, u64)> {
    let hand = ego_hand(game);
    let trump = game.state.trump;
    (0..4).filter_map(move |suit| {
        let suited = hand & suit_mask(suit);
        (suit != trump && suited != 0).then_some((suit, suited))
    })
}

fn non_trump_masters(game: &SuecaSimulatorGame) -> impl Iterator<Item = (u8, u8, u32)> {
    let unplayed = unplayed_mask(game);
    non_trump_suits(game).filter_map(move |(suit, suited)| {
        let card = highest(suited)?;
        is_master(unplayed, card).then_some((card, suit, suited.count_ones()))
    })
}

fn suit_priority(suit: u8) -> u8 {
    // Engine order is Hearts, Diamonds, Clubs, Spades.
    [1, 2, 3, 0][usize::from(suit)]
}

fn cash_master_short(game: &SuecaSimulatorGame) -> Option<u8> {
    non_trump_masters(game)
        .min_by_key(|&(_, suit, len)| (len, suit_priority(suit)))
        .map(|(card, _, _)| card)
}

fn cash_master_long(game: &SuecaSimulatorGame) -> Option<u8> {
    non_trump_masters(game)
        .min_by_key(|&(_, suit, len)| (Reverse(len), suit_priority(suit)))
        .map(|(card, _, _)| card)
}

fn lead_trump_high(game: &SuecaSimulatorGame) -> Option<u8> {
    highest(ego_hand(game) & suit_mask(game.state.trump))
}

fn lead_trump_low(game: &SuecaSimulatorGame) -> Option<u8> {
    lowest(ego_hand(game) & suit_mask(game.state.trump))
}

fn lead_low_long(game: &SuecaSimulatorGame) -> Option<u8> {
    non_trump_suits(game)
        .max_by_key(|&(suit, suited)| (suited.count_ones(), suit))
        .and_then(|(_, suited)| lowest(suited))
}

fn lead_low_short(game: &SuecaSimulatorGame) -> Option<u8> {
    non_trump_suits(game)
        .filter_map(|(suit, suited)| Some((lowest(suited)?, suit, suited.count_ones())))
        .min_by_key(|&(card, suit, len)| {
            let points = CARD_POINTS[usize::from(card)];
            (points > 0, len, points, CARD_RANK[usize::from(card)], suit)
        })
        .map(|(card, _, _)| card)
}

fn lead_low_non_master(game: &SuecaSimulatorGame) -> Option<u8> {
    let hand = ego_hand(game);
    let unplayed = unplayed_mask(game);
    let non_trumps = hand & !suit_mask(game.state.trump);
    (0..40)
        .filter(|&card| non_trumps & (1 << card) != 0 && !is_master(unplayed, card))
        .min_by_key(|&card| {
            let i = usize::from(card);
            let len = (hand & suit_mask(CARD_SUIT[i])).count_ones();
            let points = CARD_POINTS[i];
            (points > 0, len, points, CARD_RANK[i], card)
        })
}

fn extract_features(game: &SuecaSimulatorGame) -> Features {
    let seat = usize::from(game.state.current_player);
    let hand = ego_hand(game);
    let unplayed = unplayed_mask(game);
    let trump_mask = suit_mask(game.state.trump);
    let top_trump = lead_trump_high(game);
    let short_master = cash_master_short(game);
    let (master_len, master_is_ace, opp_voids, partner_void) =
        short_master.map_or((0, 0, 0, 0), |card| {
            let suit = CARD_SUIT[usize::from(card)];
            let is_void = |player: usize| i16::from(game.voids[player] & (1 << suit) != 0);
            (
                (hand & suit_mask(suit)).count_ones() as i16,
                i16::from(CARD_RANK[usize::from(card)] == 9),
                is_void((seat + 1) % 4) + is_void((seat + 3) % 4),
                is_void((seat + 2) % 4),
            )
        });
    let lengths = || non_trump_suits(game).map(|(_, suited)| suited.count_ones() as i16);
    let trick_number = i16::from(game.state.trick_number) + 1;

    [
        trick_number,
        (hand & trump_mask).count_ones() as i16,
        (unplayed & !hand & trump_mask).count_ones() as i16,
        i16::from(top_trump.is_some_and(|card| is_master(unplayed, card))),
        top_trump.map_or(-1, |card| i16::from(CARD_RANK[usize::from(card)])),
        i16::from(short_master.is_some()),
        non_trump_masters(game).count() as i16,
        master_len,
        master_is_ace,
        opp_voids,
        partner_void,
        lengths().min().unwrap_or(0),
        lead_low_short(game).map_or(-1, |card| i16::from(CARD_POINTS[usize::from(card)])),
        lengths().max().unwrap_or(0),
        i16::from(if seat % 2 == 0 {
            game.state.team_02_score
        } else {
            game.state.team_13_score
        }),
        11 - trick_number, // Includes the trick about to be led.
    ]
}

#[derive(Clone, Copy)]
enum Action {
    CashMasterShort,
    CashMasterLong,
    LeadTrumpHigh,
    LeadTrumpLow,
    LeadLowNonTrump,
    LeadLowLong,
    LeadLowShort,
}

impl Action {
    const MASTER_LEADS: [Self; 5] = [
        Self::CashMasterShort,
        Self::CashMasterLong,
        Self::LeadTrumpHigh,
        Self::LeadTrumpLow,
        Self::LeadLowNonTrump,
    ];

    const NO_MASTER_LEADS: [Self; 4] = [
        Self::LeadLowLong,
        Self::LeadLowShort,
        Self::LeadTrumpHigh,
        Self::LeadTrumpLow,
    ];

    const COUNT: usize = 7;

    fn select(self, game: &SuecaSimulatorGame) -> Option<u8> {
        match self {
            Self::CashMasterShort => cash_master_short(game),
            Self::CashMasterLong => cash_master_long(game),
            Self::LeadTrumpHigh => lead_trump_high(game),
            Self::LeadTrumpLow => lead_trump_low(game),
            Self::LeadLowNonTrump => lead_low_non_master(game),
            Self::LeadLowLong => lead_low_long(game),
            Self::LeadLowShort => lead_low_short(game),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::CashMasterShort => "CashMasterShort",
            Self::CashMasterLong => "CashMasterLong",
            Self::LeadTrumpHigh => "LeadTrumpHigh",
            Self::LeadTrumpLow => "LeadTrumpLow",
            Self::LeadLowNonTrump => "LeadLowNonTrump",
            Self::LeadLowLong => "LeadLowLong",
            Self::LeadLowShort => "LeadLowShort",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum LeadChoice {
    CashMasterShort,
    CashMasterOther,
    TrumpHigh,
    TrumpLow,
    NonTrumpLowShort,
    NonTrumpLowLong,
    NonTrumpPointNonMaster,
    Other,
}

impl LeadChoice {
    const ALL: [Self; 8] = [
        Self::CashMasterShort,
        Self::CashMasterOther,
        Self::TrumpHigh,
        Self::TrumpLow,
        Self::NonTrumpLowShort,
        Self::NonTrumpLowLong,
        Self::NonTrumpPointNonMaster,
        Self::Other,
    ];
}

fn classify_choice(game: &SuecaSimulatorGame, chosen: u8) -> LeadChoice {
    let card = Some(chosen);
    let i = usize::from(chosen);
    if CARD_SUIT[i] == game.state.trump {
        if card == lead_trump_high(game) {
            LeadChoice::TrumpHigh
        } else if card == lead_trump_low(game) {
            LeadChoice::TrumpLow
        } else {
            LeadChoice::Other
        }
    } else if card == cash_master_short(game) {
        LeadChoice::CashMasterShort
    } else if is_master(unplayed_mask(game), chosen) {
        LeadChoice::CashMasterOther
    } else if card == lead_low_short(game) {
        LeadChoice::NonTrumpLowShort
    } else if card == lead_low_long(game) {
        LeadChoice::NonTrumpLowLong
    } else if CARD_POINTS[i] > 0 {
        LeadChoice::NonTrumpPointNonMaster
    } else {
        LeadChoice::Other
    }
}

fn pimc_late_strict_win_card(game: &SuecaSimulatorGame, worlds: usize, seed: u64) -> u8 {
    let legal = game.state.legal_moves();
    if legal.count_ones() == 1 {
        return legal.trailing_zeros() as u8;
    }
    let objective = if game.state.trick_number < 5 {
        PimcObjective::CardPoints
    } else {
        PimcObjective::StrictWin
    };
    let stats = solve_pimc_rollout_stats_serial(game, worlds, seed);
    select_best_move(&stats, objective).expect("non-terminal state has a legal move")
}

fn ply_seed(seed: u64, ply: u64) -> u64 {
    seed.wrapping_add(ply.wrapping_mul(STEP_STRIDE))
}

#[derive(Clone, Copy)]
enum Continuation {
    Pimc,
    Heuristic,
}

impl Continuation {
    const ALL: [Self; 2] = [Self::Pimc, Self::Heuristic];

    fn name(self) -> &'static str {
        match self {
            Self::Pimc => "PIMC-LateStrictWin",
            Self::Heuristic => "Heuristic(current)",
        }
    }

    fn finish(self, mut game: SuecaSimulatorGame, first_card: u8, worlds: usize, seed: u64) -> u8 {
        let seat = game.state.current_player;
        play_legal(&mut game, first_card);
        let mut ply = 0;
        while !game.state.is_terminal() {
            let card = match self {
                Self::Pimc => pimc_late_strict_win_card(&game, worlds, ply_seed(seed, ply)),
                Self::Heuristic => select_card_heuristic(&game, game.state.current_player),
            };
            play_legal(&mut game, card);
            ply += 1;
        }
        team_points(&game.state, seat)
    }
}

type Scores = [u8; 2];

#[derive(Clone, Copy)]
struct Branch {
    card: u8,
    scores: Scores,
}

struct LeadSample {
    features: Features,
    branches: [Option<Branch>; Action::COUNT],
}

fn evaluate_lead(
    game: &SuecaSimulatorGame,
    actions: &[Action],
    worlds: usize,
    seed: u64,
) -> LeadSample {
    let mut branches = [None; Action::COUNT];
    let mut by_card = [None; 40];
    for &action in actions {
        if let Some(card) = action.select(game) {
            let scores = *by_card[usize::from(card)].get_or_insert_with(|| {
                Continuation::ALL.map(|continuation| continuation.finish(*game, card, worlds, seed))
            });
            branches[action as usize] = Some(Branch { card, scores });
        }
    }
    LeadSample {
        features: extract_features(game),
        branches,
    }
}

struct DealSamples {
    diagnostic: (u8, LeadChoice),
    master: Option<LeadSample>,
    no_master: Option<LeadSample>,
}

fn sample_deal(deal_seed: u64, worlds: usize) -> DealSamples {
    let mut rng = StdRng::seed_from_u64(deal_seed);
    let mut game = random_deal(&mut rng);
    let mut leads = Vec::with_capacity(9);
    let mut master_leads = Vec::new();
    let mut no_master_leads = Vec::new();
    let mut ply = 0;
    while game.state.trick_number < 9 {
        let chosen = pimc_late_strict_win_card(&game, worlds, ply_seed(deal_seed, ply));
        if game.state.cards_played_in_trick == 0 && game.state.legal_moves().count_ones() >= 2 {
            leads.push((game, chosen));
            let has_trump = lead_trump_high(&game).is_some();
            if cash_master_short(&game).is_some() {
                if has_trump || lead_low_non_master(&game).is_some() {
                    master_leads.push(game);
                }
            } else if let Some(long) = lead_low_long(&game)
                && (lead_low_short(&game) != Some(long) || has_trump)
            {
                no_master_leads.push(game);
            }
        }
        play_legal(&mut game, chosen);
        ply += 1;
    }
    let (lead, chosen) = &leads[rng.random_range(0..leads.len())];
    let diagnostic = (lead.state.trick_number + 1, classify_choice(lead, *chosen));
    let mut sample = |eligible: &[SuecaSimulatorGame], actions: &[Action]| {
        (!eligible.is_empty()).then(|| {
            let index = rng.random_range(0..eligible.len());
            evaluate_lead(&eligible[index], actions, worlds, rng.random())
        })
    };
    DealSamples {
        diagnostic,
        master: sample(&master_leads, &Action::MASTER_LEADS),
        no_master: sample(&no_master_leads, &Action::NO_MASTER_LEADS),
    }
}

fn collect_dataset(n_deals: usize, worlds: usize, seed: u64) -> Vec<DealSamples> {
    (0..n_deals)
        .into_par_iter()
        .map(|index| {
            let deal_seed = seed.wrapping_add((index as u64).wrapping_mul(DEAL_STRIDE));
            sample_deal(deal_seed, worlds)
        })
        .collect()
}

#[derive(Clone, Copy)]
struct Task {
    name: &'static str,
    alternative: Action,
    baseline: Action,
}

impl Task {
    const ALL: [Self; 6] = [
        Self::master("M1", Action::LeadTrumpHigh),
        Self::master("M2", Action::LeadLowNonTrump),
        Self::master("M3", Action::CashMasterLong),
        Self::no_master("N1", Action::LeadLowShort),
        Self::no_master("N2", Action::LeadTrumpHigh),
        Self::no_master("N3", Action::LeadTrumpLow),
    ];

    const fn master(name: &'static str, alternative: Action) -> Self {
        Self {
            name,
            alternative,
            baseline: Action::CashMasterShort,
        }
    }

    const fn no_master(name: &'static str, alternative: Action) -> Self {
        Self {
            name,
            alternative,
            baseline: Action::LeadLowLong,
        }
    }

    fn comparisons(self, deals: &[DealSamples]) -> Vec<Comparison> {
        deals
            .iter()
            .filter_map(|deal| {
                let lead = match self.baseline {
                    Action::CashMasterShort => deal.master.as_ref()?,
                    _ => deal.no_master.as_ref()?,
                };
                let alternative = lead.branches[self.alternative as usize]?;
                let baseline = lead.branches[self.baseline as usize]?;
                (alternative.card != baseline.card).then_some(Comparison {
                    features: lead.features,
                    alternative: alternative.scores,
                    baseline: baseline.scores,
                })
            })
            .collect()
    }
}

struct Comparison {
    features: Features,
    alternative: Scores,
    baseline: Scores,
}

#[derive(Clone, Copy, Debug)]
enum Objective {
    CardPoints,
    StrictWin,
}

impl Objective {
    fn value(self, points: u8) -> i64 {
        match self {
            Self::CardPoints => i64::from(points),
            Self::StrictWin => i64::from(points > TIE_POINTS),
        }
    }

    fn delta(self, sample: &Comparison, continuation: Continuation) -> i64 {
        let index = continuation as usize;
        self.value(sample.alternative[index]) - self.value(sample.baseline[index])
    }
}

enum Tree {
    Leaf {
        play_alternative: bool,
        support: usize,
        mean_delta: f64,
    },
    Split {
        feature: usize,
        threshold: i16,
        left: Box<Tree>,
        right: Box<Tree>,
    },
}

impl Tree {
    fn predict(&self, features: &Features) -> bool {
        match self {
            Self::Leaf {
                play_alternative, ..
            } => *play_alternative,
            Self::Split {
                feature,
                threshold,
                left,
                right,
            } => {
                if features[*feature] <= *threshold {
                    left.predict(features)
                } else {
                    right.predict(features)
                }
            }
        }
    }

    fn print(&self, task: Task, indent: usize) {
        let pad = " ".repeat(indent);
        match self {
            Self::Leaf {
                play_alternative,
                support,
                mean_delta,
            } => {
                let action = if *play_alternative {
                    task.alternative
                } else {
                    task.baseline
                };
                println!(
                    "{pad}Play {} (n={support}, train delta={mean_delta:+.4})",
                    action.name()
                );
            }
            Self::Split {
                feature,
                threshold,
                left,
                right,
            } => {
                let name = FEATURE_NAMES[*feature];
                println!("{pad}If {name} <= {threshold}");
                left.print(task, indent + 2);
                println!("{pad}If {name} > {threshold}");
                right.print(task, indent + 2);
            }
        }
    }
}

struct TrainingRow {
    features: Features,
    delta: i64,
}

fn fit_tree(rows: &[&TrainingRow], max_depth: usize, min_leaf: usize) -> Tree {
    let total_delta: i64 = rows.iter().map(|row| row.delta).sum();
    let leaf = Tree::Leaf {
        play_alternative: total_delta >= 0,
        support: rows.len(),
        mean_delta: total_delta as f64 / rows.len() as f64,
    };
    if max_depth == 0 || rows.len() < 2 * min_leaf {
        return leaf;
    }

    let mut best_gain = total_delta.max(0);
    let mut best_split = None;
    for feature in 0..FEATURE_COUNT {
        let mut pairs: Vec<_> = rows
            .iter()
            .map(|row| (row.features[feature], row.delta))
            .collect();
        pairs.sort_unstable_by_key(|&(value, _)| value);
        let mut left_delta = 0;
        let mut left_n = 0;
        for group in pairs.chunk_by(|a, b| a.0 == b.0) {
            left_delta += group.iter().map(|&(_, delta)| delta).sum::<i64>();
            left_n += group.len();
            if left_n >= min_leaf && rows.len() - left_n >= min_leaf {
                let gain = left_delta.max(0) + (total_delta - left_delta).max(0);
                if gain > best_gain {
                    best_gain = gain;
                    best_split = Some((feature, group[0].0));
                }
            }
        }
    }

    let Some((feature, threshold)) = best_split else {
        return leaf;
    };
    let (left_rows, right_rows): (Vec<_>, Vec<_>) = rows
        .iter()
        .copied()
        .partition(|row| row.features[feature] <= threshold);
    Tree::Split {
        feature,
        threshold,
        left: Box::new(fit_tree(&left_rows, max_depth - 1, min_leaf)),
        right: Box::new(fit_tree(&right_rows, max_depth - 1, min_leaf)),
    }
}

#[derive(Default)]
struct PairedEffects {
    card_points: PairedDifferences,
    strict_wins: PairedDifferences,
    match_points: PairedDifferences,
}

impl PairedEffects {
    fn add(&mut self, chosen: u8, baseline: u8) {
        self.card_points
            .add(f64::from(chosen) - f64::from(baseline));
        self.strict_wins
            .add(f64::from(chosen > TIE_POINTS) - f64::from(baseline > TIE_POINTS));
        self.match_points
            .add(f64::from(net_match_points(chosen)) - f64::from(net_match_points(baseline)));
    }

    fn summary(&self, n: usize) -> String {
        format!(
            "card pts {} | strict wins {} pp | net match pts {}",
            self.card_points.summary(n, 1.0),
            self.strict_wins.summary(n, 100.0),
            self.match_points.summary(n, 1.0),
        )
    }
}

fn print_policy(test: &[Comparison], choose_alternative: impl Fn(&Features) -> bool) {
    let mut effects = [PairedEffects::default(), PairedEffects::default()];
    let mut alternative_count = 0;
    for sample in test {
        let alternative = choose_alternative(&sample.features);
        alternative_count += usize::from(alternative);
        for continuation in Continuation::ALL {
            let index = continuation as usize;
            let baseline = sample.baseline[index];
            let chosen = if alternative {
                sample.alternative[index]
            } else {
                baseline
            };
            effects[index].add(chosen, baseline);
        }
    }
    println!(
        "    Played alternative {alternative_count}/{} deals",
        test.len()
    );
    for (continuation, effect) in Continuation::ALL.into_iter().zip(&effects) {
        println!(
            "    {:<18} {}",
            continuation.name(),
            effect.summary(test.len())
        );
    }
}

const PHASE_NAMES: [&str; 3] = ["early (1-3)", "mid (4-6)", "late (7-9)"];

fn phase(trick_number: i16) -> usize {
    ((trick_number - 1) / 3) as usize
}

fn print_diagnostic(deals: &[DealSamples], worlds: usize) {
    let mut counts = [[0; 8]; 4];
    for deal in deals {
        let (trick, choice) = deal.diagnostic;
        counts[0][choice as usize] += 1;
        counts[phase(i16::from(trick)) + 1][choice as usize] += 1;
    }
    println!("\nDiagnostic 0 — held-out PIMC-LateStrictWin({worlds}) lead choices");
    println!("  Overlapping labels use table order. Each deal contributes one sampled lead.");
    let labels = ["overall", PHASE_NAMES[0], PHASE_NAMES[1], PHASE_NAMES[2]];
    print!("  {:<25}", "Choice");
    for (label, column) in labels.into_iter().zip(&counts) {
        let total: usize = column.iter().sum();
        print!(" | {label:>11} n={total:<5}");
    }
    println!();
    for choice in LeadChoice::ALL {
        let label = format!("{choice:?}");
        print!("  {label:<25}");
        for column in &counts {
            let count = column[choice as usize];
            let total: usize = column.iter().sum();
            let cell = if total > 0 {
                format!("{count} ({:.1}%)", 100.0 * count as f64 / total as f64)
            } else {
                "n/a".to_string()
            };
            print!(" | {cell:>19}");
        }
        println!();
    }
}

fn print_stratum(label: &str, samples: &[&Comparison]) {
    let mut effects = [PairedEffects::default(), PairedEffects::default()];
    for sample in samples {
        for (index, effect) in effects.iter_mut().enumerate() {
            effect.add(sample.alternative[index], sample.baseline[index]);
        }
    }
    println!("    {label} (n={})", samples.len());
    for (continuation, effect) in Continuation::ALL.into_iter().zip(&effects) {
        println!(
            "      {:<18} {}",
            continuation.name(),
            effect.summary(samples.len())
        );
    }
}

fn print_groups(
    test: &[Comparison],
    group_key: impl Fn(&Features) -> i16,
    label: impl Fn(i16) -> String,
) {
    let mut groups = BTreeMap::<i16, Vec<&Comparison>>::new();
    for sample in test {
        groups
            .entry(group_key(&sample.features))
            .or_default()
            .push(sample);
    }
    for (key, samples) in groups {
        print_stratum(&label(key), &samples);
    }
}

fn print_strata(test: &[Comparison]) {
    println!("  Held-out strata for always playing the alternative");
    print_groups(
        test,
        |features| phase(features[0]) as i16,
        |group| PHASE_NAMES[group as usize].to_string(),
    );
    for index in [9, 10, 3, 1, 11, 12, 8, 7] {
        print_groups(
            test,
            |features| features[index],
            |value| format!("{} = {value}", FEATURE_NAMES[index]),
        );
    }
    print_groups(
        test,
        |features| i16::from(features[1] >= features[2]),
        |value| format!("own_trumps >= outstanding_trumps is {}", value == 1),
    );
}

fn run_task(task: Task, train_deals: &[DealSamples], test_deals: &[DealSamples]) {
    let train = task.comparisons(train_deals);
    let test = task.comparisons(test_deals);
    let min_leaf = (train.len() / 25).max(150);
    println!(
        "\nTask {} — {} vs {} (train n={}, test n={}, min_leaf={min_leaf})",
        task.name,
        task.alternative.name(),
        task.baseline.name(),
        train.len(),
        test.len(),
    );
    println!(
        "  Always play {} on the held-out deals",
        task.alternative.name()
    );
    print_policy(&test, |_| true);
    if task.name != "M3" {
        print_strata(&test);
    }
    if train.is_empty() {
        println!("  No eligible training deals for tree fitting.");
        return;
    }

    for continuation in Continuation::ALL {
        for objective in [Objective::CardPoints, Objective::StrictWin] {
            println!("  Fit to {} {objective:?}", continuation.name());
            let rows: Vec<_> = train
                .iter()
                .map(|sample| TrainingRow {
                    features: sample.features,
                    delta: objective.delta(sample, continuation),
                })
                .collect();
            let rows: Vec<_> = rows.iter().collect();
            for depth in 1..=3 {
                let tree = fit_tree(&rows, depth, min_leaf);
                println!("    Depth {depth}");
                tree.print(task, 6);
                print_policy(&test, |features| tree.predict(features));
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ValidationArm {
    Baseline,
    L1,
    L2,
    L3,
    L3All,
    L1L2,
    L1L2L3,
    FeedD3b,
    FeedD3bAndL1L2L3,
}

use ValidationArm::*;

impl ValidationArm {
    const ALL: [Self; 9] = [
        Baseline,
        L1,
        L2,
        L3,
        L3All,
        L1L2,
        L1L2L3,
        FeedD3b,
        FeedD3bAndL1L2L3,
    ];
    const PIMC32: [Self; 6] = [Baseline, L1, L1L2, L1L2L3, FeedD3b, FeedD3bAndL1L2L3];

    fn label(self) -> &'static str {
        match self {
            Baseline => "Baseline",
            L1 => "L1",
            L2 => "L2",
            L3 => "L3",
            L3All => "L3All",
            L1L2 => "L1+L2",
            L1L2L3 => "L1+L2+L3",
            FeedD3b => "FeedD3b",
            FeedD3bAndL1L2L3 => "FeedD3b + L1+L2+L3",
        }
    }

    fn choose(self, game: &SuecaSimulatorGame) -> Option<u8> {
        let state = &game.state;
        if self == Baseline || state.trick_number >= 9 {
            return None;
        }
        if state.cards_played_in_trick != 0 {
            return match self {
                FeedD3b | FeedD3bAndL1L2L3 => feed_d3b(game),
                _ => None,
            };
        }
        if cash_master_short(game).is_some() {
            return match self {
                L2 | L1L2 | L1L2L3 | FeedD3bAndL1L2L3 => {
                    let trump = lead_trump_high(game)?;
                    (is_master(unplayed_mask(game), trump)
                        && lead_low_short(game)
                            .is_some_and(|card| CARD_POINTS[usize::from(card)] > 2))
                    .then_some(trump)
                }
                _ => None,
            };
        }

        let own_trumps = (ego_hand(game) & suit_mask(state.trump)).count_ones();
        match self {
            L1 | L1L2 | L1L2L3 | FeedD3bAndL1L2L3 if own_trumps >= 4 => lead_trump_low(game),
            L3 | L1L2L3 | FeedD3bAndL1L2L3 if state.trick_number < 3 && own_trumps >= 1 => {
                lead_low_short(game)
            }
            L3All => lead_low_short(game),
            _ => None,
        }
    }
}

fn cards(mut mask: u64) -> impl Iterator<Item = u8> {
    std::iter::from_fn(move || {
        let card = lowest(mask)?;
        mask &= mask - 1;
        Some(card)
    })
}

// Frozen Depth3b from feeding_robustness.rs.
fn feed_d3b(game: &SuecaSimulatorGame) -> Option<u8> {
    let state = &game.state;
    if state.trick_number >= 9
        || game.current_trick_len < 2
        || state.current_trick_winner % 2 != state.current_player % 2
    {
        return None;
    }

    let legal = state.legal_moves() & !suit_mask(state.trump);
    if legal.count_ones() < 2 {
        return None;
    }
    let points = |card: u8| CARD_POINTS[usize::from(card)];
    let rank = |card: u8| CARD_RANK[usize::from(card)];
    let unplayed = unplayed_mask(game);
    let play_low = cards(legal).min_by_key(|&card| (points(card), rank(card), card))?;
    let feed_max = cards(legal).max_by_key(|&card| {
        (
            points(card),
            !is_master(unplayed, card),
            Reverse(rank(card)),
            Reverse(card),
        )
    })?;
    if points(play_low) == points(feed_max) {
        return None;
    }
    if ego_hand(game) & suit_mask(state.led_suit) != 0 {
        return Some(feed_max);
    }
    if !partner_boss_secure(game, unplayed) {
        return Some(play_low);
    }
    if points(feed_max) <= 10 {
        return Some(feed_max);
    }
    Some(
        cards(legal)
            .filter(|&card| points(card) > points(play_low) && !is_master(unplayed, card))
            .max_by_key(|&card| (points(card), Reverse(rank(card)), Reverse(card)))
            .unwrap_or(play_low),
    )
}

fn partner_boss_secure(game: &SuecaSimulatorGame, unplayed: u64) -> bool {
    if game.current_trick_len == 3 {
        return true;
    }
    let state = &game.state;
    let next_opponent = (state.current_player + 3) % 4;
    let voids = game.voids[usize::from(next_opponent)];
    !cards(unplayed & !ego_hand(game)).any(|card| {
        let suit = CARD_SUIT[usize::from(card)];
        if (suit == state.led_suit || suit == state.trump) && voids & (1 << suit) != 0 {
            return false;
        }
        GameState::beats_card(
            card,
            state.current_trick_best_card,
            state.trump,
            state.led_suit,
        )
    })
}

#[derive(Clone, Copy)]
struct DecisionSeed {
    base_seed: u64,
    deal_idx: usize,
    orientation: u8,
}

impl DecisionSeed {
    fn for_state(self, state: &GameState) -> u64 {
        [
            self.deal_idx as u64,
            u64::from(self.orientation),
            u64::from(state.trick_number),
            u64::from(state.cards_played_in_trick),
            u64::from(state.current_player),
        ]
        .into_iter()
        .fold(self.base_seed, |seed, field| splitmix64(seed ^ field))
    }
}

fn splitmix64(seed: u64) -> u64 {
    let value = seed.wrapping_add(STEP_STRIDE);
    let value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

#[derive(Clone, Copy)]
struct HandResult {
    points: u8,
    changed: usize,
}

fn play_validation_hand(
    mut game: SuecaSimulatorGame,
    arm: ValidationArm,
    opponent_worlds: Option<usize>,
    seed: DecisionSeed,
) -> HandResult {
    let mut changed = 0;
    while !game.state.is_terminal() {
        let seat = game.state.current_player;
        let card = if seat % 2 == seed.orientation {
            let incumbent = select_card_heuristic(&game, seat);
            let card = arm.choose(&game).unwrap_or(incumbent);
            changed += usize::from(card != incumbent);
            card
        } else if let Some(worlds) = opponent_worlds {
            pimc_late_strict_win_card(&game, worlds, seed.for_state(&game.state))
        } else {
            select_card_heuristic(&game, seat)
        };
        play_legal(&mut game, card);
    }
    HandResult {
        points: team_points(&game.state, seed.orientation),
        changed,
    }
}

type ValidationDeal = [HandResult; 2];

const VALIDATION_METRICS: [(&str, f64, &str); 4] = [
    ("card points", 1.0, ""),
    ("individual strict wins", 100.0, " pp"),
    ("individual win margin", 100.0, " pp"),
    ("net match points", 1.0, ""),
];

fn validation_metrics(hands: ValidationDeal) -> [f64; VALIDATION_METRICS.len()] {
    let [a, b] = hands.map(|hand| hand.points);
    let win = |points| f64::from(points > TIE_POINTS);
    let loss = |points| f64::from(points < TIE_POINTS);
    [
        (f64::from(a) + f64::from(b)) / 2.0,
        (win(a) + win(b)) / 2.0,
        (win(a) - loss(a) + win(b) - loss(b)) / 2.0,
        (f64::from(net_match_points(a)) + f64::from(net_match_points(b))) / 2.0,
    ]
}

fn print_validation_arm<const N: usize>(
    rows: &[[ValidationDeal; N]],
    index: usize,
    arm: ValidationArm,
) {
    let mut points = 0u64;
    let mut wins = 0;
    let mut ties = 0;
    let mut changed = 0;
    for row in rows {
        for hand in row[index] {
            points += u64::from(hand.points);
            wins += usize::from(hand.points > TIE_POINTS);
            ties += usize::from(hand.points == TIE_POINTS);
            changed += hand.changed;
        }
    }
    let hands = 2.0 * rows.len() as f64;
    println!(
        "  {} | strict wins {:.3}% | ties {:.3}% | mean pts {:.3} | changed actions {} ({:.4}/hand)",
        arm.label(),
        100.0 * wins as f64 / hands,
        100.0 * ties as f64 / hands,
        points as f64 / hands,
        changed,
        changed as f64 / hands,
    );
}

fn print_validation_effect<const N: usize>(
    rows: &[[ValidationDeal; N]],
    contrast: &[(usize, f64)],
) {
    let mut effects: [PairedDifferences; VALIDATION_METRICS.len()] = Default::default();
    for row in rows {
        let mut delta = [0.0; VALIDATION_METRICS.len()];
        for &(index, weight) in contrast {
            for (value, metric) in delta.iter_mut().zip(validation_metrics(row[index])) {
                *value += weight * metric;
            }
        }
        for (effect, value) in effects.iter_mut().zip(delta) {
            effect.add(value);
        }
    }
    for ((name, scale, unit), effect) in VALIDATION_METRICS.into_iter().zip(effects) {
        println!("    {name} {}{unit}", effect.summary(rows.len(), scale));
    }
}

fn validate_environment<const N: usize>(
    deals: &[SuecaSimulatorGame],
    base_seed: u64,
    opponent_worlds: Option<usize>,
    arms: [ValidationArm; N],
) {
    let opponents = match opponent_worlds {
        Some(worlds) => format!("PIMC-LateStrictWin({worlds})"),
        None => "Heuristic(current)".to_owned(),
    };
    println!(
        "\n{opponents} opponents (deals={}, hands={})",
        deals.len(),
        2 * deals.len()
    );
    let rows: Vec<_> = deals
        .par_iter()
        .enumerate()
        .map(|(deal_idx, &game)| {
            arms.map(|arm| {
                [0, 1].map(|orientation| {
                    let seed = DecisionSeed {
                        base_seed,
                        deal_idx,
                        orientation,
                    };
                    play_validation_hand(game, arm, opponent_worlds, seed)
                })
            })
        })
        .collect();

    let index_of = |arm| arms.iter().position(|&candidate| candidate == arm).unwrap();
    let baseline = index_of(Baseline);
    for (index, arm) in arms.into_iter().enumerate() {
        print_validation_arm(&rows, index, arm);
        if arm != Baseline {
            print_validation_effect(&rows, &[(index, 1.0), (baseline, -1.0)]);
        }
    }
    println!("  2x2 interaction (FeedD3b+Lead - FeedD3b - Lead + Baseline)");
    print_validation_effect(
        &rows,
        &[
            (index_of(FeedD3bAndL1L2L3), 1.0),
            (index_of(FeedD3b), -1.0),
            (index_of(L1L2L3), -1.0),
            (baseline, 1.0),
        ],
    );
}

fn validate(mut args: impl Iterator<Item = String>) {
    let mut deal_count = |name, default| {
        args.next().map_or(default, |value| {
            value
                .parse::<usize>()
                .unwrap_or_else(|_| panic!("{name} must be a positive integer"))
        })
    };
    let heur_deals = deal_count("heur_deals", 50_000);
    let pimc16_deals = deal_count("pimc16_deals", 3_000);
    let pimc32_deals = deal_count("pimc32_deals", 2_000);
    let seed = args.next().map_or(628_411, |value| {
        value
            .parse::<u64>()
            .expect("seed must be an unsigned integer")
    });
    assert!(
        heur_deals > 0 && pimc16_deals > 0 && pimc32_deals > 0 && args.next().is_none(),
        "usage: leading_strategy validate [heur_deals] [pimc16_deals] [pimc32_deals] [seed]"
    );
    println!("Leading strategy validation (seed={seed})");
    println!(
        "Both focal teammates adopt the arm. Each deal is played with focal teams 0&2 and 1&3."
    );
    println!("Changed actions compare the chosen card with Heuristic(current) at the same state.");
    println!("Arm deltas and the interaction use deal-clustered paired normal 95% CIs.");

    let mut rng = StdRng::seed_from_u64(seed);
    let deals: Vec<_> = (0..heur_deals.max(pimc16_deals).max(pimc32_deals))
        .map(|_| random_deal(&mut rng))
        .collect();
    validate_environment(&deals[..heur_deals], seed, None, ValidationArm::ALL);
    validate_environment(&deals[..pimc16_deals], seed, Some(16), ValidationArm::ALL);
    validate_environment(
        &deals[..pimc32_deals],
        seed,
        Some(32),
        ValidationArm::PIMC32,
    );
}

fn main() {
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().is_some_and(|mode| mode == "validate") {
        args.next();
        validate(args);
        return;
    }
    let train_deals = args.next().map_or(6_000, |value| {
        value
            .parse::<usize>()
            .expect("train_deals must be a positive integer")
    });
    let test_deals = args.next().map_or(6_000, |value| {
        value
            .parse::<usize>()
            .expect("test_deals must be a positive integer")
    });
    let worlds = args.next().map_or(16, |value| {
        value
            .parse::<usize>()
            .expect("worlds must be a positive integer")
    });
    let seed = args.next().map_or(517_903, |value| {
        value
            .parse::<u64>()
            .expect("seed must be an unsigned integer")
    });
    assert!(
        train_deals > 0 && test_deals > 0 && worlds > 0 && args.next().is_none(),
        "usage: leading_strategy [train_deals] [test_deals] [worlds] [seed]"
    );

    let test_seed = seed ^ TEST_SEED_MASK;
    let train = collect_dataset(train_deals, worlds, seed);
    let test = collect_dataset(test_deals, worlds, test_seed);
    println!(
        "Leading strategy discovery (train_deals={train_deals}, test_deals={test_deals}, worlds={worlds}, train_seed={seed}, test_seed={test_seed})",
    );
    println!(
        "Trajectories: PIMC-LateStrictWin({worlds}) on all seats (CardPoints on tricks 1–5, StrictWin on tricks 6–10)."
    );
    println!("Sample one lead uniformly per eligible category and deal on tricks 1–9.");
    println!("Effects are relative to each task's baseline with deal-clustered paired 95% CIs.");
    print_diagnostic(&test, worlds);
    for task in Task::ALL {
        run_task(task, &train, &test);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sueca_solver::pimc::sample_world;

    const LEAD_ARMS: [ValidationArm; 6] = [L1, L2, L3, L3All, L1L2, L1L2L3];

    fn validation_fixture(hands: [&[u8]; 4], leader: u8, trick_number: u8) -> SuecaSimulatorGame {
        let hands = hands.map(|hand| hand.iter().fold(0, |mask, &card| mask | (1 << card)));
        let mut game = SuecaSimulatorGame::new(hands, 3, leader);
        game.state.trick_number = trick_number;
        game
    }

    fn assert_choice(game: &SuecaSimulatorGame, arm: ValidationArm, expected: Option<u8>) {
        let choice = arm.choose(game);
        assert_eq!(choice, expected, "{arm:?}");
        if let Some(card) = choice {
            assert_ne!(game.state.legal_moves() & (1 << card), 0);
        }
    }

    #[test]
    fn frozen_leading_rules_match_concrete_fixtures() {
        let cases = [
            (
                &[0, 10, 11, 30, 31, 32, 33][..],
                &[9, 19, 39][..],
                0,
                [Some(30), None, Some(0), Some(0), Some(30), Some(30)],
            ),
            (
                &[0, 10, 11, 30],
                &[9, 19, 39],
                2,
                [None, None, Some(0), Some(0), None, Some(0)],
            ),
            (
                &[0, 10, 11, 30],
                &[9, 19, 39],
                3,
                [None, None, None, Some(0), None, None],
            ),
            (
                &[0, 10, 11],
                &[9, 19, 39],
                0,
                [None, None, None, Some(0), None, None],
            ),
            (
                &[6, 17, 30, 39],
                &[9, 38],
                0,
                [None, Some(39), None, None, Some(39), Some(39)],
            ),
            (&[5, 17, 30, 39], &[9, 38], 0, [None; 6]),
            (&[6, 17, 30, 38], &[9, 39], 0, [None; 6]),
            (&[0], &[9], 9, [None; 6]),
        ];
        for (ego, other, trick_number, expected) in cases {
            let game = validation_fixture([ego, other, &[], &[]], 0, trick_number);
            for (arm, card) in LEAD_ARMS.into_iter().zip(expected) {
                assert_choice(&game, arm, card);
            }
            assert_choice(&game, FeedD3b, None);
            assert_choice(&game, FeedD3bAndL1L2L3, expected[5]);
        }
    }

    #[test]
    fn frozen_depth3b_matches_concrete_fixtures() {
        let mut following = validation_fixture([&[7, 21], &[9, 22], &[0, 8, 19], &[1, 23]], 0, 0);
        let mut void = validation_fixture([&[7, 21], &[9, 32], &[10, 18], &[1, 23]], 0, 0);
        for game in [&mut following, &mut void] {
            play_legal(game, 7);
            play_legal(game, 1);
        }
        assert_choice(&following, FeedD3b, Some(8));
        assert_choice(&void, FeedD3b, Some(10));
        void.voids[1] = (1 << 0) | (1 << 3);
        assert_choice(&void, FeedD3b, Some(18));

        for (ego, expected) in [([10, 17, 19], 17), ([10, 19, 28], 10)] {
            let mut fourth = validation_fixture([&[7, 21], &[1, 32], &ego, &[2, 23]], 1, 0);
            for card in [1, 7, 2] {
                play_legal(&mut fourth, card);
            }
            assert_choice(&fourth, FeedD3b, Some(expected));
            assert_choice(&fourth, FeedD3bAndL1L2L3, Some(expected));
        }
    }

    #[test]
    fn validation_rules_are_legal_and_leading_and_feeding_are_disjoint() {
        let mut rng = StdRng::seed_from_u64(217);
        let mut triggered = [0; ValidationArm::ALL.len()];
        for _ in 0..500 {
            let mut game = random_deal(&mut rng);
            while !game.state.is_terminal() {
                let feeding = feed_d3b(&game);
                let leading = L1L2L3.choose(&game);
                assert!(feeding.is_none() || game.current_trick_len >= 2);
                assert_eq!(FeedD3bAndL1L2L3.choose(&game), feeding.or(leading));
                for (i, arm) in ValidationArm::ALL.into_iter().enumerate().skip(1) {
                    if let Some(card) = arm.choose(&game) {
                        assert_ne!(game.state.legal_moves() & (1 << card), 0);
                        if LEAD_ARMS.contains(&arm) {
                            assert_eq!(game.current_trick_len, 0);
                            assert!(feeding.is_none());
                        }
                        triggered[i] += 1;
                    }
                }
                let card = select_card_heuristic(&game, game.state.current_player);
                play_legal(&mut game, card);
            }
        }
        assert!(
            triggered[1..].iter().all(|&count| count > 0),
            "{triggered:?}"
        );
    }

    fn for_each_lead(deals: usize, seed: u64, mut check: impl FnMut(&SuecaSimulatorGame, u8)) {
        let mut rng = StdRng::seed_from_u64(seed);
        for _ in 0..deals {
            let mut game = random_deal(&mut rng);
            while !game.state.is_terminal() {
                let card = select_card_heuristic(&game, game.state.current_player);
                if game.state.cards_played_in_trick == 0 {
                    check(&game, card);
                }
                play_legal(&mut game, card);
            }
        }
    }

    const SELECTORS: [Action; Action::COUNT] = [
        Action::CashMasterShort,
        Action::CashMasterLong,
        Action::LeadTrumpHigh,
        Action::LeadTrumpLow,
        Action::LeadLowNonTrump,
        Action::LeadLowLong,
        Action::LeadLowShort,
    ];

    #[test]
    fn features_and_selectors_are_invariant_to_hidden_hand_reallocation() {
        let mut rng = StdRng::seed_from_u64(4242);
        let mut checked = 0;
        let mut changed = 0;
        for_each_lead(200, 777, |game, _| {
            if game.state.trick_number >= 9 {
                return;
            }
            let ego = game.state.current_player;
            let hand = ego_hand(game);
            let unknown_mask = unplayed_mask(game) & !hand;
            let unknown: Vec<u8> = (0..40)
                .filter(|&card| unknown_mask & (1 << card) != 0)
                .collect();
            let mut alternative = *game;
            assert!(sample_world(
                ego,
                hand,
                &unknown,
                game.voids,
                game.state.hands.map(|h| h.count_ones() as u8),
                &mut alternative.state.hands,
                &mut rng.random(),
            ));
            assert_eq!(unplayed_mask(game), unplayed_mask(&alternative));
            assert_eq!(hand, ego_hand(&alternative));
            changed += usize::from(game.state.hands != alternative.state.hands);
            assert_eq!(extract_features(game), extract_features(&alternative));
            for action in SELECTORS {
                assert_eq!(
                    action.select(game),
                    action.select(&alternative),
                    "{}",
                    action.name(),
                );
            }
            checked += 1;
        });
        assert_eq!(checked, 1_800);
        assert!(changed > 1_000);
    }

    #[test]
    fn master_and_fallback_match_incumbent_on_every_non_trump_lead() {
        let mut master_count = 0;
        let mut fallback_count = 0;
        for_each_lead(300, 963, |game, chosen| {
            if ego_hand(game) & !suit_mask(game.state.trump) == 0 {
                return;
            }
            if let Some(master) = cash_master_short(game) {
                assert_eq!(master, chosen);
                master_count += 1;
            } else {
                assert_eq!(lead_low_long(game), Some(chosen));
                fallback_count += 1;
            }
        });
        assert!(master_count > 0 && fallback_count > 0);
    }

    #[test]
    fn every_candidate_is_legal() {
        let mut counts = [0; Action::COUNT];
        for_each_lead(300, 1313, |game, _| {
            for action in SELECTORS {
                if let Some(card) = action.select(game) {
                    assert!(card < 40 && game.state.legal_moves() & (1 << card) != 0);
                    counts[action as usize] += 1;
                }
            }
        });
        assert!(counts.into_iter().all(|count| count > 0));
    }

    #[test]
    fn short_suit_selection_prefers_zero_points_and_preserves_feature_meanings() {
        // Hearts Q, Diamonds 2 and 3, two Clubs, and Spades A in ego's hand.
        let hand = (1 << 5) | (1 << 10) | (1 << 11) | (1 << 20) | (1 << 29) | (1 << 39);
        let game = SuecaSimulatorGame::new([hand, (1 << 9) | (1 << 19) | (1 << 38), 0, 0], 2, 0);
        assert_eq!(cash_master_short(&game), Some(39));
        assert_eq!(lead_low_short(&game), Some(10));
        assert_eq!(lead_low_long(&game), Some(10));
        assert_eq!(lead_low_non_master(&game), Some(10));
        assert_eq!(classify_choice(&game, 10), LeadChoice::NonTrumpLowShort);
        assert_eq!(
            extract_features(&game),
            [1, 2, 0, 1, 9, 1, 1, 1, 1, 0, 0, 1, 0, 2, 0, 10]
        );
    }

    #[test]
    fn tree_fitter_recovers_exact_separating_rule_for_both_objectives() {
        let comparisons: Vec<_> = (0..400)
            .map(|i| {
                let mut features = [0; FEATURE_COUNT];
                features[3] = i16::from(i >= 200);
                Comparison {
                    features,
                    alternative: if i < 200 { [50; 2] } else { [75; 2] },
                    baseline: if i < 200 { [70; 2] } else { [50; 2] },
                }
            })
            .collect();
        for objective in [Objective::CardPoints, Objective::StrictWin] {
            let rows: Vec<_> = comparisons
                .iter()
                .map(|sample| TrainingRow {
                    features: sample.features,
                    delta: objective.delta(sample, Continuation::Pimc),
                })
                .collect();
            let refs: Vec<_> = rows.iter().collect();
            let tree = fit_tree(&refs, 1, 150);
            assert!(matches!(
                tree,
                Tree::Split {
                    feature: 3,
                    threshold: 0,
                    ..
                }
            ));
            for (i, row) in rows.iter().enumerate() {
                assert_eq!(tree.predict(&row.features), i >= 200);
            }
        }
    }
}
