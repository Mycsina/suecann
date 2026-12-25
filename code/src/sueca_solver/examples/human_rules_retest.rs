#[allow(dead_code)]
mod learned;
#[allow(dead_code)]
mod strategy;

use std::cmp::Reverse;
use std::io;
use std::time::Instant;

use rand::{SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use strategy::{PairedDifferences, TIE_POINTS, play_legal, random_deal, team_points};
use sueca_solver::engine::{CARD_POINTS, CARD_RANK, CARD_SUIT, GameState};
use sueca_solver::heuristic::{RolloutPolicy, select_card_heuristic};
use sueca_solver::neural::{NeuralNet, NeuralSelectMode, PlayHistory};
use sueca_solver::pimc::{
    PimcObjective, net_match_points, select_best_move, solve_pimc_rollout_stats_serial_with_policy,
};
use sueca_solver::simulator::SuecaSimulatorGame;

const DEFAULT_SEED: u64 = 31_415_926;

fn suit_mask(suit: u8) -> u64 {
    0x3ff << (10 * suit)
}

fn cards(mut mask: u64) -> impl Iterator<Item = u8> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let card = mask.trailing_zeros() as u8;
        mask &= mask - 1;
        Some(card)
    })
}

fn ego_hand(game: &SuecaSimulatorGame) -> u64 {
    game.state.hands[usize::from(game.state.current_player)]
}

fn unplayed_mask(game: &SuecaSimulatorGame) -> u64 {
    // The union is the public set of cards absent from play history, with no ownership information.
    let [a, b, c, d] = game.state.hands;
    a | b | c | d
}

fn highest(mask: u64) -> Option<u8> {
    (mask != 0).then(|| 63 - mask.leading_zeros() as u8)
}

fn is_master(unplayed: u64, card: u8) -> bool {
    highest(unplayed & suit_mask(CARD_SUIT[usize::from(card)])) == Some(card)
}

fn points(card: u8) -> u8 {
    CARD_POINTS[usize::from(card)]
}

fn rank(card: u8) -> u8 {
    CARD_RANK[usize::from(card)]
}

struct FeedingMoves {
    play_low: u8,
    feed_max: u8,
    feed_non_master: u8,
}

fn eligible_feeding_moves(game: &SuecaSimulatorGame) -> Option<FeedingMoves> {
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
    let feed_non_master = cards(legal)
        .filter(|&card| points(card) > points(play_low) && !is_master(unplayed, card))
        .max_by_key(|&card| (points(card), Reverse(rank(card)), Reverse(card)))
        .unwrap_or(play_low);
    Some(FeedingMoves {
        play_low,
        feed_max,
        feed_non_master,
    })
}

fn partner_boss_secure(game: &SuecaSimulatorGame) -> bool {
    if game.current_trick_len == 3 {
        return true;
    }
    let state = &game.state;
    let next_opponent = (state.current_player + 3) % 4;
    let voids = game.voids[usize::from(next_opponent)];
    !cards(unplayed_mask(game) & !ego_hand(game)).any(|card| {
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
enum FeedingRule {
    Depth2,
    Depth3b,
}

impl FeedingRule {
    fn choose(self, game: &SuecaSimulatorGame) -> Option<u8> {
        let moves = eligible_feeding_moves(game)?;
        let must_follow = ego_hand(game) & suit_mask(game.state.led_suit) != 0;
        Some(if must_follow {
            moves.feed_max
        } else if !partner_boss_secure(game) {
            moves.play_low
        } else if matches!(self, Self::Depth3b) && points(moves.feed_max) > 10 {
            moves.feed_non_master
        } else {
            moves.feed_max
        })
    }
}

fn eligible_lead(game: &SuecaSimulatorGame) -> bool {
    game.state.trick_number < 9 && game.current_trick_len == 0
}

fn non_trump_suits(game: &SuecaSimulatorGame) -> impl Iterator<Item = (u8, u64)> {
    let hand = ego_hand(game);
    let trump = game.state.trump;
    (0..4).filter_map(move |suit| {
        let suited = hand & suit_mask(suit);
        (suit != trump && suited != 0).then_some((suit, suited))
    })
}

fn lead_low_short(game: &SuecaSimulatorGame) -> Option<u8> {
    non_trump_suits(game)
        .map(|(suit, suited)| (suited.trailing_zeros() as u8, suit, suited.count_ones()))
        .min_by_key(|&(card, suit, len)| (points(card) > 0, len, points(card), rank(card), suit))
        .map(|(card, _, _)| card)
}

#[derive(Clone, Copy)]
enum LeadingRules {
    L1,
    L1L2,
    L1L3,
}

impl LeadingRules {
    fn choose(self, game: &SuecaSimulatorGame) -> Option<u8> {
        if !eligible_lead(game) {
            return None;
        }

        let unplayed = unplayed_mask(game);
        let has_non_trump_master = non_trump_suits(game)
            .any(|(_, suited)| highest(suited).is_some_and(|card| is_master(unplayed, card)));
        let trumps = ego_hand(game) & suit_mask(game.state.trump);
        if has_non_trump_master {
            // L2
            if matches!(self, Self::L1L2)
                && non_trump_suits(game)
                    .all(|(_, suited)| points(suited.trailing_zeros() as u8) > 2)
            {
                return highest(trumps).filter(|&card| is_master(unplayed, card));
            }
        } else if trumps.count_ones() >= 4 {
            // L1 takes priority when L3 also applies.
            return Some(trumps.trailing_zeros() as u8);
        } else if matches!(self, Self::L1L3) && game.state.trick_number < 3 && trumps != 0 {
            return lead_low_short(game);
        }

        None
    }
}

#[derive(Clone, Copy)]
enum TrumpRule {
    LateTree,
    PimcTrumpAll,
}

impl TrumpRule {
    fn choose(self, game: &SuecaSimulatorGame) -> Option<u8> {
        let state = &game.state;
        match self {
            Self::LateTree => {
                let (trump, discard) = strategy::eligible_moves(state)?;
                Some(learned::choose(game, trump, discard))
            }
            Self::PimcTrumpAll if state.trick_number < 9 => {
                let (_, discard) = strategy::eligible_moves_any_trick(state)?;
                (game.trick_points <= 2 && !is_master(unplayed_mask(game), discard))
                    .then_some(discard)
            }
            Self::PimcTrumpAll => None,
        }
    }
}

#[derive(Clone, Copy)]
struct Arm {
    label: &'static str,
    feeding: Option<FeedingRule>,
    leading: Option<LeadingRules>,
    trump: Option<TrumpRule>,
}

impl Arm {
    fn choose(self, game: &SuecaSimulatorGame) -> (u8, bool) {
        let incumbent = select_card_heuristic(game, game.state.current_player);
        let card = self
            .feeding
            .and_then(|rule| rule.choose(game))
            .or_else(|| self.leading.and_then(|rules| rules.choose(game)))
            .or_else(|| self.trump.and_then(|rule| rule.choose(game)))
            .unwrap_or(incumbent);
        (card, card != incumbent)
    }
}

const BASELINE: Arm = Arm {
    label: "Baseline",
    feeding: None,
    leading: None,
    trump: None,
};
const DEPTH2: Arm = Arm {
    label: "Depth2",
    feeding: Some(FeedingRule::Depth2),
    ..BASELINE
};
const DEPTH2_L1: Arm = Arm {
    label: "Depth2+L1",
    leading: Some(LeadingRules::L1),
    ..DEPTH2
};

const ARMS: [Arm; 10] = [
    BASELINE,
    DEPTH2,
    Arm {
        label: "Depth3b",
        feeding: Some(FeedingRule::Depth3b),
        ..BASELINE
    },
    Arm {
        label: "L1",
        leading: Some(LeadingRules::L1),
        ..BASELINE
    },
    Arm {
        label: "LateTree",
        trump: Some(TrumpRule::LateTree),
        ..BASELINE
    },
    DEPTH2_L1,
    Arm {
        label: "Depth2+L1+LateTree",
        trump: Some(TrumpRule::LateTree),
        ..DEPTH2_L1
    },
    Arm {
        label: "Depth2+L1+L2",
        leading: Some(LeadingRules::L1L2),
        ..DEPTH2_L1
    },
    Arm {
        label: "Depth2+L1+PimcTrumpAll",
        trump: Some(TrumpRule::PimcTrumpAll),
        ..DEPTH2_L1
    },
    Arm {
        label: "Depth2+L1+L3",
        leading: Some(LeadingRules::L1L3),
        ..DEPTH2_L1
    },
];

const INCREMENTAL_CONTRASTS: [(usize, usize); 6] = [(2, 1), (5, 1), (6, 5), (7, 5), (8, 5), (9, 5)];

#[derive(Clone, Copy)]
enum Reference<'a> {
    NeuralDirect(&'a NeuralNet),
    CorrectedPimc(usize),
}

impl Reference<'_> {
    fn label(self) -> String {
        match self {
            Self::NeuralDirect(_) => "Frozen NeuralDirect(QHybrid) v1".to_owned(),
            Self::CorrectedPimc(worlds) => format!("Corrected PIMC({worlds}, FeedAndLead)"),
        }
    }

    fn choose(self, game: &SuecaSimulatorGame, history: &PlayHistory, seed: DecisionSeed) -> u8 {
        let state = &game.state;
        let legal = state.legal_moves();
        if legal.is_power_of_two() {
            return legal.trailing_zeros() as u8;
        }
        match self {
            Self::NeuralDirect(net) => {
                net.select_card_neural(game, history, NeuralSelectMode::QHybrid)
            }
            Self::CorrectedPimc(worlds) => {
                // The corrected serial API uses ExactWorldSampler and a fixed world order.
                let stats = solve_pimc_rollout_stats_serial_with_policy(
                    game,
                    worlds,
                    seed.for_state(state),
                    RolloutPolicy::FeedAndLead,
                );
                let objective = if state.trick_number < 5 {
                    PimcObjective::CardPoints
                } else {
                    PimcObjective::StrictWin
                };
                select_best_move(&stats, objective).expect("non-terminal state has a legal move")
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Adoption {
    TwoSeat,
    OneSeat,
}

impl Adoption {
    fn label(self) -> &'static str {
        match self {
            Self::TwoSeat => "2-seat adoption",
            Self::OneSeat => "1-seat adoption",
        }
    }

    fn uses_arm(self, seat: u8, focal: u8) -> bool {
        match self {
            Self::TwoSeat => seat % 2 == focal,
            Self::OneSeat => seat == focal,
        }
    }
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
    let value = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

#[derive(Clone, Copy)]
struct HandResult {
    points: u8,
    changed: usize,
}

fn play_hand(
    mut game: SuecaSimulatorGame,
    arm: Arm,
    reference: Reference<'_>,
    adoption: Adoption,
    seed: DecisionSeed,
) -> HandResult {
    let mut history = PlayHistory::new();
    let mut changed = 0;
    while !game.state.is_terminal() {
        let seat = game.state.current_player;
        let card = if adoption.uses_arm(seat, seed.orientation) {
            let (card, differs) = arm.choose(&game);
            changed += usize::from(differs);
            card
        } else {
            reference.choose(&game, &history, seed)
        };
        play_legal(&mut game, card);
        history.push(card, seat);
    }
    HandResult {
        points: team_points(&game.state, seed.orientation),
        changed,
    }
}

type DealResult = [[HandResult; 2]; ARMS.len()];

const METRICS: [(&str, f64, &str); 4] = [
    ("card points", 1.0, ""),
    ("individual strict wins", 100.0, " pp"),
    ("individual win margin", 100.0, " pp"),
    ("net match points", 1.0, ""),
];

fn hand_metrics(points: u8) -> [f64; METRICS.len()] {
    let win = f64::from(points > TIE_POINTS);
    let loss = f64::from(points < TIE_POINTS);
    [
        f64::from(points),
        win,
        win - loss,
        f64::from(net_match_points(points)),
    ]
}

fn print_contrast(rows: &[DealResult], arm: usize, control: usize) {
    println!("  {} minus {}", ARMS[arm].label, ARMS[control].label);
    let mut changed = 0;
    let mut effects: [PairedDifferences; METRICS.len()] = Default::default();
    for row in rows {
        let mut deal_delta = [0.0; METRICS.len()];
        for (treatment, control) in row[arm].into_iter().zip(row[control]) {
            changed += treatment.changed;
            let treatment_metrics = hand_metrics(treatment.points);
            let control_metrics = hand_metrics(control.points);
            for (delta, (treatment, control)) in deal_delta
                .iter_mut()
                .zip(treatment_metrics.into_iter().zip(control_metrics))
            {
                *delta += (treatment - control) / 2.0;
            }
        }
        for (effect, delta) in effects.iter_mut().zip(deal_delta) {
            effect.add(delta);
        }
    }
    if control == 0 {
        println!(
            "    changed actions {changed} ({:.4}/hand)",
            changed as f64 / (2 * rows.len()) as f64
        );
    }
    for ((name, scale, unit), effect) in METRICS.into_iter().zip(effects) {
        println!("    {name} {}{unit}", effect.summary(rows.len(), scale));
    }
}

fn run_environment(
    index: usize,
    num_deals: usize,
    base_seed: u64,
    reference: Reference<'_>,
    adoption: Adoption,
) {
    let start = Instant::now();
    let mut rng = StdRng::seed_from_u64(splitmix64(base_seed ^ index as u64));
    let deals: Vec<_> = (0..num_deals).map(|_| random_deal(&mut rng)).collect();
    let rows: Vec<DealResult> = deals
        .par_iter()
        .enumerate()
        .map(|(deal_idx, &game)| {
            ARMS.map(|arm| {
                [0, 1].map(|orientation| {
                    let seed = DecisionSeed {
                        base_seed,
                        deal_idx,
                        orientation,
                    };
                    play_hand(game, arm, reference, adoption, seed)
                })
            })
        })
        .collect();

    println!(
        "\nEnvironment {index} | {} | {} reference seats | {num_deals} paired deals",
        adoption.label(),
        reference.label(),
    );
    for arm in 1..ARMS.len() {
        print_contrast(&rows, arm, 0);
    }
    println!("  Direct incremental contrasts");
    for (arm, control) in INCREMENTAL_CONTRASTS {
        print_contrast(&rows, arm, control);
    }
    eprintln!(
        "Environment {index} | wall clock {:.3}s",
        start.elapsed().as_secs_f64()
    );
}

fn main() -> io::Result<()> {
    const USAGE: &str = "usage: human_rules_retest <weights_path> [deals] [pimc_worlds] [seed]";
    let mut args = std::env::args_os().skip(1);
    let weights = args.next().expect(USAGE);
    let mut parse = |default: u64| {
        args.next().map_or(default, |arg| {
            arg.to_str()
                .and_then(|value| value.parse().ok())
                .expect(USAGE)
        })
    };
    let deals = usize::try_from(parse(3_000)).expect(USAGE);
    let worlds = usize::try_from(parse(32)).expect(USAGE);
    let seed = parse(DEFAULT_SEED);
    assert!(args.next().is_none() && deals > 0 && worlds > 0, "{USAGE}");
    assert!(u32::try_from(worlds).is_ok(), "world count exceeds u32");

    let net = NeuralNet::load(weights)?;
    let neural = Reference::NeuralDirect(&net);
    let pimc = Reference::CorrectedPimc(worlds);
    println!("Sueca human rules retest | seed={seed} | pimc_worlds={worlds}");
    println!(
        "Baseline is Heuristic(current). Changed actions compare each adopted move with Heuristic(current) in the same position."
    );
    println!(
        "Intervals are paired normal 95% CIs, averaging the two orientations within each deal."
    );
    for (i, (reference, adoption)) in [
        (neural, Adoption::TwoSeat),
        (neural, Adoption::OneSeat),
        (pimc, Adoption::TwoSeat),
        (pimc, Adoption::OneSeat),
    ]
    .into_iter()
    .enumerate()
    {
        run_environment(i + 1, deals, seed, reference, adoption);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_rule_arms_play_legal_cards() {
        let mut rng = StdRng::seed_from_u64(DEFAULT_SEED);
        for deal_idx in 0..300 {
            let deal = random_deal(&mut rng);
            for arm in &ARMS[1..] {
                for focal in [0, 1] {
                    let mut game = deal;
                    while !game.state.is_terminal() {
                        let seat = game.state.current_player;
                        let card = if Adoption::TwoSeat.uses_arm(seat, focal) {
                            arm.choose(&game).0
                        } else {
                            select_card_heuristic(&game, seat)
                        };
                        assert!(
                            card < 40 && game.state.legal_moves() & (1 << card) != 0,
                            "{} chose illegal card {card} in deal {deal_idx}, seat {seat}",
                            arm.label,
                        );
                        play_legal(&mut game, card);
                    }
                }
            }
        }
    }

    #[test]
    fn rule_families_have_mutually_exclusive_eligibility() {
        let mut rng = StdRng::seed_from_u64(DEFAULT_SEED);
        let mut seen = [false; 3];
        for _ in 0..300 {
            let mut game = random_deal(&mut rng);
            while !game.state.is_terminal() {
                let eligible = [
                    eligible_lead(&game),
                    eligible_feeding_moves(&game).is_some(),
                    strategy::eligible_moves_any_trick(&game.state).is_some(),
                ];
                assert!(
                    eligible.into_iter().filter(|&value| value).count() <= 1,
                    "overlapping rule families {eligible:?} in {game:?}",
                );
                for (seen, eligible) in seen.iter_mut().zip(eligible) {
                    *seen |= eligible;
                }
                let card = select_card_heuristic(&game, game.state.current_player);
                play_legal(&mut game, card);
            }
        }
        assert_eq!(seen, [true; 3]);
    }
}
