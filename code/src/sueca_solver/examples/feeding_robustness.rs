#[allow(dead_code)]
mod learned;
#[allow(dead_code)]
mod strategy;

use std::cmp::{Ordering, Reverse};

use rand::{SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use strategy::{PairedDifferences, TIE_POINTS, play_legal, random_deal, team_points};
use sueca_solver::engine::{CARD_POINTS, CARD_RANK, CARD_SUIT, GameState};
use sueca_solver::heuristic::{select_card_heuristic, select_card_heuristic_old};
use sueca_solver::pimc::{
    PimcObjective, net_match_points, select_best_move, solve_pimc_rollout_stats_serial,
};
use sueca_solver::simulator::SuecaSimulatorGame;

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

fn unplayed_mask(game: &SuecaSimulatorGame) -> u64 {
    game.state.hands.iter().fold(0, |union, hand| union | hand)
}

fn is_master(unplayed: u64, card: u8) -> bool {
    let remaining = unplayed & suit_mask(CARD_SUIT[usize::from(card)]);
    remaining != 0 && 63 - remaining.leading_zeros() == u32::from(card)
}

fn points(card: u8) -> u8 {
    CARD_POINTS[usize::from(card)]
}

fn rank(card: u8) -> u8 {
    CARD_RANK[usize::from(card)]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    let play_low = cards(legal).min_by_key(|&card| (points(card), rank(card), card))?;
    let unplayed = unplayed_mask(game);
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
    let opponent_voids = game.voids[usize::from(next_opponent)];
    let unknown = unplayed_mask(game) & !state.hands[usize::from(state.current_player)];
    !cards(unknown).any(|card| {
        let suit = CARD_SUIT[usize::from(card)];
        if (suit == state.led_suit || suit == state.trump) && opponent_voids & (1 << suit) != 0 {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FeedingFeatures {
    must_follow_suit: bool,
    partner_boss_secure: bool,
    feed_max_pts: u8,
}

impl FeedingFeatures {
    fn from_game(game: &SuecaSimulatorGame, moves: FeedingMoves) -> Self {
        let state = &game.state;
        let hand = state.hands[usize::from(state.current_player)];
        Self {
            must_follow_suit: hand & suit_mask(state.led_suit) != 0,
            partner_boss_secure: partner_boss_secure(game),
            feed_max_pts: points(moves.feed_max),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FeedingRule {
    None,
    AlwaysFeedMax,
    Depth2,
    Depth3,
    Depth3b,
}

impl FeedingRule {
    fn choose(self, game: &SuecaSimulatorGame) -> Option<u8> {
        if self == Self::None {
            return None;
        }
        let moves = eligible_feeding_moves(game)?;
        let features = FeedingFeatures::from_game(game, moves);
        let follow = features.must_follow_suit;
        let secure = features.partner_boss_secure;
        let ace = features.feed_max_pts > 10;
        Some(match self {
            Self::None => unreachable!(),
            Self::AlwaysFeedMax => moves.feed_max,
            Self::Depth2 if follow || secure => moves.feed_max,
            Self::Depth3 if follow || (secure && !ace) => moves.feed_max,
            Self::Depth3b if follow => moves.feed_max,
            Self::Depth3b if secure && ace => moves.feed_non_master,
            Self::Depth3b if secure => moves.feed_max,
            Self::Depth2 | Self::Depth3 | Self::Depth3b => moves.play_low,
        })
    }
}

#[derive(Clone, Copy, Debug)]
enum TrumpRule {
    None,
    LateTree,
    PimcTrumpLate,
    PimcTrumpAll,
}

impl TrumpRule {
    fn choose(self, game: &SuecaSimulatorGame) -> Option<u8> {
        let state = &game.state;
        match self {
            Self::None => None,
            Self::LateTree => {
                let (trump, discard) = strategy::eligible_moves(state)?;
                Some(learned::choose(game, trump, discard))
            }
            Self::PimcTrumpLate if state.trick_number < 7 => None,
            Self::PimcTrumpLate | Self::PimcTrumpAll if state.trick_number >= 9 => None,
            Self::PimcTrumpLate | Self::PimcTrumpAll => {
                let (_, discard) = strategy::eligible_moves_any_trick(state)?;
                (game.trick_points <= 2 && !is_master(unplayed_mask(game), discard))
                    .then_some(discard)
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum BasePolicy {
    HeuristicCurrent,
    HeuristicOld,
    PimcLateStrictWin(usize),
}

use BasePolicy::{HeuristicCurrent, HeuristicOld, PimcLateStrictWin};

#[derive(Clone, Copy)]
struct SeatPolicy {
    base: BasePolicy,
    feeding: FeedingRule,
    trump: TrumpRule,
}

#[derive(Clone, Copy)]
struct DecisionSeed {
    base_seed: u64,
    deal_idx: usize,
    orientation: u8,
}

impl DecisionSeed {
    fn for_state(self, state: &GameState) -> u64 {
        // The arm and the simulation order never enter the seed.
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

impl SeatPolicy {
    fn choose(self, game: &SuecaSimulatorGame, seed: DecisionSeed) -> (u8, bool) {
        let state = &game.state;
        let seat = state.current_player;
        let incumbent = match self.base {
            HeuristicCurrent => select_card_heuristic(game, seat),
            HeuristicOld => select_card_heuristic_old(game, seat),
            PimcLateStrictWin(worlds) => {
                let legal = state.legal_moves();
                if legal.count_ones() == 1 {
                    return (legal.trailing_zeros() as u8, false);
                }
                let objective = if state.trick_number < 5 {
                    PimcObjective::CardPoints
                } else {
                    PimcObjective::StrictWin
                };
                let stats = solve_pimc_rollout_stats_serial(game, worlds, seed.for_state(state));
                let card = select_best_move(&stats, objective)
                    .expect("non-terminal state has at least one legal move");
                return (card, false);
            }
        };
        let card = self
            .feeding
            .choose(game)
            .or_else(|| self.trump.choose(game))
            .unwrap_or(incumbent);
        (card, card != incumbent)
    }
}

#[derive(Clone, Copy)]
struct Scenario {
    opponents: BasePolicy,
    partner: BasePolicy,
    both_teammates: bool,
}

impl Scenario {
    fn policies(self, focal: u8, rules: Rules) -> [SeatPolicy; 4] {
        std::array::from_fn(|seat| {
            let seat = seat as u8;
            let base = if seat == focal {
                HeuristicCurrent
            } else if seat % 2 == focal {
                self.partner
            } else {
                self.opponents
            };
            let rules = if seat == focal || (self.both_teammates && seat % 2 == focal) {
                rules
            } else {
                INCUMBENT
            };
            SeatPolicy {
                base,
                feeding: rules.feeding,
                trump: rules.trump,
            }
        })
    }

    fn print(self, deals: usize) {
        let seats = if self.both_teammates { 2 } else { 1 };
        println!(
            "\n{seats}-seat adoption, current focal seat, {:?} partner, {:?} opponents (deals={deals}, hands={})",
            self.partner,
            self.opponents,
            2 * deals,
        );
    }
}

#[derive(Clone, Copy)]
struct Rules {
    feeding: FeedingRule,
    trump: TrumpRule,
}

const INCUMBENT: Rules = Rules {
    feeding: FeedingRule::None,
    trump: TrumpRule::None,
};

#[derive(Clone, Copy)]
struct HandResult {
    points: u8,
    changed: usize,
}

fn play_hand(
    mut game: SuecaSimulatorGame,
    scenario: Scenario,
    rules: Rules,
    seed: DecisionSeed,
) -> HandResult {
    let focal = seed.orientation;
    let policies = scenario.policies(focal, rules);
    let mut changed = 0;
    while !game.state.is_terminal() {
        let policy = policies[usize::from(game.state.current_player)];
        let (card, differs) = policy.choose(&game, seed);
        changed += usize::from(differs);
        play_legal(&mut game, card);
    }
    HandResult {
        points: team_points(&game.state, focal),
        changed,
    }
}

type DealResult = [HandResult; 2];

fn simulate_arms<const N: usize>(
    deals: &[SuecaSimulatorGame],
    base_seed: u64,
    scenario: Scenario,
    arms: [Rules; N],
) -> Vec<[DealResult; N]> {
    deals
        .par_iter()
        .enumerate()
        .map(|(deal_idx, &game)| {
            arms.map(|rules| {
                [0, 1].map(|orientation| {
                    let seed = DecisionSeed {
                        base_seed,
                        deal_idx,
                        orientation,
                    };
                    play_hand(game, scenario, rules, seed)
                })
            })
        })
        .collect()
}

const METRICS: [(&str, f64, &str); 5] = [
    ("card points", 1.0, ""),
    ("individual strict wins", 100.0, " pp"),
    ("individual win margin", 100.0, " pp"),
    ("net match points", 1.0, ""),
    ("legacy paired-deal wins", 100.0, " pp"),
];

fn deal_metrics(hands: DealResult) -> [f64; METRICS.len()] {
    let points = hands.map(|hand| hand.points);
    let [a, b] = points;
    let margin = |points: u8| match points.cmp(&TIE_POINTS) {
        Ordering::Greater => 1.0,
        Ordering::Equal => 0.0,
        Ordering::Less => -1.0,
    };
    let mean_points = (f64::from(a) + f64::from(b)) / 2.0;
    [
        mean_points,
        (f64::from(a > TIE_POINTS) + f64::from(b > TIE_POINTS)) / 2.0,
        (margin(a) + margin(b)) / 2.0,
        (f64::from(net_match_points(a)) + f64::from(net_match_points(b))) / 2.0,
        f64::from(mean_points > f64::from(TIE_POINTS)),
    ]
}

#[derive(Default)]
struct ArmTotals {
    points: u64,
    wins: usize,
    ties: usize,
    changed: usize,
}

impl ArmTotals {
    fn add(&mut self, hands: DealResult) {
        for hand in hands {
            self.points += u64::from(hand.points);
            self.wins += usize::from(hand.points > TIE_POINTS);
            self.ties += usize::from(hand.points == TIE_POINTS);
            self.changed += hand.changed;
        }
    }

    fn print(&self, label: &str, hands: usize) {
        let n = hands as f64;
        println!(
            "    {label}: strict wins {:.3}%, ties {:.3}%, mean pts {:.3}, changed actions {} ({:.4}/hand)",
            100.0 * self.wins as f64 / n,
            100.0 * self.ties as f64 / n,
            self.points as f64 / n,
            self.changed,
            self.changed as f64 / n,
        );
    }
}

fn print_comparison<const N: usize>(rows: &[[DealResult; N]], arm_idx: usize, label: &str) {
    let mut baseline = ArmTotals::default();
    let mut arm = ArmTotals::default();
    let mut differences: [PairedDifferences; METRICS.len()] = Default::default();
    for row in rows {
        baseline.add(row[0]);
        arm.add(row[arm_idx]);
        let base_metrics = deal_metrics(row[0]);
        let arm_metrics = deal_metrics(row[arm_idx]);
        for (i, diff) in differences.iter_mut().enumerate() {
            diff.add(arm_metrics[i] - base_metrics[i]);
        }
    }
    println!("  {label} minus baseline");
    let hands = 2 * rows.len();
    baseline.print("baseline", hands);
    arm.print("arm", hands);
    for ((name, scale, unit), diff) in METRICS.into_iter().zip(&differences) {
        println!("    {name} {}{unit}", diff.summary(rows.len(), scale));
    }
}

#[derive(Clone, Copy)]
struct InteractionMetrics {
    points: f64,
    strict_wins: f64,
    match_points: f64,
}

fn interaction([baseline, feeding, trump, both]: [f64; 4]) -> f64 {
    both - feeding - trump + baseline
}

fn deal_interaction(cells: [DealResult; 4]) -> InteractionMetrics {
    let metrics = cells.map(deal_metrics);
    InteractionMetrics {
        points: interaction(metrics.map(|m| m[0])),
        strict_wins: interaction(metrics.map(|m| m[1])),
        match_points: interaction(metrics.map(|m| m[3])),
    }
}

fn print_interaction<const N: usize>(rows: &[[DealResult; N]], indices: [usize; 4]) {
    let mut points = PairedDifferences::default();
    let mut wins = PairedDifferences::default();
    let mut match_points = PairedDifferences::default();
    for row in rows {
        let delta = deal_interaction(indices.map(|idx| row[idx]));
        points.add(delta.points);
        wins.add(delta.strict_wins);
        match_points.add(delta.match_points);
    }
    let n = rows.len();
    println!(
        "  Interaction (both - feeding - trump + baseline): card points {}, individual strict wins {} pp, net match points {}",
        points.summary(n, 1.0),
        wins.summary(n, 100.0),
        match_points.summary(n, 1.0),
    );
}

const FEEDING_ARMS: [FeedingRule; 4] = [
    FeedingRule::AlwaysFeedMax,
    FeedingRule::Depth2,
    FeedingRule::Depth3,
    FeedingRule::Depth3b,
];

fn run_feeding(
    deals: &[SuecaSimulatorGame],
    seed: u64,
    scenario: Scenario,
    feeding_rules: [FeedingRule; 4],
) {
    scenario.print(deals.len());
    let mut arms = [INCUMBENT; 5];
    for (arm, feeding) in arms[1..].iter_mut().zip(feeding_rules) {
        arm.feeding = feeding;
    }
    let rows = simulate_arms(deals, seed, scenario, arms);
    for (idx, feeding) in feeding_rules.into_iter().enumerate() {
        print_comparison(&rows, idx + 1, &format!("{feeding:?}"));
    }
}

fn generate_deals(count: usize, seed: u64) -> Vec<SuecaSimulatorGame> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..count).map(|_| random_deal(&mut rng)).collect()
}

fn run_part_a(heur_count: usize, pimc_count: usize, worlds: usize, seed: u64) {
    let heur_deals = generate_deals(heur_count, seed);
    let pimc_deals = generate_deals(pimc_count, seed);
    let pimc = PimcLateStrictWin(worlds);
    for (deals, opponents, partner, adoption_counts) in [
        (
            &heur_deals,
            HeuristicCurrent,
            HeuristicCurrent,
            &[false, true][..],
        ),
        (
            &heur_deals,
            HeuristicOld,
            HeuristicCurrent,
            &[false, true][..],
        ),
        (&heur_deals, HeuristicCurrent, HeuristicOld, &[false][..]),
        (&pimc_deals, pimc, HeuristicCurrent, &[false, true][..]),
        (&pimc_deals, pimc, pimc, &[false][..]),
    ] {
        for &both_teammates in adoption_counts {
            run_feeding(
                deals,
                seed,
                Scenario {
                    opponents,
                    partner,
                    both_teammates,
                },
                FEEDING_ARMS,
            );
        }
    }
}

fn run_part_b(heur_count: usize, pimc_count: usize, worlds: usize, seed: u64) {
    let feeding_rules = [FeedingRule::Depth2, FeedingRule::Depth3b];
    let trump_rules = [
        TrumpRule::LateTree,
        TrumpRule::PimcTrumpLate,
        TrumpRule::PimcTrumpAll,
    ];
    let mut arms = [INCUMBENT; 12];
    for (f, feeding) in feeding_rules.into_iter().enumerate() {
        arms[1 + f].feeding = feeding;
        for (t, trump) in trump_rules.into_iter().enumerate() {
            arms[3 + t].trump = trump;
            arms[6 + 3 * f + t] = Rules { feeding, trump };
        }
    }

    for (count, opponents) in [
        (heur_count, HeuristicCurrent),
        (pimc_count, PimcLateStrictWin(worlds)),
    ] {
        let deals = generate_deals(count, seed);
        let scenario = Scenario {
            opponents,
            partner: HeuristicCurrent,
            both_teammates: true,
        };
        scenario.print(deals.len());
        let rows = simulate_arms(&deals, seed, scenario, arms);
        for (f, feeding) in feeding_rules.into_iter().enumerate() {
            for (t, trump) in trump_rules.into_iter().enumerate() {
                println!("  Factorial pair {feeding:?} × {trump:?}");
                let [baseline, feed_only, trump_only, both] = [0, 1 + f, 3 + t, 6 + 3 * f + t];
                print_comparison(&rows, feed_only, "feeding alone");
                print_comparison(&rows, trump_only, "trump alone");
                print_comparison(&rows, both, "both together");
                print_interaction(&rows, [baseline, feed_only, trump_only, both]);
            }
        }
    }
}

const USAGE: &str = "usage:
  feeding_robustness part-a [heur_deals] [pimc_deals] [pimc_worlds] [seed]
  feeding_robustness pimc32 [deals] [seed]
  feeding_robustness part-b [heur_deals] [pimc_deals] [pimc_worlds] [seed]";

fn arg<T: std::str::FromStr>(args: &mut impl Iterator<Item = String>, default: T, name: &str) -> T {
    args.next().map_or(default, |value| {
        value
            .parse()
            .unwrap_or_else(|_| cli_error(&format!("Invalid {name}: {value}")))
    })
}

fn cli_error(message: &str) -> ! {
    eprintln!("{message}\n{USAGE}");
    std::process::exit(2);
}

fn print_header(mode: &str, seed: u64) {
    println!("{mode}, seed={seed}. Each deal uses focal seats 0 and 1.");
    println!("Changed actions compare the applied card with the incumbent at the same state.");
    println!("Deltas use paired normal 95% confidence intervals clustered by deal.");
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap_or_default();
    match mode.as_str() {
        "part-a" | "part-b" => {
            let part_a = mode == "part-a";
            let heur_deals = arg(
                &mut args,
                if part_a { 20_000 } else { 50_000 },
                "heur_deals",
            );
            let pimc_deals = arg(&mut args, if part_a { 2_500 } else { 3_000 }, "pimc_deals");
            let worlds = arg(&mut args, 16, "pimc_worlds");
            let seed = arg(&mut args, if part_a { 719_203 } else { 913_457 }, "seed");
            if heur_deals == 0 || pimc_deals == 0 || worlds == 0 || args.next().is_some() {
                cli_error("Expected positive deal and world counts and no extra arguments.");
            }
            print_header(&mode, seed);
            if part_a {
                run_part_a(heur_deals, pimc_deals, worlds, seed);
            } else {
                run_part_b(heur_deals, pimc_deals, worlds, seed);
            }
        }
        "pimc32" => {
            let count = arg(&mut args, 1_000, "deals");
            let seed = arg(&mut args, 829_301, "seed");
            if count == 0 || args.next().is_some() {
                cli_error("Expected a positive deal count and no extra arguments.");
            }
            print_header(&mode, seed);
            run_feeding(
                &generate_deals(count, seed),
                seed,
                Scenario {
                    opponents: PimcLateStrictWin(32),
                    partner: HeuristicCurrent,
                    both_teammates: true,
                },
                [
                    FeedingRule::Depth2,
                    FeedingRule::Depth3,
                    FeedingRule::Depth3b,
                    FeedingRule::AlwaysFeedMax,
                ],
            );
        }
        _ => cli_error("Expected an experiment mode."),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feeding_and_trump_eligibility_are_disjoint_in_full_games() {
        let mut feeding_states = 0;
        let mut trump_states = 0;
        let mut late_trump_states = 0;
        for mut game in generate_deals(500, 217) {
            for _ in 0..40 {
                assert!(!game.state.is_terminal());
                let feeding = eligible_feeding_moves(&game).is_some();
                let trump = strategy::eligible_moves_any_trick(&game.state).is_some();
                let late_trump = strategy::eligible_moves(&game.state).is_some();
                assert!(!(feeding && trump));
                assert!(!(feeding && late_trump));
                feeding_states += usize::from(feeding);
                trump_states += usize::from(trump);
                late_trump_states += usize::from(late_trump);
                let card = select_card_heuristic(&game, game.state.current_player);
                play_legal(&mut game, card);
            }
            assert!(game.state.is_terminal());
        }
        assert!(feeding_states > 0 && trump_states > 0 && late_trump_states > 0);
    }

    fn swap_hidden_cards(mut game: SuecaSimulatorGame) -> Option<SuecaSimulatorGame> {
        let ego = usize::from(game.state.current_player);
        for a in (0..4).filter(|&seat| seat != ego) {
            for b in (a + 1..4).filter(|&seat| seat != ego) {
                let allowed =
                    |card: u8, seat| game.voids[seat] & (1u8 << CARD_SUIT[usize::from(card)]) == 0;
                let from_a = cards(game.state.hands[a]).find(|&card| allowed(card, b));
                let from_b = cards(game.state.hands[b]).find(|&card| allowed(card, a));
                if let (Some(from_a), Some(from_b)) = (from_a, from_b) {
                    let swap = (1 << from_a) | (1 << from_b);
                    game.state.hands[a] ^= swap;
                    game.state.hands[b] ^= swap;
                    return Some(game);
                }
            }
        }
        None
    }

    #[test]
    fn feeding_features_and_choices_are_invariant_to_hidden_reallocation() {
        let mut checked = 0;
        for mut game in generate_deals(200, 4242) {
            while !game.state.is_terminal() {
                if let Some(alternate) = swap_hidden_cards(game) {
                    let original_moves = eligible_feeding_moves(&game);
                    let alternate_moves = eligible_feeding_moves(&alternate);
                    assert_eq!(original_moves, alternate_moves);
                    if let (Some(original), Some(reallocated)) = (original_moves, alternate_moves) {
                        assert_eq!(
                            FeedingFeatures::from_game(&game, original),
                            FeedingFeatures::from_game(&alternate, reallocated),
                        );
                        for card in [
                            original.play_low,
                            original.feed_max,
                            original.feed_non_master,
                        ] {
                            assert_eq!(
                                is_master(unplayed_mask(&game), card),
                                is_master(unplayed_mask(&alternate), card),
                            );
                        }
                        checked += 1;
                    }
                    for rule in FEEDING_ARMS {
                        assert_eq!(rule.choose(&game), rule.choose(&alternate));
                    }
                }
                let card = select_card_heuristic(&game, game.state.current_player);
                play_legal(&mut game, card);
            }
        }
        assert!(checked >= 100);
    }

    #[test]
    fn factorial_interaction_is_zero_for_none_and_for_additive_effects() {
        let scenario = Scenario {
            opponents: HeuristicCurrent,
            partner: HeuristicCurrent,
            both_teammates: true,
        };
        let feeding_only = Rules {
            feeding: FeedingRule::Depth2,
            ..INCUMBENT
        };
        let trump_only = Rules {
            trump: TrumpRule::PimcTrumpAll,
            ..INCUMBENT
        };
        let deals = generate_deals(20, 522);
        let rows = simulate_arms(&deals, 522, scenario, [INCUMBENT, feeding_only, trump_only]);
        let assert_zero = |delta: InteractionMetrics| {
            assert_eq!(delta.points, 0.0);
            assert_eq!(delta.strict_wins, 0.0);
            assert_eq!(delta.match_points, 0.0);
        };
        for [baseline, feeding, trump] in rows {
            assert_zero(deal_interaction([baseline, baseline, trump, trump]));
            assert_zero(deal_interaction([baseline, feeding, baseline, feeding]));
        }

        let hands = |points: [u8; 2]| points.map(|points| HandResult { points, changed: 0 });
        let [baseline, feeding, trump, both] = [[58, 60], [62, 60], [58, 61], [62, 61]].map(hands);
        assert_zero(deal_interaction([baseline, feeding, trump, both]));
        let delta = deal_interaction([baseline, feeding, trump, baseline]);
        assert_eq!(delta.points, -2.5);
        assert_eq!(delta.strict_wins, -1.0);
        assert_eq!(delta.match_points, -1.5);
    }

    fn fixture(
        hands: [&[u8]; 4],
        leader: u8,
        trick: &[u8],
        next_opponent_voids: u8,
    ) -> SuecaSimulatorGame {
        let hands = hands.map(|hand| hand.iter().fold(0, |mask, &card| mask | (1 << card)));
        let mut game = SuecaSimulatorGame::new(hands, 3, leader);
        for &card in trick {
            play_legal(&mut game, card);
        }
        assert_eq!(game.state.current_player, 2);
        game.voids[1] = next_opponent_voids;
        game
    }

    #[test]
    fn feeding_rules_match_legal_actions_on_concrete_hands() {
        let void_hearts_and_spades = (1 << 0) | (1 << 3);
        let cases = [
            // Following suit with the next opponent still a threat.
            (
                fixture([&[7, 21], &[9, 22], &[0, 8, 19], &[1, 23]], 0, &[7, 1], 0),
                true,
                false,
                [8, 8, 8, 8],
            ),
            // Void and secure. Higher hearts and trumps are excluded by public voids.
            (
                fixture(
                    [&[7, 9], &[22, 23], &[10, 18], &[1, 32]],
                    0,
                    &[7, 1],
                    void_hearts_and_spades,
                ),
                false,
                true,
                [18, 18, 18, 18],
            ),
            // Void and insecure, with an outstanding higher heart and trump.
            (
                fixture([&[7, 21], &[9, 32], &[10, 18], &[1, 23]], 0, &[7, 1], 0),
                false,
                false,
                [18, 10, 10, 10],
            ),
            // Fourth seat is secure. Depth3b feeds the king instead of the off-suit ace.
            (
                fixture(
                    [&[7, 21], &[1, 32], &[10, 17, 19], &[2, 23]],
                    1,
                    &[1, 7, 2],
                    0,
                ),
                false,
                true,
                [19, 19, 10, 17],
            ),
            // Depth3b falls back to the low card when all point cards are masters.
            (
                fixture(
                    [&[7, 21], &[1, 32], &[10, 19, 28], &[2, 23]],
                    1,
                    &[1, 7, 2],
                    0,
                ),
                false,
                true,
                [19, 19, 10, 10],
            ),
        ];
        for (game, follow, secure, expected) in cases {
            let moves = eligible_feeding_moves(&game).expect("fixture must be feeding eligible");
            let features = FeedingFeatures::from_game(&game, moves);
            assert_eq!(features.must_follow_suit, follow);
            assert_eq!(features.partner_boss_secure, secure);
            assert_eq!(FeedingRule::None.choose(&game), None);
            for (rule, expected) in FEEDING_ARMS.into_iter().zip(expected) {
                let card = rule
                    .choose(&game)
                    .expect("eligible rule must choose a card");
                assert_eq!(card, expected, "{rule:?}");
                assert_ne!(game.state.legal_moves() & (1 << card), 0);
            }
        }
    }
}
