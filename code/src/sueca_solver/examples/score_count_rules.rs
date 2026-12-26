#[allow(dead_code)]
mod strategy;

use std::cmp::Reverse;
use std::io;

use rand::{SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use strategy::{PairedDifferences, TIE_POINTS, play_legal, random_deal, team_points};
use sueca_solver::engine::{CARD_POINTS, CARD_RANK, CARD_SUIT, GameState, next_player_after};
use sueca_solver::handbook::SurgicalConfig;
use sueca_solver::neural::{NeuralNet, NeuralSelectMode, PlayHistory};
use sueca_solver::pimc::net_match_points;
use sueca_solver::simulator::SuecaSimulatorGame;

const DECK: u64 = (1 << 40) - 1;
const DEFAULT_SEED: u64 = 20_261_901;
const ACE_RANK: u8 = 9;
const SEVEN_RANK: u8 = 8;

fn suit(card: u8) -> u8 {
    CARD_SUIT[usize::from(card)]
}

fn rank(card: u8) -> u8 {
    CARD_RANK[usize::from(card)]
}

fn points(card: u8) -> u8 {
    CARD_POINTS[usize::from(card)]
}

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

fn highest_value(cards: impl Iterator<Item = u8>) -> Option<u8> {
    cards.max_by_key(|&card| (points(card), rank(card), Reverse(card)))
}

#[derive(Clone, Copy)]
struct ScoreCountConfig {
    feed_4th_ace_late_or_clinch: bool,
    feed_4th_ace_always: bool,
    feed_3rd_ace_clinch: bool,
    no_trump_lead_when_out_zero: bool,
    pull_last_trumps_with_masters: bool,
    clinch_61_cashout_lead: bool,
    zero_pt_ruff_skip_2nd: bool,
    protect_big_trump_on_zero: bool,
    ruff_high_when_clinches_61: bool,
}

impl ScoreCountConfig {
    const NONE: Self = Self {
        feed_4th_ace_late_or_clinch: false,
        feed_4th_ace_always: false,
        feed_3rd_ace_clinch: false,
        no_trump_lead_when_out_zero: false,
        pull_last_trumps_with_masters: false,
        clinch_61_cashout_lead: false,
        zero_pt_ruff_skip_2nd: false,
        protect_big_trump_on_zero: false,
        ruff_high_when_clinches_61: false,
    };

    fn choose(self, game: &SuecaSimulatorGame, played: u64) -> u8 {
        let state = &game.state;
        let seat = state.current_player;
        let hand = state.hands[usize::from(seat)];
        let legal = state.legal_moves();
        if legal.is_power_of_two() {
            return legal.trailing_zeros() as u8;
        }

        let unseen = DECK & !played & !hand;
        // The baseline consumes the unplayed union. Supply it with no hidden ownership.
        let mut public_game = *game;
        public_game.state.hands = [0; 4];
        public_game.state.hands[usize::from(seat)] = hand;
        public_game.state.hands[usize::from(next_player_after(seat))] = unseen;
        public_game.state.hash = 0;
        let baseline = SurgicalConfig::HANDBOOK_PLAY.choose(&public_game, played);

        let trump_mask = suit_mask(state.trump);
        let turn = PublicTurn {
            game: &public_game,
            hand,
            unseen,
            trumps: legal & trump_mask,
            non_trumps: legal & !trump_mask,
            out_trumps: (unseen & trump_mask).count_ones(),
            own_score: if seat % 2 == 0 {
                state.team_02_score
            } else {
                state.team_13_score
            },
        };

        let override_card = if game.current_trick_len == 0 {
            self.lead(&turn, baseline)
        } else if legal & suit_mask(state.led_suit) != 0 {
            None
        } else if state.current_trick_winner == seat ^ 2 {
            self.feed(&turn)
        } else {
            self.ruff(&turn, baseline)
        };
        override_card.unwrap_or(baseline)
    }

    fn lead(self, turn: &PublicTurn<'_>, baseline: u8) -> Option<u8> {
        let state = &turn.game.state;
        let seat = state.current_player;
        if self.clinch_61_cashout_lead {
            let cashable = cards(turn.trumps | turn.non_trumps).filter(|&card| {
                turn.clinches(points(card))
                    && turn.is_boss(card)
                    && (suit(card) == state.trump
                        || turn.out_trumps == 0
                        || [seat ^ 1, seat ^ 3]
                            .into_iter()
                            .all(|opponent| !turn.known_void(opponent, suit(card))))
            });
            if let Some(card) = cashable.max_by_key(|&card| {
                (
                    suit(card) == state.trump,
                    points(card),
                    rank(card),
                    Reverse(card),
                )
            }) {
                return Some(card);
            }
        }

        if self.no_trump_lead_when_out_zero && turn.out_trumps == 0 && suit(baseline) == state.trump
        {
            return highest_value(cards(turn.non_trumps).filter(|&card| turn.is_boss(card)))
                .or_else(|| cards(turn.non_trumps).min_by_key(|&card| (rank(card), card)));
        }

        if self.pull_last_trumps_with_masters
            && (1..=2).contains(&turn.out_trumps)
            && cards(turn.non_trumps).any(|card| rank(card) >= SEVEN_RANK && turn.is_boss(card))
        {
            return cards(turn.trumps).max().filter(|&card| turn.is_boss(card));
        }
        None
    }

    fn feed(self, turn: &PublicTurn<'_>) -> Option<u8> {
        let game = turn.game;
        let ace_clinches = turn.clinches(game.trick_points + 11);
        let ace = || cards(turn.non_trumps).find(|&card| rank(card) == ACE_RANK);
        match game.current_trick_len {
            3 if self.feed_4th_ace_always => highest_value(cards(turn.non_trumps)),
            3 if self.feed_4th_ace_late_or_clinch
                && (ace_clinches || (game.state.trick_number >= 4 && turn.out_trumps > 0)) =>
            {
                ace()
            }
            2 if self.feed_3rd_ace_clinch
                && ace_clinches
                && turn.secure_against_later_seats(game.state.current_trick_best_card) =>
            {
                ace()
            }
            _ => None,
        }
    }

    fn ruff(self, turn: &PublicTurn<'_>, baseline: u8) -> Option<u8> {
        let game = turn.game;
        let state = &game.state;
        if suit(baseline) != state.trump || !turn.beats(baseline, state.current_trick_best_card) {
            return None;
        }

        // A clinching higher trump also satisfies the rule's minimum-pot exception.
        if self.ruff_high_when_clinches_61
            && let Some(high) = highest_value(cards(turn.trumps))
            && rank(high) > rank(baseline)
            && turn.clinches(game.trick_points + points(high))
            && turn.secure_against_later_seats(high)
        {
            return Some(high);
        }

        if game.trick_points == 0
            && ((self.zero_pt_ruff_skip_2nd
                && game.current_trick_len == 1
                && state.trick_number <= 6
                && turn.own_score <= TIE_POINTS)
                || (self.protect_big_trump_on_zero
                    && state.trick_number <= 7
                    && points(baseline) >= 10
                    && !turn.clinches(points(baseline))))
        {
            return turn.safe_discard();
        }
        None
    }
}

struct PublicTurn<'a> {
    game: &'a SuecaSimulatorGame,
    hand: u64,
    unseen: u64,
    trumps: u64,
    non_trumps: u64,
    out_trumps: u32,
    own_score: u8,
}

impl PublicTurn<'_> {
    fn clinches(&self, gained: u8) -> bool {
        self.own_score <= TIE_POINTS && self.own_score + gained > TIE_POINTS
    }

    fn is_boss(&self, card: u8) -> bool {
        let higher = !((1u64 << (card + 1)) - 1);
        self.unseen & suit_mask(suit(card)) & higher == 0
    }

    fn known_void(&self, seat: u8, suit: u8) -> bool {
        self.game.voids[usize::from(seat)] & (1 << suit) != 0
    }

    fn beats(&self, challenger: u8, winner: u8) -> bool {
        let state = &self.game.state;
        GameState::beats_card(challenger, winner, state.trump, state.led_suit)
    }

    fn secure_against_later_seats(&self, winner: u8) -> bool {
        let mut seat = self.game.state.current_player;
        for _ in self.game.current_trick_len + 1..4 {
            seat = next_player_after(seat);
            if cards(self.unseen)
                .any(|card| !self.known_void(seat, suit(card)) && self.beats(card, winner))
            {
                return false;
            }
        }
        true
    }

    fn safe_discard(&self) -> Option<u8> {
        cards(self.non_trumps)
            .filter(|&card| {
                if points(card) != 0 {
                    return false;
                }
                let seven = 10 * suit(card) + SEVEN_RANK;
                let held = self.hand & suit_mask(suit(card));
                let sole_seven_guard = held == (1 << card) | (1 << seven) && !self.is_boss(seven);
                !sole_seven_guard
            })
            .min_by_key(|&card| {
                let singleton = (self.hand & suit_mask(suit(card))).is_power_of_two();
                (!(self.trumps != 0 && singleton), rank(card), card)
            })
    }
}

macro_rules! arms {
    ($($rule:ident),+ $(,)?) => {
        const ARMS: &[(&str, ScoreCountConfig)] = &[
            ("Handbook Play", ScoreCountConfig::NONE),
            $((stringify!($rule), ScoreCountConfig {
                $rule: true,
                ..ScoreCountConfig::NONE
            }),)+
            ("Conditional Ace feeds", ScoreCountConfig {
                feed_4th_ace_late_or_clinch: true,
                feed_3rd_ace_clinch: true,
                ..ScoreCountConfig::NONE
            }),
            ("Trump management", ScoreCountConfig {
                no_trump_lead_when_out_zero: true,
                pull_last_trumps_with_masters: true,
                zero_pt_ruff_skip_2nd: true,
                protect_big_trump_on_zero: true,
                ..ScoreCountConfig::NONE
            }),
        ];

        #[cfg(test)]
        const ALL: ScoreCountConfig = ScoreCountConfig { $($rule: true,)+ };
    }
}

arms!(
    feed_4th_ace_late_or_clinch,
    feed_4th_ace_always,
    feed_3rd_ace_clinch,
    no_trump_lead_when_out_zero,
    pull_last_trumps_with_masters,
    clinch_61_cashout_lead,
    zero_pt_ruff_skip_2nd,
    protect_big_trump_on_zero,
    ruff_high_when_clinches_61,
);

const METRICS: [(&str, f64); 4] = [
    ("Card points", 1.0),
    ("Strict win (%)", 100.0),
    ("Win margin (pp)", 100.0),
    ("Net match points", 1.0),
];
type Metrics = [f64; METRICS.len()];

fn hand_metrics(points: u8) -> Metrics {
    let win = f64::from(points > TIE_POINTS);
    let loss = f64::from(points < TIE_POINTS);
    [
        f64::from(points),
        win,
        win - loss,
        f64::from(net_match_points(points)),
    ]
}

fn play_hand(
    mut game: SuecaSimulatorGame,
    config: ScoreCountConfig,
    reference: Option<&NeuralNet>,
    focal: u8,
) -> u8 {
    let mut history = PlayHistory::new();
    let mut played = 0;
    while !game.state.is_terminal() {
        let seat = game.state.current_player;
        let legal = game.state.legal_moves();
        let card = if legal.is_power_of_two() {
            legal.trailing_zeros() as u8
        } else if seat % 2 == focal {
            config.choose(&game, played)
        } else if let Some(net) = reference {
            net.select_card_neural(&game, &history, NeuralSelectMode::QHybrid)
        } else {
            SurgicalConfig::HANDBOOK_PLAY.choose(&game, played)
        };
        play_legal(&mut game, card);
        history.push(card, seat);
        played |= 1 << card;
    }
    team_points(&game.state, focal)
}

fn benchmark(deals: &[SuecaSimulatorGame], label: &str, reference: Option<&NeuralNet>) {
    let rows: Vec<Vec<Metrics>> = deals
        .par_iter()
        .map(|&game| {
            ARMS.iter()
                .map(|&(_, config)| {
                    let first = hand_metrics(play_hand(game, config, reference, 0));
                    let second = hand_metrics(play_hand(game, config, reference, 1));
                    std::array::from_fn(|metric| (first[metric] + second[metric]) / 2.0)
                })
                .collect()
        })
        .collect();

    println!("\nHead-to-head vs {label}");
    print!("\n| Arm |");
    for (name, _) in METRICS {
        print!(" {name} |");
    }
    println!("\n| --- | ---: | ---: | ---: | ---: |");
    for (arm, &(name, _)) in ARMS.iter().enumerate() {
        print_row(name, &rows, arm, false);
    }
    println!("\nPaired changes from Handbook Play against the same reference");
    print!("\n| Arm |");
    for (index, (name, _)) in METRICS.into_iter().enumerate() {
        print!(" {} |", if index == 1 { "Strict win (pp)" } else { name });
    }
    println!("\n| --- | ---: | ---: | ---: | ---: |");
    for (arm, &(name, _)) in ARMS.iter().enumerate().skip(1) {
        print_row(name, &rows, arm, true);
    }
}

fn print_row(name: &str, rows: &[Vec<Metrics>], arm: usize, delta: bool) {
    let mut estimates: [PairedDifferences; METRICS.len()] = Default::default();
    for row in rows {
        for (index, estimate) in estimates.iter_mut().enumerate() {
            let control = if delta { row[0][index] } else { 0.0 };
            estimate.add(row[arm][index] - control);
        }
    }
    print!("| {name} |");
    for ((_, scale), estimate) in METRICS.into_iter().zip(estimates) {
        print!(" {} |", estimate.summary(rows.len(), scale));
    }
    println!();
}

fn main() -> io::Result<()> {
    const USAGE: &str = "usage: score_count_rules <v3_s2_weights> [deals=3000] [seed=20261901]";
    let invalid_args = || io::Error::new(io::ErrorKind::InvalidInput, USAGE);
    let mut args = std::env::args_os().skip(1);
    let weights = args.next().ok_or_else(invalid_args)?;
    let mut parse = |default| {
        args.next().map_or(Ok(default), |arg| {
            arg.to_str()
                .and_then(|value| value.parse::<u64>().ok())
                .ok_or_else(invalid_args)
        })
    };
    let count = usize::try_from(parse(3_000)?).map_err(|_| invalid_args())?;
    let seed = parse(DEFAULT_SEED)?;
    if count == 0 || args.next().is_some() {
        return Err(invalid_args());
    }
    let net = NeuralNet::load(weights)?;
    let mut rng = StdRng::seed_from_u64(seed);
    let deals: Vec<_> = (0..count).map(|_| random_deal(&mut rng)).collect();
    println!("{count} paired deals | seed={seed} | both partnerships per deal");
    println!("Direct uses QHybrid. Intervals are deal-clustered normal 95% CIs.");
    benchmark(&deals, "Handbook Play", None);
    benchmark(&deals, "v3_s2 Direct", Some(&net));
    Ok(())
}

#[cfg(test)]
mod tests {
    use rand::seq::SliceRandom;

    use super::*;

    fn permute_hidden(game: SuecaSimulatorGame, rng: &mut StdRng) -> SuecaSimulatorGame {
        let state = &game.state;
        let mut permuted = game;
        let mut hidden: Vec<_> = (0..4)
            .filter(|&seat| seat != usize::from(state.current_player))
            .flat_map(|seat| cards(state.hands[seat]).map(move |card| (seat, card)))
            .collect();
        hidden.shuffle(rng);
        for pair in hidden.chunks_exact(2) {
            let [(a, first), (b, second)] = [pair[0], pair[1]];
            if a != b
                && game.voids[a] & (1 << suit(second)) == 0
                && game.voids[b] & (1 << suit(first)) == 0
            {
                let swap = (1 << first) | (1 << second);
                permuted.state.hands[a] ^= swap;
                permuted.state.hands[b] ^= swap;
            }
        }
        let mut rehashed = GameState::new(permuted.state.hands, state.trump, state.current_player);
        rehashed.set_led_suit(state.led_suit);
        permuted.state.hash = rehashed.hash;
        permuted
    }

    #[test]
    fn score_count_rules_are_legal_and_hidden_hand_invariant() {
        let mut deals = StdRng::seed_from_u64(DEFAULT_SEED);
        let mut shuffles = StdRng::seed_from_u64(DEFAULT_SEED + 1);
        let mut changed_by_position = [0; 4];
        let mut changed_by_seat = [0; 4];
        let mut overrides = 0;
        for deal in 0..40 {
            let mut game = random_deal(&mut deals);
            let mut played = 0;
            for ply in 0..40 {
                let state = &game.state;
                let seat = usize::from(state.current_player);
                let legal = state.legal_moves();
                let baseline = SurgicalConfig::HANDBOOK_PLAY.choose(&game, played);
                assert_eq!(ScoreCountConfig::NONE.choose(&game, played), baseline);
                let card = ALL.choose(&game, played);
                assert!(
                    card < 40 && legal & (1 << card) != 0,
                    "deal {deal}, ply {ply}"
                );
                overrides += usize::from(card != baseline);
                let arm_cards: Vec<_> = ARMS
                    .iter()
                    .map(|&(_, config)| config.choose(&game, played))
                    .collect();
                for (&(name, _), &arm_card) in ARMS.iter().zip(&arm_cards) {
                    assert!(
                        arm_card < 40 && legal & (1 << arm_card) != 0,
                        "{name}, deal {deal}, ply {ply}"
                    );
                }
                for _ in 0..4 {
                    let permuted = permute_hidden(game, &mut shuffles);
                    assert_eq!(state.hands[seat], permuted.state.hands[seat]);
                    assert_eq!(legal, permuted.state.legal_moves());
                    if state.hands != permuted.state.hands && !legal.is_power_of_two() {
                        changed_by_position[game.current_trick_len] += 1;
                        changed_by_seat[seat] += 1;
                    }
                    assert_eq!(
                        ALL.choose(&permuted, played),
                        card,
                        "deal {deal}, ply {ply}"
                    );
                }
                play_legal(&mut game, card);
                played |= 1 << card;
            }
            assert!(game.state.is_terminal());
            assert_eq!(played, DECK);
        }
        assert!(changed_by_position.into_iter().all(|count| count > 0));
        assert!(changed_by_seat.into_iter().all(|count| count > 0));
        assert!(overrides > 0);
    }
}
