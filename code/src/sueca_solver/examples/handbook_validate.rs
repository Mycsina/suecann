#[allow(dead_code)]
mod strategy;

use std::cmp::Reverse;
use std::io;
use std::time::Instant;

use rand::{SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use strategy::{
    PairedDifferences, TIE_POINTS, eligible_moves_any_trick, play_legal, random_deal, team_points,
};
use sueca_solver::engine::{CARD_POINTS, CARD_RANK, CARD_SUIT, GameState, next_player_after};
use sueca_solver::heuristic::{RolloutPolicy, select_card_with_policy};
use sueca_solver::neural::{NeuralNet, NeuralSelectMode, PlayHistory};
use sueca_solver::pimc::{
    PimcObjective, net_match_points, select_best_move, solve_pimc_rollout_stats_serial_with_policy,
};
use sueca_solver::simulator::SuecaSimulatorGame;

const DECK: u64 = (1 << 40) - 1;
const DEFAULT_SEED: u64 = 20_261_601;
const PIMC_WORLDS: usize = 32;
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

fn bit(card: u8) -> u64 {
    1 << card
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

fn is_boss_in_suit(card: u8, unseen_mask: u64) -> bool {
    unseen_mask & suit_mask(suit(card)) & !((bit(card) << 1) - 1) == 0
}

fn lowest(mask: u64) -> Option<u8> {
    cards(mask).min_by_key(|&card| (rank(card), card))
}

fn best_feed(mask: u64, allow_ace: bool) -> Option<u8> {
    cards(mask)
        .filter(|&card| points(card) >= 2 && (allow_ace || rank(card) != ACE_RANK))
        .max_by_key(|&card| (points(card), rank(card), Reverse(card)))
}

#[derive(Clone, Copy)]
struct HandbookConfig {
    h1_trump: bool,
    h2_feed: bool,
    h3_lead: bool,
    h4_follow: bool,
}

impl HandbookConfig {
    fn choose(self, game: &SuecaSimulatorGame, played_mask: u64) -> u8 {
        let turn = Turn::new(game, played_mask);
        if turn.legal.is_power_of_two() {
            return turn.legal.trailing_zeros() as u8;
        }

        let card = if game.current_trick_len == 0 {
            self.h3_lead.then(|| turn.lead())
        } else if turn.hand & suit_mask(game.state.led_suit) != 0 {
            self.h4_follow
                .then(|| turn.follow(self.h2_feed))
                .flatten()
                .or_else(|| {
                    (self.h2_feed && turn.partner_winning())
                        .then(|| turn.feed())
                        .flatten()
                })
        } else if turn.partner_winning() {
            self.h2_feed.then(|| turn.feed()).flatten()
        } else {
            self.h1_trump.then(|| turn.ruff_or_discard()).flatten()
        };

        // HeuristicCurrent's hand union is the public set of cards absent from play history.
        card.unwrap_or_else(|| {
            select_card_with_policy(game, turn.seat, RolloutPolicy::HeuristicCurrent)
        })
    }
}

struct Turn<'a> {
    game: &'a SuecaSimulatorGame,
    seat: u8,
    hand: u64,
    legal: u64,
    unseen: u64,
    own_score: u8,
    opp_score: u8,
    trumps: u64,
    non_trumps: u64,
    out_trumps: u32,
}

impl<'a> Turn<'a> {
    fn new(game: &'a SuecaSimulatorGame, played_mask: u64) -> Self {
        let state = &game.state;
        let seat = state.current_player;
        let hand = state.hands[usize::from(seat)];
        let legal = state.legal_moves();
        let unseen = DECK & !hand & !played_mask;
        let trump_mask = suit_mask(state.trump);
        let (own_score, opp_score) = if seat % 2 == 0 {
            (state.team_02_score, state.team_13_score)
        } else {
            (state.team_13_score, state.team_02_score)
        };

        Self {
            game,
            seat,
            hand,
            legal,
            unseen,
            own_score,
            opp_score,
            trumps: legal & trump_mask,
            non_trumps: legal & !trump_mask,
            out_trumps: (unseen & trump_mask).count_ones(),
        }
    }

    fn partner_winning(&self) -> bool {
        self.game.state.current_trick_winner == self.seat ^ 2
    }

    fn winner_is_boss(&self) -> bool {
        is_boss_in_suit(self.game.state.current_trick_best_card, self.unseen)
    }

    fn known_void(&self, seat: u8, suit: u8) -> bool {
        self.game.voids[usize::from(seat)] & (1 << suit) != 0
    }

    fn opponent_void_count(&self, suit: u8) -> usize {
        [self.seat ^ 1, self.seat ^ 3]
            .into_iter()
            .filter(|&seat| self.known_void(seat, suit))
            .count()
    }

    fn later_opponent_void_in_led(&self) -> bool {
        std::iter::successors(Some(next_player_after(self.seat)), |&seat| {
            Some(next_player_after(seat))
        })
        .take(3 - self.game.current_trick_len)
        .any(|seat| (seat ^ self.seat) & 1 != 0 && self.known_void(seat, self.game.state.led_suit))
    }

    fn beats_winner(&self, card: u8) -> bool {
        let state = &self.game.state;
        GameState::beats_card(
            card,
            state.current_trick_best_card,
            state.trump,
            state.led_suit,
        )
    }

    // H1
    fn ruff_or_discard(&self) -> Option<u8> {
        let (trump, discard) = eligible_moves_any_trick(&self.game.state)?;
        if self.game.trick_points == 0 && self.game.state.trick_number <= 7 && self.own_score <= 54
        {
            Some(discard)
        } else {
            Some(trump)
        }
    }

    // H2
    fn feed(&self) -> Option<u8> {
        let low = || lowest(self.non_trumps).or_else(|| lowest(self.legal));
        let state = &self.game.state;
        match self.game.current_trick_len {
            3 => best_feed(self.non_trumps, true).or_else(low),
            2 => {
                if suit(state.current_trick_best_card) == state.trump
                    || !self.winner_is_boss()
                    || self.known_void(next_player_after(self.seat), state.led_suit)
                {
                    low()
                } else {
                    let allow_ace = self.out_trumps >= 7 || self.own_score >= 45;
                    best_feed(self.non_trumps, allow_ace).or_else(low)
                }
            }
            _ => None,
        }
    }

    // H3
    fn lead(&self) -> u8 {
        let state = &self.game.state;
        let own_trumps = self.trumps.count_ones();
        let score_diff = i16::from(self.own_score) - i16::from(self.opp_score);
        if own_trumps >= 4
            || (own_trumps >= 1 && score_diff <= -17 && (38..=59).contains(&self.opp_score))
        {
            let trump_ace = 10 * state.trump + ACE_RANK;
            if self.out_trumps > 0 && self.trumps & bit(trump_ace) != 0 {
                return trump_ace;
            }
            return lowest(self.trumps).expect("trump lead requires a trump");
        }

        if own_trumps >= 1 && state.trick_number <= 4 {
            let singleton = cards(self.non_trumps)
                .filter(|&card| {
                    points(card) == 0 && (self.hand & suit_mask(suit(card))).is_power_of_two()
                })
                .min_by_key(|&card| (self.opponent_void_count(suit(card)) > 0, rank(card), card));
            if let Some(card) = singleton {
                return card;
            }
        }

        let ace = cards(self.non_trumps)
            .filter(|&card| rank(card) == ACE_RANK && self.opponent_void_count(suit(card)) == 0)
            .map(|card| ((self.unseen & suit_mask(suit(card))).count_ones(), card))
            .filter(|&(unseen, _)| {
                (own_trumps == 0 && unseen <= 6) || self.out_trumps >= 8 || self.own_score >= 41
            })
            .min();
        if let Some((_, card)) = ace {
            return card;
        }

        cards(self.non_trumps)
            .filter(|&card| {
                let ace = suit(card) * 10 + ACE_RANK;
                rank(card) != SEVEN_RANK
                    || is_boss_in_suit(card, self.unseen)
                    || self.hand & bit(ace) != 0
            })
            .min_by_key(|&card| {
                (
                    self.opponent_void_count(suit(card)),
                    points(card),
                    rank(card),
                    card,
                )
            })
            .or_else(|| lowest(self.trumps))
            .or_else(|| lowest(self.legal))
            .expect("non-terminal leader has a legal move")
    }

    // H4
    fn follow(&self, h2_feed: bool) -> Option<u8> {
        if self.partner_winning() {
            match self.game.current_trick_len {
                2 => {
                    if !self.winner_is_boss() && !self.later_opponent_void_in_led() {
                        let overtake = cards(self.legal)
                            .filter(|&card| points(card) >= 10 && self.beats_winner(card))
                            .max_by_key(|&card| rank(card));
                        if overtake.is_some() {
                            return overtake;
                        }
                    }
                    if !h2_feed {
                        return lowest(self.legal);
                    }
                }
                3 if self.out_trumps <= 6 => {
                    return best_feed(self.legal, false).or_else(|| lowest(self.legal));
                }
                _ => {}
            }
            return None;
        }

        let (beating, losing) = cards(self.legal).fold((0, 0), |(beating, losing), card| {
            if self.beats_winner(card) {
                (beating | bit(card), losing)
            } else {
                (beating, losing | bit(card))
            }
        });
        let cheapest_winner = lowest(beating)?;
        let lowest_loser = lowest(losing)?;
        if points(cheapest_winner) >= 10
            && self.game.trick_points == 0
            && self.later_opponent_void_in_led()
        {
            Some(lowest_loser)
        } else {
            Some(cheapest_winner)
        }
    }
}

#[derive(Clone, Copy)]
struct SurgicalConfig {
    singleton_void: bool,
    anti_naked_seven: bool,
    trump_4_plus: bool,
    smart_feed_3rd: bool,
    h4_follow: bool,
}

impl SurgicalConfig {
    fn choose(self, game: &SuecaSimulatorGame, played_mask: u64) -> u8 {
        let turn = Turn::new(game, played_mask);
        if turn.legal.is_power_of_two() {
            return turn.legal.trailing_zeros() as u8;
        }
        let own_trumps = turn.trumps.count_ones();
        let is_naked_seven = |card: u8| {
            suit(card) != game.state.trump
                && rank(card) == SEVEN_RANK
                && !is_boss_in_suit(card, turn.unseen)
                && turn.hand & bit(10 * suit(card) + ACE_RANK) == 0
        };
        let base = select_card_with_policy(game, turn.seat, RolloutPolicy::FeedAndLead);
        if game.current_trick_len == 0 {
            if self.trump_4_plus && own_trumps >= 4 && turn.out_trumps >= 1 {
                let trump_ace = game.state.trump * 10 + ACE_RANK;
                if turn.legal & bit(trump_ace) != 0 {
                    return trump_ace;
                }
                if let Some(low_trump) = lowest(turn.trumps) {
                    return low_trump;
                }
            }
            if self.singleton_void
                && own_trumps >= 1
                && game.state.trick_number <= 4
                && suit(base) != game.state.trump
                && points(base) == 0
            {
                let singletons = cards(turn.non_trumps).filter(|&card| {
                    points(card) == 0
                        && (turn.hand & suit_mask(suit(card))).count_ones() == 1
                        && turn.opponent_void_count(suit(card)) == 0
                });
                if let Some(card) = singletons.min_by_key(|&card| (rank(card), card)) {
                    return card;
                }
            }
            if self.anti_naked_seven && is_naked_seven(base) {
                let safe_non_trumps = cards(turn.non_trumps)
                    .filter(|&card| !is_naked_seven(card))
                    .fold(0u64, |m, c| m | bit(c));
                if let Some(card) =
                    cards(safe_non_trumps).min_by_key(|&card| (points(card), rank(card), card))
                {
                    return card;
                }
            }
            return base;
        }

        if self.h4_follow && turn.hand & suit_mask(game.state.led_suit) != 0 {
            if let Some(card) = turn.follow(false) {
                if turn.partner_winning() && game.current_trick_len == 2 {
                    if points(card) >= 10 && turn.beats_winner(card) {
                        return card;
                    }
                } else {
                    return card;
                }
            }
        }

        if self.smart_feed_3rd && game.current_trick_len == 2 && turn.partner_winning() {
            let allow_ace = turn.out_trumps >= 7 || turn.own_score >= 45;
            let unsafe_feed = suit(game.state.current_trick_best_card) == game.state.trump
                || turn.later_opponent_void_in_led();
            if unsafe_feed && suit(base) != game.state.trump && points(base) >= 2 {
                return lowest(turn.non_trumps).unwrap_or_else(|| lowest(turn.legal).unwrap());
            }
            if !allow_ace && suit(base) != game.state.trump && rank(base) == ACE_RANK {
                return best_feed(turn.non_trumps, false)
                    .or_else(|| lowest(turn.non_trumps))
                    .unwrap_or_else(|| lowest(turn.legal).unwrap());
            }
        }

        base
    }
}

#[derive(Clone, Copy)]
enum Player<'a> {
    Rollout(RolloutPolicy),
    Handbook(HandbookConfig),
    Surgical(SurgicalConfig),
    Neural(&'a NeuralNet),
    CorrectedPimc,
}

impl Player<'_> {
    fn choose(
        self,
        game: &SuecaSimulatorGame,
        history: &PlayHistory,
        played_mask: u64,
        hand_seed: u64,
    ) -> u8 {
        let state = &game.state;
        let legal = state.legal_moves();
        if legal.is_power_of_two() {
            return legal.trailing_zeros() as u8;
        }
        match self {
            Self::Rollout(policy) => select_card_with_policy(game, state.current_player, policy),
            Self::Handbook(config) => config.choose(game, played_mask),
            Self::Surgical(config) => config.choose(game, played_mask),
            Self::Neural(net) => net.select_card_neural(game, history, NeuralSelectMode::QHybrid),
            Self::CorrectedPimc => {
                let seed = derive_seed(
                    hand_seed,
                    [
                        state.trick_number,
                        state.cards_played_in_trick,
                        state.current_player,
                    ]
                    .map(u64::from),
                );
                let stats = solve_pimc_rollout_stats_serial_with_policy(
                    game,
                    PIMC_WORLDS,
                    seed,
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
struct Arm {
    label: &'static str,
    player: Player<'static>,
}

const H0: Arm = Arm {
    label: "H0",
    player: Player::Rollout(RolloutPolicy::HeuristicCurrent),
};
const FEED_AND_LEAD: Arm = Arm {
    label: "FeedAndLead",
    player: Player::Rollout(RolloutPolicy::FeedAndLead),
};
const H1: HandbookConfig = HandbookConfig {
    h1_trump: true,
    h2_feed: false,
    h3_lead: false,
    h4_follow: false,
};
const H12: HandbookConfig = HandbookConfig {
    h2_feed: true,
    ..H1
};
const H123: HandbookConfig = HandbookConfig {
    h3_lead: true,
    ..H12
};
const H_ALL: HandbookConfig = HandbookConfig {
    h4_follow: true,
    ..H123
};
const HB_1: Arm = Arm {
    label: "HB_1",
    player: Player::Handbook(H1),
};
const HB_12: Arm = Arm {
    label: "HB_12",
    player: Player::Handbook(H12),
};
const HB_123: Arm = Arm {
    label: "HB_123",
    player: Player::Handbook(H123),
};
const HB_ALL: Arm = Arm {
    label: "HB_All",
    player: Player::Handbook(H_ALL),
};

const S_NONE: SurgicalConfig = SurgicalConfig {
    singleton_void: false,
    anti_naked_seven: false,
    trump_4_plus: false,
    smart_feed_3rd: false,
    h4_follow: false,
};
const F_SINGLETON: Arm = Arm {
    label: "F+SingletonVoid",
    player: Player::Surgical(SurgicalConfig {
        singleton_void: true,
        ..S_NONE
    }),
};
const F_ANTI_SEVEN: Arm = Arm {
    label: "F+AntiNakedSeven",
    player: Player::Surgical(SurgicalConfig {
        anti_naked_seven: true,
        ..S_NONE
    }),
};
const F_TRUMP4: Arm = Arm {
    label: "F+Trump4Plus",
    player: Player::Surgical(SurgicalConfig {
        trump_4_plus: true,
        ..S_NONE
    }),
};
const F_SMART_FEED: Arm = Arm {
    label: "F+SmartFeed3rd",
    player: Player::Surgical(SurgicalConfig {
        smart_feed_3rd: true,
        ..S_NONE
    }),
};
const F_H4: Arm = Arm {
    label: "F+H4Follow",
    player: Player::Surgical(SurgicalConfig {
        h4_follow: true,
        ..S_NONE
    }),
};
const F_PLUS4: Arm = Arm {
    label: "F+Best4",
    player: Player::Surgical(SurgicalConfig {
        singleton_void: true,
        anti_naked_seven: true,
        trump_4_plus: false,
        smart_feed_3rd: true,
        h4_follow: true,
    }),
};
const F_ALL5: Arm = Arm {
    label: "F+All5",
    player: Player::Surgical(SurgicalConfig {
        singleton_void: true,
        anti_naked_seven: true,
        trump_4_plus: true,
        smart_feed_3rd: true,
        h4_follow: true,
    }),
};
const SURGICAL_LADDER: &[Arm] = &[
    FEED_AND_LEAD,
    F_SINGLETON,
    F_ANTI_SEVEN,
    F_TRUMP4,
    F_SMART_FEED,
    F_H4,
    F_PLUS4,
    F_ALL5,
];
const SURGICAL_CONTRASTS: &[(usize, usize)] =
    &[(1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0)];

const LADDER: &[Arm] = &[H0, FEED_AND_LEAD, HB_1, HB_12, HB_123, HB_ALL];
const SHORT_LADDER: &[Arm] = &[H0, FEED_AND_LEAD, HB_ALL];
const LADDER_CONTRASTS: &[(usize, usize)] = &[(2, 0), (3, 2), (4, 3), (5, 4), (5, 1)];
const SHORT_CONTRASTS: &[(usize, usize)] = &[(2, 0), (2, 1)];

#[derive(Clone, Copy)]
enum Adoption {
    TwoSeat,
    OneSeat,
}

impl Adoption {
    fn focal_seats(self) -> std::ops::Range<u8> {
        match self {
            Self::TwoSeat => 0..2,
            Self::OneSeat => 0..4,
        }
    }

    fn adopts(self, seat: u8, focal: u8) -> bool {
        match self {
            Self::TwoSeat => seat % 2 == focal,
            Self::OneSeat => seat == focal,
        }
    }
}

fn derive_seed(seed: u64, fields: impl IntoIterator<Item = u64>) -> u64 {
    fields.into_iter().fold(seed, |seed, field| {
        let x = (seed ^ field).wrapping_add(0x9e37_79b9_7f4a_7c15);
        let x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    })
}

fn play_hand(
    mut game: SuecaSimulatorGame,
    arm: Arm,
    reference: Player<'_>,
    adoption: Adoption,
    focal: u8,
    seed: u64,
) -> u8 {
    let mut history = PlayHistory::new();
    let mut played_mask = 0;
    while !game.state.is_terminal() {
        let seat = game.state.current_player;
        let player = if adoption.adopts(seat, focal) {
            arm.player
        } else {
            reference
        };
        let card = player.choose(&game, &history, played_mask, seed);
        play_legal(&mut game, card);
        history.push(card, seat);
        played_mask |= bit(card);
    }
    team_points(&game.state, focal)
}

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

struct Benchmark<'a> {
    label: &'static str,
    reference: Player<'a>,
    adoption: Adoption,
    arms: &'static [Arm],
    contrasts: &'static [(usize, usize)],
}

fn print_row(label: &str, rows: &[Vec<Metrics>], arm: usize, control: Option<usize>) {
    let mut effects: [PairedDifferences; METRICS.len()] = Default::default();
    for row in rows {
        for (index, effect) in effects.iter_mut().enumerate() {
            let baseline = control.map_or(0.0, |control| row[control][index]);
            effect.add(row[arm][index] - baseline);
        }
    }
    print!("| {label} |");
    for ((_, scale), effect) in METRICS.into_iter().zip(effects) {
        print!(" {} |", effect.summary(rows.len(), scale));
    }
    println!();
}

impl Benchmark<'_> {
    fn run(&self, index: usize, num_deals: usize, base_seed: u64) {
        let start = Instant::now();
        let seed = derive_seed(base_seed, [index as u64]);
        let mut rng = StdRng::seed_from_u64(seed);
        let deals: Vec<_> = (0..num_deals).map(|_| random_deal(&mut rng)).collect();
        let hands_per_deal = self.adoption.focal_seats().len();
        let rows: Vec<Vec<Metrics>> = deals
            .par_iter()
            .enumerate()
            .map(|(deal_idx, &game)| {
                self.arms
                    .iter()
                    .map(|&arm| {
                        let mut totals = [0.0; METRICS.len()];
                        for focal in self.adoption.focal_seats() {
                            let hand_seed = derive_seed(seed, [deal_idx as u64, u64::from(focal)]);
                            let points = play_hand(
                                game,
                                arm,
                                self.reference,
                                self.adoption,
                                focal,
                                hand_seed,
                            );
                            for (total, metric) in totals.iter_mut().zip(hand_metrics(points)) {
                                *total += metric;
                            }
                        }
                        totals.map(|metric| metric / hands_per_deal as f64)
                    })
                    .collect()
            })
            .collect();

        println!(
            "\n{index}. {} | {num_deals} paired deals | {hands_per_deal} hands per deal per arm",
            self.label
        );
        print!("\n| Arm or paired contrast |");
        for (name, _) in METRICS {
            print!(" {name} |");
        }
        println!("\n| --- | ---: | ---: | ---: | ---: |");
        for (index, arm) in self.arms.iter().enumerate() {
            print_row(arm.label, &rows, index, None);
        }
        for &(arm, control) in self.contrasts {
            let label = format!(
                "{} minus {}",
                self.arms[arm].label, self.arms[control].label
            );
            print_row(&label, &rows, arm, Some(control));
        }
        eprintln!(
            "Benchmark {index} | wall clock {:.3}s",
            start.elapsed().as_secs_f64()
        );
    }
}

fn main() -> io::Result<()> {
    const USAGE: &str = "usage: handbook_validate <v3_weights> [deals=3000] [seed=20261601]";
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
    let seed = parse(DEFAULT_SEED);
    assert!(args.next().is_none() && deals > 0, "{USAGE}");

    let net = NeuralNet::load(weights)?;
    let neural = Player::Neural(&net);

    println!("Sueca Handbook validation | seed={seed}");
    println!(
        "H0 is Heuristic(current). Direct uses QHybrid. Intervals are deal-clustered normal 95% CIs."
    );
    for (index, benchmark) in [
        Benchmark {
            label: "Head-to-head vs Heuristic(current)",
            reference: H0.player,
            adoption: Adoption::TwoSeat,
            arms: LADDER,
            contrasts: LADDER_CONTRASTS,
        },
        Benchmark {
            label: "Direct head-to-head vs FeedAndLead",
            reference: FEED_AND_LEAD.player,
            adoption: Adoption::TwoSeat,
            arms: &[HB_ALL, HB_123],
            contrasts: &[],
        },
        Benchmark {
            label: "Head-to-head vs v3_s2 Direct",
            reference: neural,
            adoption: Adoption::TwoSeat,
            arms: LADDER,
            contrasts: LADDER_CONTRASTS,
        },
        Benchmark {
            label: "Single-seat adoption with v3_s2 Direct partner and opponents",
            reference: neural,
            adoption: Adoption::OneSeat,
            arms: SHORT_LADDER,
            contrasts: SHORT_CONTRASTS,
        },
        Benchmark {
            label: "Head-to-head vs Corrected PIMC(32, FeedAndLead)",
            reference: Player::CorrectedPimc,
            adoption: Adoption::TwoSeat,
            arms: SHORT_LADDER,
            contrasts: SHORT_CONTRASTS,
        },
        Benchmark {
            label: "Surgical upgrades on top of FeedAndLead vs FeedAndLead",
            reference: FEED_AND_LEAD.player,
            adoption: Adoption::TwoSeat,
            arms: SURGICAL_LADDER,
            contrasts: SURGICAL_CONTRASTS,
        },
        Benchmark {
            label: "Surgical upgrades on top of FeedAndLead vs v3_s2 Direct",
            reference: neural,
            adoption: Adoption::TwoSeat,
            arms: SURGICAL_LADDER,
            contrasts: SURGICAL_CONTRASTS,
        },
        Benchmark {
            label: "Surgical upgrades single-seat with v3_s2 Direct partner and opponents",
            reference: neural,
            adoption: Adoption::OneSeat,
            arms: &[FEED_AND_LEAD, F_PLUS4, F_ALL5],
            contrasts: &[(1, 0), (2, 0)],
        },
        Benchmark {
            label: "Surgical upgrades vs Corrected PIMC(32, FeedAndLead)",
            reference: Player::CorrectedPimc,
            adoption: Adoption::TwoSeat,
            arms: &[FEED_AND_LEAD, F_PLUS4, F_ALL5],
            contrasts: &[(1, 0), (2, 0)],
        },
    ]
    .into_iter()
    .enumerate()
    {
        benchmark.run(index + 1, deals, seed);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::seq::SliceRandom;

    #[test]
    fn handbook_always_returns_legal_moves_and_is_hidden_hand_invariant() {
        let mut rng = StdRng::seed_from_u64(DEFAULT_SEED);
        let mut shuffle_rng = StdRng::seed_from_u64(DEFAULT_SEED + 1);
        let mut changed_allocations = 0;
        for deal_idx in 0..30 {
            let mut game = random_deal(&mut rng);
            let mut played_mask = 0;
            while !game.state.is_terminal() {
                let state = &game.state;
                let seat = state.current_player;
                let card = H_ALL.choose(&game, played_mask);
                let mut permuted = game;
                let hidden_seats = [
                    next_player_after(seat),
                    seat ^ 2,
                    next_player_after(seat ^ 2),
                ];
                let mut hidden: Vec<_> = hidden_seats
                    .into_iter()
                    .flat_map(|owner| {
                        cards(state.hands[usize::from(owner)]).map(move |card| (owner, card))
                    })
                    .collect();
                hidden.shuffle(&mut shuffle_rng);

                // Swap hidden cards wherever both assignments agree with the public voids.
                let turn = Turn::new(&game, played_mask);
                for pair in hidden.chunks_exact(2) {
                    let [(a, first), (b, second)] = [pair[0], pair[1]];
                    if a != b
                        && !turn.known_void(a, suit(second))
                        && !turn.known_void(b, suit(first))
                    {
                        let swap = bit(first) | bit(second);
                        permuted.state.hands[usize::from(a)] ^= swap;
                        permuted.state.hands[usize::from(b)] ^= swap;
                    }
                }
                changed_allocations += usize::from(permuted.state.hands != state.hands);
                let mut rehashed = GameState::new(permuted.state.hands, state.trump, seat);
                rehashed.set_led_suit(state.led_suit);
                permuted.state.hash = rehashed.hash;
                assert_eq!(
                    card,
                    H_ALL.choose(&permuted, played_mask),
                    "hidden allocation changed the choice in deal {deal_idx}, seat {seat}"
                );
                play_legal(&mut game, card);
                played_mask |= bit(card);
            }
            assert_eq!(played_mask, DECK);
            team_points(&game.state, 0);
        }
        assert!(changed_allocations >= 30);
    }

    fn situation(hands: [[u8; 4]; 4], leader: u8, prefix: &[u8]) -> (SuecaSimulatorGame, u64) {
        let hands = hands.map(|hand| hand.into_iter().fold(0, |mask, card| mask | bit(card)));
        let mut played = DECK & !hands.into_iter().fold(0, |mask, hand| mask | hand);
        let mut game = SuecaSimulatorGame::new(hands, 3, leader);
        game.state.trick_number = 6;
        for &card in prefix {
            play_legal(&mut game, card);
            played |= bit(card);
        }
        (game, played)
    }

    #[test]
    fn h1_h2_h3_h4_fire_on_expected_canonical_situations() {
        let (game, played) = situation(
            [
                [0, 3, 10, 12],
                [4, 5, 13, 14],
                [6, 7, 15, 21],
                [11, 20, 30, 31],
            ],
            0,
            &[0],
        );
        assert_eq!(H0.player.choose(&game, &PlayHistory::new(), played, 0), 30);
        assert_eq!(
            H1.choose(&game, played),
            20,
            "H1 preserves trump on a zero-point trick"
        );

        let (mut game, played) = situation(
            [
                [9, 20, 30, 31],
                [2, 10, 34, 35],
                [16, 19, 32, 33],
                [1, 21, 22, 23],
            ],
            0,
            &[9, 1],
        );
        assert_eq!(
            H12.choose(&game, played),
            16,
            "H2 feeds the Jack and holds the Ace"
        );
        game.state.team_02_score = 45;
        assert_eq!(
            H12.choose(&game, played),
            19,
            "H2 feeds the Ace at the score threshold"
        );

        let (mut game, played) = situation(
            [
                [1, 10, 11, 30],
                [2, 12, 21, 31],
                [3, 13, 22, 32],
                [4, 14, 23, 33],
            ],
            0,
            &[],
        );
        game.state.trick_number = 4;
        assert_eq!(H12.choose(&game, played), 10);
        assert_eq!(H123.choose(&game, played), 1, "H3 leads the low singleton");

        let (game, played) = situation(
            [
                [0, 8, 9, 20],
                [2, 12, 21, 31],
                [7, 13, 22, 32],
                [5, 14, 23, 33],
            ],
            3,
            &[5, 7, 2],
        );
        assert_eq!(H123.choose(&game, played), 9);
        assert_eq!(
            H_ALL.choose(&game, played),
            8,
            "H4 feeds the Seven and saves the Ace"
        );
    }
}
