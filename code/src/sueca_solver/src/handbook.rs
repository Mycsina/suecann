//! Public-information Sueca handbook policies and turn analysis.

use std::cmp::Reverse;

use crate::engine::{CARD_POINTS, CARD_RANK, CARD_SUIT, GameState, next_player_after};
use crate::heuristic::{RolloutPolicy, select_card_with_policy};
use crate::simulator::SuecaSimulatorGame;

const DECK: u64 = (1 << 40) - 1;
const TRICKS_PER_HAND: u8 = 10;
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
pub struct HandbookConfig {
    pub h1_trump: bool,
    pub h2_feed: bool,
    pub h3_lead: bool,
    pub h4_follow: bool,
}

impl HandbookConfig {
    pub fn choose(&self, game: &SuecaSimulatorGame, played_mask: u64) -> u8 {
        let turn = Turn::new(game, played_mask);
        if turn.legal.is_power_of_two() {
            return turn.legal.trailing_zeros() as u8;
        }

        let card = if game.current_trick_len == 0 {
            self.h3_lead.then(|| turn.lead())
        } else if turn.can_follow() {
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
        self.game.current_trick_len != 0 && self.game.state.current_trick_winner == self.seat ^ 2
    }

    fn can_follow(&self) -> bool {
        self.game.current_trick_len != 0 && self.hand & suit_mask(self.game.state.led_suit) != 0
    }

    fn singleton_void_lead(&self) -> Option<u8> {
        if self.trumps == 0 || self.game.state.trick_number > 4 {
            return None;
        }
        cards(self.non_trumps)
            .filter(|&card| {
                points(card) == 0
                    && (self.hand & suit_mask(suit(card))).is_power_of_two()
                    && self.opponent_void_count(suit(card)) == 0
            })
            .min_by_key(|&card| (rank(card), card))
    }

    fn is_naked_seven(&self, card: u8) -> bool {
        suit(card) != self.game.state.trump
            && rank(card) == SEVEN_RANK
            && !is_boss_in_suit(card, self.unseen)
            && self.hand & bit(10 * suit(card) + ACE_RANK) == 0
    }

    fn is_sole_seven_guard(&self, card: u8) -> bool {
        let s = suit(card);
        if s == self.game.state.trump || rank(card) == SEVEN_RANK {
            return false;
        }
        let seven = 10 * s + SEVEN_RANK;
        let ace = 10 * s + ACE_RANK;
        self.hand & bit(seven) != 0
            && !is_boss_in_suit(seven, self.unseen)
            && self.hand & bit(ace) == 0
            && (self.hand & suit_mask(s)).count_ones() == 2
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

    fn later_opponents(&self) -> impl Iterator<Item = u8> + '_ {
        std::iter::successors(Some(next_player_after(self.seat)), |&seat| {
            Some(next_player_after(seat))
        })
        .take(3 - self.game.current_trick_len)
        .filter(|&seat| (seat ^ self.seat) & 1 != 0)
    }

    fn later_opponent_void_in_led(&self) -> bool {
        self.later_opponents()
            .any(|seat| self.known_void(seat, self.game.state.led_suit))
    }

    fn partner_secure(&self) -> bool {
        self.partner_winning()
            && !self.later_opponents().any(|opponent| {
                cards(self.unseen)
                    .any(|card| !self.known_void(opponent, suit(card)) && self.beats_winner(card))
            })
    }

    fn secure_against_later_seats(&self, winner: u8) -> bool {
        let state = &self.game.state;
        let mut seat = state.current_player;
        for _ in self.game.current_trick_len + 1..4 {
            seat = next_player_after(seat);
            if cards(self.unseen).any(|card| {
                !self.known_void(seat, suit(card))
                    && GameState::beats_card(card, winner, state.trump, state.led_suit)
            }) {
                return false;
            }
        }
        true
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
pub struct SurgicalConfig {
    pub singleton_void: bool,
    pub anti_naked_seven: bool,
    pub trump_4_plus: bool,
    pub smart_feed_3rd: bool,
    pub h4_follow: bool,
    pub safe_3rd_follow_feed: bool,
    pub smart_discard: bool,
    pub pull_last_trumps_with_masters: bool,
    pub ruff_high_when_clinches_61: bool,
}

/// A surgical rule that changed the card selected by FeedAndLead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurgicalRule {
    Trump4Plus,
    SingletonVoid,
    AntiNakedSeven,
    H4Follow,
    SmartFeed3rd,
    Safe3rdFollowFeed,
    SmartDiscard,
    PullLastTrumps,
    Clinch61Ruff,
}

impl SurgicalRule {
    fn id(self) -> &'static str {
        match self {
            Self::Trump4Plus => "trump_4_plus",
            Self::SingletonVoid => "singleton_void",
            Self::AntiNakedSeven => "anti_naked_seven",
            Self::H4Follow => "h4_follow",
            Self::SmartFeed3rd => "smart_feed_3rd",
            Self::Safe3rdFollowFeed => "safe_3rd_follow_feed",
            Self::SmartDiscard => "smart_discard",
            Self::PullLastTrumps => "pull_last_trumps",
            Self::Clinch61Ruff => "clinch_61_ruff",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurgicalDecision {
    pub card: u8,
    pub base_card: u8,
    pub override_rule: Option<SurgicalRule>,
}

impl SurgicalConfig {
    pub const NONE: Self = Self {
        singleton_void: false,
        anti_naked_seven: false,
        trump_4_plus: false,
        smart_feed_3rd: false,
        h4_follow: false,
        safe_3rd_follow_feed: false,
        smart_discard: false,
        pull_last_trumps_with_masters: false,
        ruff_high_when_clinches_61: false,
    };

    pub const CLEAN2: Self = Self {
        singleton_void: true,
        trump_4_plus: true,
        ..Self::NONE
    };

    pub const CLEAN3: Self = Self {
        anti_naked_seven: true,
        ..Self::CLEAN2
    };

    pub const ALL5: Self = Self {
        smart_feed_3rd: true,
        h4_follow: true,
        ..Self::CLEAN3
    };

    /// Confirmed live playbook bundle: CLEAN2 + safe 3rd-seat follow + smart discard
    /// + pull last 1-2 trumps with masters + boss trump ruff to clinch 61.
    pub const HANDBOOK_PLAY: Self = Self {
        safe_3rd_follow_feed: true,
        smart_discard: true,
        pull_last_trumps_with_masters: true,
        ruff_high_when_clinches_61: true,
        ..Self::CLEAN2
    };

    pub fn choose(&self, game: &SuecaSimulatorGame, played_mask: u64) -> u8 {
        self.choose_with_trace(game, played_mask).card
    }

    /// Choose for the active seat of a non-terminal game. The mask includes cards
    /// already played in the current trick.
    pub fn choose_with_trace(
        &self,
        game: &SuecaSimulatorGame,
        played_mask: u64,
    ) -> SurgicalDecision {
        self.decide(&Turn::new(game, played_mask))
    }

    fn decide(&self, turn: &Turn<'_>) -> SurgicalDecision {
        let base_card = if turn.legal.is_power_of_two() {
            turn.legal.trailing_zeros() as u8
        } else {
            // FeedAndLead uses the active hand and hand union (the deck minus public plays).
            select_card_with_policy(turn.game, turn.seat, RolloutPolicy::FeedAndLead)
        };
        let mut decision = SurgicalDecision {
            card: base_card,
            base_card,
            override_rule: None,
        };
        if !turn.legal.is_power_of_two() {
            if let Some((card, rule)) = self.override_card(turn, base_card) {
                decision.card = card;
                decision.override_rule = (card != base_card).then_some(rule);
            }
        }
        decision
    }

    fn override_card(&self, turn: &Turn<'_>, base: u8) -> Option<(u8, SurgicalRule)> {
        let game = turn.game;
        let trump = game.state.trump;
        if game.current_trick_len == 0 {
            if self.trump_4_plus && turn.trumps.count_ones() >= 4 && turn.out_trumps >= 1 {
                let trump_ace = trump * 10 + ACE_RANK;
                let card = if turn.trumps & bit(trump_ace) != 0 {
                    trump_ace
                } else {
                    lowest(turn.trumps).expect("four-trump lead requires a trump")
                };
                return Some((card, SurgicalRule::Trump4Plus));
            }
            if self.pull_last_trumps_with_masters
                && (1..=2).contains(&turn.out_trumps)
                && cards(turn.non_trumps)
                    .any(|card| rank(card) >= SEVEN_RANK && is_boss_in_suit(card, turn.unseen))
            {
                if let Some(boss_trump) = cards(turn.trumps)
                    .max()
                    .filter(|&card| is_boss_in_suit(card, turn.unseen))
                {
                    return Some((boss_trump, SurgicalRule::PullLastTrumps));
                }
            }
            if self.singleton_void && suit(base) != trump && points(base) == 0 {
                if let Some(card) = turn.singleton_void_lead() {
                    return Some((card, SurgicalRule::SingletonVoid));
                }
            }
            if self.anti_naked_seven && turn.is_naked_seven(base) {
                if let Some(card) = cards(turn.non_trumps)
                    .filter(|&card| !turn.is_naked_seven(card))
                    .min_by_key(|&card| (points(card), rank(card), card))
                {
                    return Some((card, SurgicalRule::AntiNakedSeven));
                }
            }
            return None;
        }

        if self.safe_3rd_follow_feed
            && turn.can_follow()
            && game.current_trick_len == 2
            && turn.partner_winning()
            && points(base) >= 2
        {
            let fourth = next_player_after(turn.seat);
            let winner_card = game.state.current_trick_best_card;
            let fourth_can_cut = turn.out_trumps > 0
                && turn.known_void(fourth, game.state.led_suit)
                && !turn.known_void(fourth, trump);
            let fourth_can_overtake =
                !turn.winner_is_boss() && !turn.known_void(fourth, game.state.led_suit);
            if fourth_can_cut || fourth_can_overtake {
                if !fourth_can_cut {
                    if let Some(boss_overtake) = cards(turn.legal)
                        .filter(|&card| {
                            GameState::beats_card(card, winner_card, trump, game.state.led_suit)
                                && is_boss_in_suit(card, turn.unseen)
                        })
                        .max_by_key(|&card| (points(card), rank(card)))
                    {
                        return Some((boss_overtake, SurgicalRule::Safe3rdFollowFeed));
                    }
                }
                if let Some(low) = lowest(turn.legal) {
                    return Some((low, SurgicalRule::Safe3rdFollowFeed));
                }
            }
        }

        if self.h4_follow && turn.can_follow() {
            if let Some(card) = turn.follow(false) {
                let overtake = turn.partner_winning() && game.current_trick_len == 2;
                if !overtake || (points(card) >= 10 && turn.beats_winner(card)) {
                    return Some((card, SurgicalRule::H4Follow));
                }
            }
        }

        if self.smart_feed_3rd
            && game.current_trick_len == 2
            && turn.partner_winning()
            && suit(base) != trump
        {
            let allow_ace = turn.out_trumps >= 7 || turn.own_score >= 45;
            let unsafe_feed = suit(game.state.current_trick_best_card) == trump
                || turn.later_opponent_void_in_led();
            if unsafe_feed && points(base) >= 2 {
                return lowest(turn.non_trumps).map(|card| (card, SurgicalRule::SmartFeed3rd));
            }
            if !allow_ace && rank(base) == ACE_RANK {
                return best_feed(turn.non_trumps, false)
                    .or_else(|| lowest(turn.non_trumps))
                    .map(|card| (card, SurgicalRule::SmartFeed3rd));
            }
        }

        if self.ruff_high_when_clinches_61
            && !turn.can_follow()
            && !turn.partner_winning()
            && suit(base) == trump
            && turn.beats_winner(base)
            && turn.own_score <= 60
        {
            if let Some(high) = cards(turn.trumps)
                .max_by_key(|&card| (points(card), rank(card), Reverse(card)))
            {
                if rank(high) > rank(base)
                    && turn.own_score + game.trick_points + points(high) > 60
                    && turn.secure_against_later_seats(high)
                {
                    return Some((high, SurgicalRule::Clinch61Ruff));
                }
            }
        }

        if self.smart_discard
            && !turn.can_follow()
            && suit(base) != trump
            && points(base) == 0
            && turn.non_trumps.count_ones() > 1
        {
            let own_trumps = (turn.hand & suit_mask(trump)).count_ones();
            if let Some(better_disc) = cards(turn.non_trumps)
                .filter(|&card| points(card) == 0)
                .min_by_key(|&card| {
                    (
                        turn.is_sole_seven_guard(card),
                        !(own_trumps >= 1 && (turn.hand & suit_mask(suit(card))).count_ones() == 1),
                        rank(card),
                        card,
                    )
                })
            {
                return Some((better_disc, SurgicalRule::SmartDiscard));
            }
        }

        None
    }
}

/// Return the cheapest winning trump and cheapest discard when both are legal options.
pub fn eligible_moves_any_trick(state: &GameState) -> Option<(u8, u8)> {
    if state.trick_number >= TRICKS_PER_HAND
        || state.cards_played_in_trick == 0
        || state.led_suit == state.trump
        || state.current_trick_winner % 2 == state.current_player % 2
    {
        return None;
    }

    let legal = state.legal_moves();
    if legal & (0x3ff << (10 * state.led_suit)) != 0 {
        return None;
    }

    let trump = cards(legal & suit_mask(state.trump))
        .filter(|&card| {
            GameState::beats_card(
                card,
                state.current_trick_best_card,
                state.trump,
                state.led_suit,
            )
        })
        .min_by_key(|&card| (rank(card), card))?;
    let discard = lowest(legal & !suit_mask(state.trump))?;
    Some((trump, discard))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandbookAnalysis {
    pub forced: bool,
    pub phase: &'static str,
    pub seat_in_trick: u8,
    pub recommended_card: u8,
    pub base_card: u8,
    pub primary_rule: &'static str,
    pub dilemmas: Vec<&'static str>,
    pub own_trumps: u8,
    pub out_trumps: u8,
    pub trick_points: u8,
    pub partner_winning: bool,
    pub partner_secure: bool,
}

/// Analyze a non-terminal turn using the active hand and publicly known play.
/// Include every card already played in `played_mask`, including this trick.
pub fn analyze_turn(
    game: &SuecaSimulatorGame,
    played_mask: u64,
    config: SurgicalConfig,
) -> HandbookAnalysis {
    let turn = Turn::new(game, played_mask);
    let decision = config.decide(&turn);
    let forced = turn.legal.is_power_of_two();
    let partner_winning = turn.partner_winning();
    let phase = if game.current_trick_len == 0 {
        "lead"
    } else if turn.can_follow() {
        "follow"
    } else if partner_winning {
        "void_partner_winning"
    } else {
        "void_opponent_winning"
    };
    let own_trumps = (turn.hand & suit_mask(game.state.trump)).count_ones() as u8;

    HandbookAnalysis {
        forced,
        phase,
        seat_in_trick: game.current_trick_len as u8 + 1,
        recommended_card: decision.card,
        base_card: decision.base_card,
        primary_rule: if forced {
            "forced"
        } else if let Some(rule) = decision.override_rule {
            rule.id()
        } else {
            turn.baseline_rule(decision.base_card)
        },
        dilemmas: if forced { Vec::new() } else { turn.dilemmas() },
        own_trumps,
        out_trumps: turn.out_trumps as u8,
        trick_points: game.trick_points,
        partner_winning,
        partner_secure: turn.partner_secure(),
    }
}

impl Turn<'_> {
    fn honor_escape_available(&self) -> bool {
        if self.trumps == 0 || self.non_trumps == 0 {
            return false;
        }
        let highest_trump = cards(self.trumps).max_by_key(|&card| rank(card));
        let has_master_trump = highest_trump.is_some_and(|card| is_boss_in_suit(card, self.unseen));
        let has_nt_master = cards(self.non_trumps).any(|card| is_boss_in_suit(card, self.unseen));
        let all_nt_suits_expensive = (0..4)
            .filter(|&s| s != self.game.state.trump)
            .filter_map(|s| lowest(self.non_trumps & suit_mask(s)))
            .all(|card| points(card) > 2);
        has_master_trump && has_nt_master && all_nt_suits_expensive
    }

    fn baseline_rule(&self, card: u8) -> &'static str {
        let trump = self.game.state.trump;
        if self.game.current_trick_len == 0 && self.trumps != 0 && self.non_trumps != 0 {
            let draws_trump = suit(card) == trump;
            let four_trumps = self.trumps.count_ones() >= 4;
            if draws_trump && self.honor_escape_available() && is_boss_in_suit(card, self.unseen) {
                return "l2_escape";
            }
            if draws_trump && four_trumps {
                return "l1_trumps";
            }
        }
        if self.game.current_trick_len >= 2
            && self.partner_winning()
            && suit(card) != trump
            && cards(self.non_trumps).any(|other| points(other) != points(card))
        {
            return "feed_partner";
        }
        "baseline"
    }

    fn dilemmas(&self) -> Vec<&'static str> {
        let position = self.game.current_trick_len;
        if position == 0 {
            let naked_seven_choice = cards(self.non_trumps).any(|card| self.is_naked_seven(card))
                && cards(self.non_trumps).any(|card| !self.is_naked_seven(card));
            let ace_choice = cards(self.non_trumps).any(|card| rank(card) == ACE_RANK)
                && cards(self.legal).any(|card| rank(card) != ACE_RANK);
            return [
                (
                    self.trumps.count_ones() >= 4 && self.out_trumps > 0 && self.non_trumps != 0,
                    "lead_four_trumps",
                ),
                (self.singleton_void_lead().is_some(), "lead_singleton_void"),
                (naked_seven_choice, "lead_naked_seven"),
                (self.honor_escape_available(), "lead_honor_escape"),
                (ace_choice, "lead_ace_choice"),
            ]
            .into_iter()
            .filter_map(|(applies, id)| applies.then_some(id))
            .take(2)
            .collect();
        }

        let can_feed = best_feed(self.non_trumps, true)
            .is_some_and(|high| cards(self.non_trumps).any(|low| points(low) < points(high)));
        let partner_winning = self.partner_winning();
        let ruff_choice = eligible_moves_any_trick(&self.game.state).is_some();
        let follow_choice = self.can_follow()
            && cards(self.legal).any(|card| self.beats_winner(card))
            && cards(self.legal).any(|card| !self.beats_winner(card));
        [
            (
                partner_winning && can_feed && position == 3,
                "feed_partner_4th",
            ),
            (
                partner_winning && can_feed && position == 2,
                "feed_partner_3rd",
            ),
            (
                ruff_choice && self.game.trick_points == 0,
                "trump_vs_discard_zero",
            ),
            (
                ruff_choice && self.game.trick_points != 0,
                "trump_vs_discard_points",
            ),
            (
                partner_winning && follow_choice && position == 2,
                "overtake_partner_3rd",
            ),
            (
                !partner_winning && follow_choice && self.later_opponent_void_in_led(),
                "beat_opponent_void_risk",
            ),
        ]
        .into_iter()
        .filter_map(|(applies, id)| applies.then_some(id))
        .take(2)
        .collect()
    }
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};

    use super::*;
    use crate::engine::tests::random_deal;
    use crate::rng::LcgRng;

    fn permute_hidden(game: SuecaSimulatorGame, rng: &mut StdRng) -> SuecaSimulatorGame {
        let state = &game.state;
        let seat = state.current_player;
        let mut permuted = game;
        let mut hidden: Vec<_> = (0..4)
            .filter(|&owner| owner != seat)
            .flat_map(|owner| cards(state.hands[usize::from(owner)]).map(move |card| (owner, card)))
            .collect();
        hidden.shuffle(rng);
        for pair in hidden.chunks_exact(2) {
            let [(a, first), (b, second)] = [pair[0], pair[1]];
            if a != b
                && game.voids[usize::from(a)] & (1 << suit(second)) == 0
                && game.voids[usize::from(b)] & (1 << suit(first)) == 0
            {
                let swap = bit(first) | bit(second);
                permuted.state.hands[usize::from(a)] ^= swap;
                permuted.state.hands[usize::from(b)] ^= swap;
            }
        }
        let mut rehashed = GameState::new(permuted.state.hands, state.trump, seat);
        rehashed.set_led_suit(state.led_suit);
        permuted.state.hash = rehashed.hash;
        permuted
    }

    #[test]
    fn handbook_policies_and_analysis_are_hidden_hand_permutation_invariant() {
        let mut deals = LcgRng::new(20_261_701);
        let mut shuffles = StdRng::seed_from_u64(20_261_702);
        let configs = [
            SurgicalConfig::NONE,
            SurgicalConfig::CLEAN2,
            SurgicalConfig::CLEAN3,
            SurgicalConfig::ALL5,
            SurgicalConfig::HANDBOOK_PLAY,
        ];
        let handbook = HandbookConfig {
            h1_trump: true,
            h2_feed: true,
            h3_lead: true,
            h4_follow: true,
        };
        let mut changed_by_position = [0; 4];
        let mut changed_by_seat = [0; 4];
        let mut changed_by_phase = std::collections::BTreeSet::new();
        let mut saw_forced = false;
        let mut saw_override = false;

        for deal_index in 0..60 {
            let state = random_deal(&mut deals);
            let mut game = SuecaSimulatorGame::new(state.hands, state.trump, state.current_player);
            let mut played_mask = 0;
            while !game.state.is_terminal() {
                let position = game.current_trick_len;
                let seat = game.state.current_player;
                let legal = game.state.legal_moves();
                let analyses = configs.map(|config| analyze_turn(&game, played_mask, config));
                let decisions = configs.map(|config| config.choose_with_trace(&game, played_mask));
                let handbook_card = handbook.choose(&game, played_mask);
                assert_ne!(legal & bit(handbook_card), 0);
                assert_eq!(
                    decisions[0].card,
                    select_card_with_policy(&game, seat, RolloutPolicy::FeedAndLead)
                );

                for (index, config) in configs.iter().enumerate() {
                    let analysis = &analyses[index];
                    let decision = decisions[index];
                    assert_ne!(legal & bit(decision.card), 0);
                    assert_eq!(decision.card, config.choose(&game, played_mask));
                    assert_eq!(decision.card, analysis.recommended_card);
                    assert_eq!(decision.base_card, analysis.base_card);
                    assert_eq!(decision.base_card, decisions[0].card);
                    assert_eq!(
                        decision.override_rule.is_some(),
                        decision.card != decision.base_card
                    );
                    assert_eq!(analysis.seat_in_trick, position as u8 + 1);
                    assert_eq!(analysis.forced, legal.is_power_of_two());
                    assert!(analysis.dilemmas.len() <= 2);
                    assert_eq!(analysis.dilemmas, analyses[0].dilemmas);
                    saw_forced |= analysis.forced;
                    saw_override |= decision.override_rule.is_some();
                }

                for _ in 0..4 {
                    let permuted = permute_hidden(game, &mut shuffles);
                    if permuted.state.hands == game.state.hands {
                        continue;
                    }
                    changed_by_position[position] += 1;
                    changed_by_seat[usize::from(seat)] += 1;
                    changed_by_phase.insert(analyses[0].phase);
                    assert_eq!(handbook_card, handbook.choose(&permuted, played_mask));
                    for (index, config) in configs.iter().enumerate() {
                        assert_eq!(
                            decisions[index],
                            config.choose_with_trace(&permuted, played_mask)
                        );
                        assert_eq!(decisions[index].card, config.choose(&permuted, played_mask));
                        assert_eq!(
                            analyses[index],
                            analyze_turn(&permuted, played_mask, *config)
                        );
                    }
                }

                let card = decisions[deal_index % configs.len()].card;
                played_mask |= bit(card);
                game.play_card(card);
            }
            assert_eq!(played_mask, DECK);
        }

        assert!(changed_by_position.into_iter().all(|count| count >= 60));
        assert!(changed_by_seat.into_iter().all(|count| count >= 60));
        assert_eq!(changed_by_phase.len(), 4);
        assert!(saw_forced && saw_override);
    }

    #[test]
    fn lead_analysis_prioritizes_dilemmas_and_attributes_changed_cards() {
        let hand = [0, 11, 12, 13, 18, 29, 30, 31, 32, 39]
            .into_iter()
            .fold(0, |hand, card| hand | bit(card));
        let mut hands = [hand, 0, 0, 0];
        for (index, card) in cards(DECK & !hand).enumerate() {
            hands[1 + index / 10] |= bit(card);
        }
        let game = SuecaSimulatorGame::new(hands, 3, 0);
        let analysis = analyze_turn(&game, 0, SurgicalConfig::CLEAN2);
        assert_eq!(analysis.phase, "lead");
        assert_eq!(analysis.seat_in_trick, 1);
        assert_eq!(analysis.primary_rule, "trump_4_plus");
        assert_eq!(
            analysis.dilemmas,
            ["lead_four_trumps", "lead_singleton_void"]
        );
        assert_eq!(analysis.base_card, 29);
        assert_eq!(analysis.recommended_card, 39);
        assert_eq!((analysis.own_trumps, analysis.out_trumps), (4, 6));
        assert!(!analysis.partner_winning && !analysis.partner_secure);
    }
}
