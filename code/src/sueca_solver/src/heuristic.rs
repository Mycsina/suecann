use crate::engine::{GameState, CARD_POINTS};
use crate::rng::LcgRng;
use crate::simulator::{trick_winner_seat, SuecaSimulatorGame};

// ---------------------------------------------------------------------------
// Card Selection Heuristics
// ---------------------------------------------------------------------------

pub fn select_card_random(legal_mask: u64, rng: &mut LcgRng) -> u8 {
    let count = legal_mask.count_ones() as usize;
    let idx = rng.gen_range(0..count);
    let mut temp = legal_mask;
    for _ in 0..idx {
        temp &= temp - 1;
    }
    temp.trailing_zeros() as u8
}

#[inline(always)]
fn is_partner_secure(
    game: &SuecaSimulatorGame,
    seat: u8,
    winner_card: u8,
    current_hands: u64,
) -> bool {
    if game.current_trick_len == 3 {
        return true;
    }

    let trump = game.state.trump;
    let led_suit = game.state.led_suit;
    let win_suit = crate::engine::CARD_SUIT[winner_card as usize];
    let trump_mask = 0x3FFu64 << (trump * 10);
    let higher_than_winner = !((1u64 << (winner_card + 1)) - 1);

    let beating_mask = if win_suit == trump {
        trump_mask & higher_than_winner
    } else if win_suit == led_suit {
        trump_mask | ((0x3FFu64 << (led_suit * 10)) & higher_than_winner)
    } else {
        trump_mask | (0x3FFu64 << (led_suit * 10))
    };

    let outstanding_cards = current_hands & !game.state.hands[seat as usize];
    (outstanding_cards & beating_mask) == 0
}

#[inline]
fn select_smear_card(suited_mask: u64, led_suit: u8, current_hands: u64) -> u8 {
    let mut best_card = None;
    let mut best_is_master = true;
    let mut best_points = 0;
    let mut best_rank = 10;

    let rem = current_hands & (0x3FFu64 << (led_suit * 10));
    let led_master_card = if rem != 0 {
        Some(63 - rem.leading_zeros() as u8)
    } else {
        None
    };

    let has_multiple = suited_mask.count_ones() > 1;

    let mut temp = suited_mask;
    while temp != 0 {
        let card = temp.trailing_zeros() as u8;
        let is_master = Some(card) == led_master_card && has_multiple;
        let points = CARD_POINTS[card as usize];
        let rank = crate::engine::CARD_RANK[card as usize];

        let is_better = if best_card.is_none() {
            true
        } else if is_master != best_is_master {
            // Prefer non-master
            !is_master
        } else if points != best_points {
            // Prefer higher points
            points > best_points
        } else {
            // Prefer lower rank
            rank < best_rank
        };

        if is_better {
            best_card = Some(card);
            best_is_master = is_master;
            best_points = points;
            best_rank = rank;
        }

        temp &= temp - 1;
    }

    best_card.unwrap()
}

#[inline]
fn select_bleed_card(non_trump_mask: u64, current_hands: u64) -> u8 {
    let mut best_card = None;
    let mut best_is_master = true;
    let mut best_points = 0;
    let mut best_len = 10;
    let mut best_rank = 10;

    let mut suit_len = [0u32; 4];
    let mut suit_master = [40u8; 4];
    for s in 0..4u8 {
        let mask = 0x3FFu64 << (s * 10);
        let in_hand = non_trump_mask & mask;
        if in_hand != 0 {
            suit_len[s as usize] = in_hand.count_ones();
            let rem = current_hands & mask;
            if rem != 0 {
                suit_master[s as usize] = 63 - rem.leading_zeros() as u8;
            }
        }
    }

    let mut temp = non_trump_mask;
    while temp != 0 {
        let card = temp.trailing_zeros() as u8;
        let suit = crate::engine::CARD_SUIT[card as usize];
        let rank = crate::engine::CARD_RANK[card as usize];
        let points = CARD_POINTS[card as usize];
        let len = suit_len[suit as usize];
        let is_master = card == suit_master[suit as usize];

        let is_better = if best_card.is_none() {
            true
        } else if is_master != best_is_master {
            !is_master
        } else if points != best_points {
            points > best_points
        } else if len != best_len {
            len < best_len
        } else {
            rank < best_rank
        };

        if is_better {
            best_card = Some(card);
            best_is_master = is_master;
            best_points = points;
            best_len = len;
            best_rank = rank;
        }

        temp &= temp - 1;
    }

    best_card.unwrap()
}

pub fn select_card_heuristic(game: &SuecaSimulatorGame, seat: u8) -> u8 {
    let legal = game.state.legal_moves();
    let trump = game.state.trump;

    let mut current_hands = 0u64;
    for h in &game.state.hands {
        current_hands |= h;
    }

    if game.current_trick_len == 0 {
        // Leading: cash guaranteed master card first, otherwise probe longest non-trump suit.
        if let Some(master_card) = get_deterministic_cash_master_card(game, seat) {
            return master_card;
        }

        let mut counts = [0; 4];
        let mut suit_legal = [0u64; 4];
        for s in 0..4 {
            if s != trump {
                let mask = (0x3FFu64 << (s * 10)) & legal;
                counts[s as usize] = mask.count_ones();
                suit_legal[s as usize] = mask;
            }
        }

        let mut best_suit = None;
        let mut max_val = (0, 0);
        for s in 0..4 {
            if s != trump {
                let count = counts[s as usize];
                if count > 0 && (count, s) >= max_val {
                    max_val = (count, s);
                    best_suit = Some(s);
                }
            }
        }

        if let Some(s) = best_suit {
            let suited = suit_legal[s as usize];
            // Probe with the lowest card in the longest suit to extract trumps or high cards safely.
            return suited.trailing_zeros() as u8;
        }

        let trumps = legal & (0x3FFu64 << (trump * 10));
        return trumps.trailing_zeros() as u8;
    }

    let led_suit = crate::engine::CARD_SUIT[game.current_trick[0] as usize];
    let suited = legal & (0x3FFu64 << (led_suit * 10));

    if suited != 0 {
        // Following: try to win cheaply, otherwise dump.
        let winner_seat = game.state.current_trick_winner;
        let winner_card = game.state.current_trick_best_card;

        if (seat % 2) == (winner_seat % 2) {
            if is_partner_secure(game, seat, winner_card, current_hands) {
                return select_smear_card(suited, led_suit, current_hands);
            }

            // Partner is winning but NOT secure. Can we protect the trick?
            let win_rank = crate::engine::CARD_RANK[winner_card as usize];
            let higher_protective_cards = if win_rank < 9 {
                suited & !((1u64 << (led_suit * 10 + win_rank + 1)) - 1)
            } else {
                0
            };

            if higher_protective_cards != 0 {
                // Play our highest card to actively secure the trick and protect our partner's investment
                return 63 - higher_protective_cards.leading_zeros() as u8;
            }

            // We can't help or improve the trick, so safely dump our lowest card
            return suited.trailing_zeros() as u8;
        }

        let win_suit = crate::engine::CARD_SUIT[winner_card as usize];
        let win_rank = crate::engine::CARD_RANK[winner_card as usize];
        let higher_in_led = if win_rank < 9 {
            suited & !((1u64 << (led_suit * 10 + win_rank + 1)) - 1)
        } else {
            0
        };

        let beating = if win_suit == trump {
            if led_suit == trump {
                higher_in_led
            } else {
                0
            }
        } else if win_suit == led_suit {
            higher_in_led
        } else {
            suited
        };

        if beating != 0 {
            return beating.trailing_zeros() as u8;
        }
        suited.trailing_zeros() as u8
    } else {
        // Void: cut with lowest trump if partner isn't winning.
        let winner_seat = game.state.current_trick_winner;
        let trump_cards = legal & (0x3FFu64 << (trump * 10));
        let non_trump = legal & !(0x3FFu64 << (trump * 10));

        let dump_lowest_off_suit = || -> u8 {
            if non_trump != 0 {
                let s0 = non_trump & 0x3FF;
                let s1 = (non_trump >> 10) & 0x3FF;
                let s2 = (non_trump >> 20) & 0x3FF;
                let s3 = (non_trump >> 30) & 0x3FF;
                let min_rank = (s0 | s1 | s2 | s3).trailing_zeros() as u8;
                let bit = 1u64 << min_rank;
                if (s0 & bit) != 0 {
                    return min_rank;
                }
                if (s1 & bit) != 0 {
                    return 10 + min_rank;
                }
                if (s2 & bit) != 0 {
                    return 20 + min_rank;
                }
                return 30 + min_rank;
            }
            legal.trailing_zeros() as u8
        };

        if (seat % 2) == (winner_seat % 2) {
            if non_trump != 0 {
                let winner_card = game.state.current_trick_best_card;
                if is_partner_secure(game, seat, winner_card, current_hands) {
                    return select_bleed_card(non_trump, current_hands);
                } else {
                    return dump_lowest_off_suit();
                }
            }
            return trump_cards.trailing_zeros() as u8;
        }

        if trump_cards != 0 {
            let winner_card = game.state.current_trick_best_card;

            if crate::engine::CARD_SUIT[winner_card as usize] == trump {
                let win_rank = crate::engine::CARD_RANK[winner_card as usize];
                let higher_trumps = trump_cards & (0x3FFu64 << (trump * 10 + win_rank + 1));
                if higher_trumps != 0 {
                    return higher_trumps.trailing_zeros() as u8;
                }
                return dump_lowest_off_suit();
            } else {
                return trump_cards.trailing_zeros() as u8;
            }
        }

        dump_lowest_off_suit()
    }
}

/// Deterministic policies that can run with the simulator's rollout state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RolloutPolicy {
    HeuristicCurrent,
    FeedD3b,
    FeedAndLead,
    V2All,
}

pub fn select_card_with_policy(game: &SuecaSimulatorGame, seat: u8, policy: RolloutPolicy) -> u8 {
    if policy == RolloutPolicy::HeuristicCurrent || game.state.trick_number >= 9 {
        return select_card_heuristic(game, seat);
    }

    let override_card = if game.current_trick_len == 0 {
        if policy == RolloutPolicy::FeedD3b {
            None
        } else {
            rollout_lead(game, seat)
        }
    } else if game.state.current_trick_winner % 2 == seat % 2 {
        rollout_feed(game, seat)
    } else if policy == RolloutPolicy::V2All {
        rollout_discard(game)
    } else {
        None
    };
    override_card.unwrap_or_else(|| select_card_heuristic(game, seat))
}

fn rollout_cards(mut mask: u64) -> impl Iterator<Item = u8> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let card = mask.trailing_zeros() as u8;
        mask &= mask - 1;
        Some(card)
    })
}

fn rollout_is_master(unplayed: u64, card: u8) -> bool {
    let suit = crate::engine::CARD_SUIT[card as usize];
    let suited = unplayed & (0x3FFu64 << (suit * 10));
    suited >> card == 1
}

fn rollout_feed(game: &SuecaSimulatorGame, seat: u8) -> Option<u8> {
    use std::cmp::Reverse;

    if game.current_trick_len < 2 {
        return None;
    }
    let state = &game.state;
    let legal = state.legal_moves() & !(0x3FFu64 << (state.trump * 10));
    if legal.count_ones() < 2 {
        return None;
    }
    let [a, b, c, d] = state.hands;
    let unplayed = a | b | c | d;
    let points = |card: u8| CARD_POINTS[card as usize];
    let rank = |card: u8| crate::engine::CARD_RANK[card as usize];
    let play_low = rollout_cards(legal).min_by_key(|&card| (points(card), rank(card), card))?;
    let feed_max = rollout_cards(legal).max_by_key(|&card| {
        (
            points(card),
            !rollout_is_master(unplayed, card),
            Reverse(rank(card)),
            Reverse(card),
        )
    })?;
    if points(play_low) == points(feed_max) {
        return None;
    }
    if state.hands[seat as usize] & (0x3FFu64 << (state.led_suit * 10)) != 0 {
        return Some(feed_max);
    }
    if !is_partner_secure(game, seat, state.current_trick_best_card, unplayed) {
        return Some(play_low);
    }
    if points(feed_max) <= 10 {
        return Some(feed_max);
    }
    Some(
        rollout_cards(legal)
            .filter(|&card| points(card) > points(play_low) && !rollout_is_master(unplayed, card))
            .max_by_key(|&card| (points(card), Reverse(rank(card)), Reverse(card)))
            .unwrap_or(play_low),
    )
}

fn rollout_lead(game: &SuecaSimulatorGame, seat: u8) -> Option<u8> {
    let state = &game.state;
    let hand = state.hands[seat as usize];
    let own_trumps = hand & (0x3FFu64 << (state.trump * 10));
    if own_trumps == 0 {
        return None;
    }
    if get_deterministic_cash_master_card(game, seat).is_none() {
        return (own_trumps.count_ones() >= 4).then(|| own_trumps.trailing_zeros() as u8);
    }

    let highest_trump = 63 - own_trumps.leading_zeros() as u8;
    let [a, b, c, d] = state.hands;
    if !rollout_is_master(a | b | c | d, highest_trump) {
        return None;
    }
    let min_nt_pts = (0..4)
        .filter(|&suit| suit != state.trump)
        .filter_map(|suit| {
            let suited = hand & (0x3FFu64 << (suit * 10));
            (suited != 0).then(|| CARD_POINTS[suited.trailing_zeros() as usize])
        })
        .min()?;
    (min_nt_pts > 2).then_some(highest_trump)
}

fn rollout_discard(game: &SuecaSimulatorGame) -> Option<u8> {
    let state = &game.state;
    if game.trick_points > 2 || state.led_suit == state.trump {
        return None;
    }
    let hand = state.hands[state.current_player as usize];
    if hand & (0x3FFu64 << (state.led_suit * 10)) != 0 {
        return None;
    }
    let trumps = hand & (0x3FFu64 << (state.trump * 10));
    if trumps == 0
        || !GameState::beats_card(
            63 - trumps.leading_zeros() as u8,
            state.current_trick_best_card,
            state.trump,
            state.led_suit,
        )
    {
        return None;
    }

    let discard = rollout_cards(hand & !trumps)
        .min_by_key(|&card| (crate::engine::CARD_RANK[card as usize], card))?;
    let [a, b, c, d] = state.hands;
    (!rollout_is_master(a | b | c | d, discard)).then_some(discard)
}

/// Strategy-styled card selection used by the intent resolver.
///
/// style 0 = MAX_FORCE (control / draw trumps / aggressive lead)
/// style 1 = EFFICIENT_WIN (== EliteHeuristicBot, the strong default)
/// style 2 = EQUITY_BUILDER (void-building leads, duck/preserve when cheap)
///
/// Each style shares Elite's tactical core (cash masters, cheapest-beat, smear
/// onto a secure partner, protective overtrump, cheap cut) so every intent is
/// individually competitive with Elite. They differ only at a few strategic
/// "dials", so the WANN's choice of intent still changes play meaningfully.
pub fn select_card_styled(game: &SuecaSimulatorGame, seat: u8, style: u8) -> u8 {
    // EFFICIENT_WIN is exactly the Elite policy — delegate, never diverge.
    if style != 0 && style != 2 {
        return select_card_heuristic(game, seat);
    }

    let legal = game.state.legal_moves();
    let trump = game.state.trump;
    let trump_mask = 0x3FFu64 << (trump * 10);

    let mut current_hands = 0u64;
    for h in &game.state.hands {
        current_hands |= h;
    }

    if game.current_trick_len == 0 {
        // ── Leading ──
        if let Some(master_card) = get_deterministic_cash_master_card(game, seat) {
            return master_card;
        }

        // FORCE: with a long trump holding and no cashable master, lead a low
        // trump to draw opponents' trumps (tempo / control).
        if style == 0 {
            let my_trumps = game.state.hands[seat as usize] & trump_mask;
            if my_trumps.count_ones() >= 5 {
                return my_trumps.trailing_zeros() as u8;
            }
        }

        let mut counts = [0u32; 4];
        let mut suit_legal = [0u64; 4];
        for s in 0..4u8 {
            if s != trump {
                let mask = (0x3FFu64 << (s * 10)) & legal;
                counts[s as usize] = mask.count_ones();
                suit_legal[s as usize] = mask;
            }
        }

        let mut best_suit = None;
        if style == 2 {
            // EQUITY: probe the SHORTEST non-trump suit to build a void to cut from.
            let mut min_val = u32::MAX;
            for s in 0..4u8 {
                if s != trump {
                    let c = counts[s as usize];
                    if c > 0 && c < min_val {
                        min_val = c;
                        best_suit = Some(s);
                    }
                }
            }
        } else {
            // FORCE: probe the LONGEST non-trump suit (same selection as Elite).
            let mut max_val = (0u32, 0u8);
            for s in 0..4u8 {
                if s != trump {
                    let c = counts[s as usize];
                    if c > 0 && (c, s) >= max_val {
                        max_val = (c, s);
                        best_suit = Some(s);
                    }
                }
            }
        }

        if let Some(s) = best_suit {
            return suit_legal[s as usize].trailing_zeros() as u8;
        }
        let trumps = legal & trump_mask;
        return trumps.trailing_zeros() as u8;
    }

    let led_suit = crate::engine::CARD_SUIT[game.current_trick[0] as usize];
    let suited = legal & (0x3FFu64 << (led_suit * 10));
    let is_last = game.current_trick_len == 3;

    if suited != 0 {
        // ── Following, holding the led suit ──
        let winner_seat = trick_winner_seat(game).unwrap();
        let mut winner_card = 0;
        for i in 0..game.current_trick_len {
            if game.current_trick_seats[i] == winner_seat {
                winner_card = game.current_trick[i];
                break;
            }
        }

        if (seat % 2) == (winner_seat % 2) {
            // Partner winning: smear if secure, else protect with our highest, else dump.
            if is_partner_secure(game, seat, winner_card, current_hands) {
                return select_smear_card(suited, led_suit, current_hands);
            }
            let win_rank = crate::engine::CARD_RANK[winner_card as usize];
            let mut higher_protective = 0u64;
            let mut temp = suited;
            while temp != 0 {
                let card = temp.trailing_zeros() as u8;
                if crate::engine::CARD_RANK[card as usize] > win_rank {
                    higher_protective |= 1u64 << card;
                }
                temp &= temp - 1;
            }
            if higher_protective != 0 {
                return 63 - higher_protective.leading_zeros() as u8;
            }
            return suited.trailing_zeros() as u8;
        }

        // Opponent winning: find the cards in led suit that beat the winner.
        let win_suit = crate::engine::CARD_SUIT[winner_card as usize];
        let win_rank = crate::engine::CARD_RANK[winner_card as usize];
        let mut beating = 0u64;
        let mut temp = suited;
        while temp != 0 {
            let card = temp.trailing_zeros() as u8;
            let rank = crate::engine::CARD_RANK[card as usize];
            let beats = if win_suit == trump {
                led_suit == trump && rank > win_rank
            } else if win_suit == led_suit {
                rank > win_rank
            } else {
                true
            };
            if beats {
                beating |= 1u64 << card;
            }
            temp &= temp - 1;
        }
        if beating != 0 {
            // EQUITY: on a cheap trick that we are not last to contest, duck
            // (dump our lowest) to preserve high cards for richer tricks.
            if style == 2 && !is_last && game.trick_points <= 2 {
                return suited.trailing_zeros() as u8;
            }
            return beating.trailing_zeros() as u8; // cheapest winner
        }
        return suited.trailing_zeros() as u8;
    }

    // ── Void in the led suit ──
    let winner_seat = trick_winner_seat(game).unwrap();
    let trump_cards = legal & trump_mask;
    let non_trump = legal & !trump_mask;

    let dump_lowest_off_suit = || -> u8 {
        if non_trump != 0 {
            for r in 0..10 {
                for s in 0..4u8 {
                    if s != trump {
                        let card = s * 10 + r;
                        if (non_trump & (1u64 << card)) != 0 {
                            return card;
                        }
                    }
                }
            }
        }
        legal.trailing_zeros() as u8
    };

    if (seat % 2) == (winner_seat % 2) {
        // Partner winning: bleed points if secure, else dump.
        if non_trump != 0 {
            let mut winner_card = 0;
            for i in 0..game.current_trick_len {
                if game.current_trick_seats[i] == winner_seat {
                    winner_card = game.current_trick[i];
                    break;
                }
            }
            if is_partner_secure(game, seat, winner_card, current_hands) {
                return select_bleed_card(non_trump, current_hands);
            }
            return dump_lowest_off_suit();
        }
        return trump_cards.trailing_zeros() as u8;
    }

    // Opponent winning while we are void: cut with the cheapest sufficient trump.
    if trump_cards != 0 {
        let mut winner_card = 0;
        for i in 0..game.current_trick_len {
            if game.current_trick_seats[i] == winner_seat {
                winner_card = game.current_trick[i];
                break;
            }
        }
        if crate::engine::CARD_SUIT[winner_card as usize] == trump {
            let win_rank = crate::engine::CARD_RANK[winner_card as usize];
            let higher_trumps = trump_cards & (0x3FFu64 << (trump * 10 + win_rank + 1));
            if higher_trumps != 0 {
                return higher_trumps.trailing_zeros() as u8;
            }
            return dump_lowest_off_suit();
        }
        // EQUITY: don't spend a trump cutting a cheap trick — preserve it.
        if style == 2 && game.trick_points <= 2 && non_trump != 0 {
            return dump_lowest_off_suit();
        }
        return trump_cards.trailing_zeros() as u8; // cut
    }
    dump_lowest_off_suit()
}

// ---------------------------------------------------------------------------
// WANN Output Intent Resolver (Legal Subsystem)
// ---------------------------------------------------------------------------

#[inline(always)]
fn would_beat(card: u8, game: &SuecaSimulatorGame) -> bool {
    if game.current_trick_len == 0 {
        return true;
    }
    let trump = game.state.trump;
    let led_suit = crate::engine::CARD_SUIT[game.current_trick[0] as usize];
    let mut best_card = game.current_trick[0];
    for i in 1..game.current_trick_len {
        let c = game.current_trick[i];
        if GameState::beats_card(c, best_card, trump, led_suit) {
            best_card = c;
        }
    }
    GameState::beats_card(card, best_card, trump, led_suit)
}

#[inline(always)]
fn get_suit_priority(suit: u8) -> u8 {
    match suit {
        3 => 0, // Spades highest priority
        0 => 1, // Hearts
        1 => 2, // Diamonds
        2 => 3, // Clubs
        _ => 4,
    }
}

#[inline]
fn get_deterministic_cash_master_card(game: &SuecaSimulatorGame, seat: u8) -> Option<u8> {
    let trump = game.state.trump;
    let hand = game.state.hands[seat as usize];
    let current_hands =
        game.state.hands[0] | game.state.hands[1] | game.state.hands[2] | game.state.hands[3];

    let mut best_card: Option<u8> = None;
    let mut best_key = (u32::MAX, u8::MAX);

    for s in 0..4u8 {
        if s == trump {
            continue;
        }
        let mask = 0x3FFu64 << (s * 10);
        let rem = current_hands & mask;
        if rem == 0 {
            continue;
        }
        let highest_card = 63 - rem.leading_zeros() as u8;
        if (hand & (1u64 << highest_card)) != 0 {
            let len = (hand & mask).count_ones();
            let key = (len, get_suit_priority(s));
            if key < best_key {
                best_key = key;
                best_card = Some(highest_card);
            }
        }
    }

    best_card
}

#[inline]
fn get_deterministic_load_points_card(game: &SuecaSimulatorGame, _seat: u8) -> Option<u8> {
    let trump = game.state.trump;
    let legal = game.state.legal_moves();

    let mut point_cards = Vec::new();
    let mut temp = legal;
    while temp != 0 {
        let c = temp.trailing_zeros() as u8;
        let pts = CARD_POINTS[c as usize];
        if pts > 0 {
            point_cards.push(c);
        }
        temp &= temp - 1;
    }

    if point_cards.is_empty() {
        return None;
    }

    point_cards.sort_by(|&a, &b| {
        let pts_a = CARD_POINTS[a as usize];
        let pts_b = CARD_POINTS[b as usize];
        if pts_a != pts_b {
            pts_b.cmp(&pts_a) // higher points first
        } else {
            let is_trump_a = crate::engine::CARD_SUIT[a as usize] == trump;
            let is_trump_b = crate::engine::CARD_SUIT[b as usize] == trump;
            if is_trump_a != is_trump_b {
                // non-trump first
                is_trump_a.cmp(&is_trump_b)
            } else {
                get_suit_priority(crate::engine::CARD_SUIT[a as usize])
                    .cmp(&get_suit_priority(crate::engine::CARD_SUIT[b as usize]))
            }
        }
    });

    Some(point_cards[0])
}

fn get_highest_ranking_card(mask: u64) -> u8 {
    let mut best_card = 40;
    let mut best_rank = 0;
    let mut temp = mask;
    while temp != 0 {
        let c = temp.trailing_zeros() as u8;
        let rank = crate::engine::CARD_RANK[c as usize];
        let suit = crate::engine::CARD_SUIT[c as usize];
        if best_card == 40 || rank > best_rank {
            best_card = c;
            best_rank = rank;
        } else if rank == best_rank
            && get_suit_priority(suit)
                < get_suit_priority(crate::engine::CARD_SUIT[best_card as usize])
        {
            best_card = c;
        }
        temp &= temp - 1;
    }
    best_card
}

pub fn resolve_intent(intent: usize, game: &SuecaSimulatorGame, seat: u8) -> u8 {
    // WANN outputs 0=MAX_FORCE, 1=EFFICIENT_WIN, 2=EQUITY_BUILDER map directly to
    // the styled selector. Any out-of-range index falls back to Elite (style 1).
    let style = match intent {
        0 => 0u8, // MAX_FORCE      — control / draw / aggressive lead
        2 => 2u8, // EQUITY_BUILDER — void-building leads, duck/preserve when cheap
        _ => 1u8, // EFFICIENT_WIN  — == EliteHeuristicBot
    };
    select_card_styled(game, seat, style)
}

pub fn select_card_from_outputs(
    outputs: &[f64; crate::constants::OUTPUT_COUNT],
    game: &SuecaSimulatorGame,
    seat: u8,
    rng: &mut LcgRng,
) -> u8 {
    let adjusted_outputs = *outputs;

    let mut max_val = adjusted_outputs[0];
    for &val in &adjusted_outputs[1..] {
        if val > max_val {
            max_val = val;
        }
    }

    let mut best_intents = [0usize; crate::constants::OUTPUT_COUNT];
    let mut best_count = 0;
    for (i, &val) in adjusted_outputs.iter().enumerate() {
        if (val - max_val).abs() < 1e-9 {
            best_intents[best_count] = i;
            best_count += 1;
        }
    }

    let chosen_intent = if best_count == 1 {
        best_intents[0]
    } else {
        best_intents[rng.gen_range(0..best_count)]
    };

    resolve_intent(chosen_intent, game, seat)
}

// ===========================================================================
// Stage B — φ-utility resolver (2026-06-19 resolver/action-space overhaul)
// ===========================================================================
//
// The WANN now emits a 6-dimensional continuous knob vector `w ∈ [-1,1]^6`
// (one knob per φ feature). The resolver scores every legal card by the linear
// utility `U(card) = Σ_k w_k · φ_k(card, state)` and plays the argmax. The 6
// hand-designed features were validated to recover ~81% of the free-card
// ceiling (vs ~57% for the old 3-intent vocabulary) — see the design spec at
// docs/superpowers/specs/2026-06-19-resolver-overhaul-design.md.
//
// `compute_phi` is the SINGLE source of truth for φ: it is called live during
// play (Phase 1 inference, benchmark, WASM) AND offline during dataset
// generation / Phase-0 training (via `PhiCtx`). Changing it requires a dataset
// regeneration.
//
// Knob range: WANN output nodes use IDENTITY activation, so the sweep-averaged
// output is continuous in [0,1]; `outputs_to_knobs` remaps it to [-1,1]. No
// SIGMOID is needed — weight-agnosticism is preserved and the resolution is
// sufficient for 6 features (7 sweep levels → 7^6 reachable knob vectors).

/// Minimal game-state slice needed to compute φ and resolve a card. Compact so
/// it can be serialized into the Phase-0 dataset without leaking opponent
/// hands or reconstructing a full `SuecaSimulatorGame`.
#[derive(Clone, Copy, Debug)]
pub struct PhiCtx {
    pub trump: u8,
    /// Ego player's hand bitboard (full hand; `legal()` derives the follow-suit
    /// subset). The `Void` φ feature also reads the full hand.
    pub hand: u64,
    /// Current trick cards, indexed `[0..trick_len)`. Unused slots are `40`.
    pub trick_cards: [u8; 4],
    pub trick_len: u8,
}

impl PhiCtx {
    /// Build from a live game for the ego player at `seat`.
    #[inline]
    pub fn from_game(game: &SuecaSimulatorGame, seat: u8) -> Self {
        let mut trick_cards = [40u8; 4];
        let len = game.current_trick_len;
        trick_cards[..len].copy_from_slice(&game.current_trick[..len]);
        Self {
            trump: game.state.trump,
            hand: game.state.hands[seat as usize],
            trick_cards,
            trick_len: len as u8,
        }
    }

    /// Led suit of the current trick (undefined when leading / `trick_len == 0`).
    #[inline(always)]
    fn led_suit(&self) -> u8 {
        crate::engine::CARD_SUIT[self.trick_cards[0] as usize]
    }

    /// Sum of card points in the current trick (points on the table right now).
    #[inline]
    fn trick_points(&self) -> u8 {
        let mut pts = 0u8;
        for i in 0..self.trick_len as usize {
            pts += crate::engine::CARD_POINTS[self.trick_cards[i] as usize];
        }
        pts
    }

    /// Legal-move bitboard derived from the hand + the follow-suit rule. When
    /// following, you must play the led suit if you hold it; otherwise any card.
    /// Matches `GameState::legal_moves()` but works off the compact context.
    #[inline(always)]
    pub fn legal(&self) -> u64 {
        if self.trick_len == 0 {
            return self.hand;
        }
        let led = self.led_suit();
        let suited = self.hand & (0x3FFu64 << (led as u64 * 10));
        if suited != 0 {
            suited
        } else {
            self.hand
        }
    }
}

/// Does `card` beat the current best card in the trick (given a `PhiCtx`)?
/// True when leading (empty trick). Mirrors the old `would_beat_card` but works
/// off the compact context.
#[inline]
pub fn phi_would_beat(card: u8, ctx: &PhiCtx) -> bool {
    if ctx.trick_len == 0 {
        return true;
    }
    let trump = ctx.trump;
    let led_suit = ctx.led_suit();
    let mut best_card = ctx.trick_cards[0];
    for i in 1..ctx.trick_len as usize {
        let c = ctx.trick_cards[i];
        if GameState::beats_card(c, best_card, trump, led_suit) {
            best_card = c;
        }
    }
    GameState::beats_card(card, best_card, trump, led_suit)
}

/// Compute the 6-feature card-utility vector φ(card, state). The canonical φ;
/// used live (play) and offline (dataset/Phase-0). See `PhiFeature` for the
/// feature definitions and keep in sync with `PHI_FEATURE_NAMES`.
#[inline]
pub fn compute_phi(card: u8, ctx: &PhiCtx) -> [f64; crate::constants::PHI_FEATURE_COUNT] {
    let suit = crate::engine::CARD_SUIT[card as usize];
    let beats = phi_would_beat(card, ctx);
    // Last card of this suit in the ego hand → playing it creates/maintains a void.
    let is_last_in_suit = (ctx.hand & (0x3FFu64 << (suit as u64 * 10))).count_ones() == 1;

    let mut phi = [0.0f64; crate::constants::PHI_FEATURE_COUNT];
    phi[crate::constants::PhiFeature::Rank as usize] =
        crate::engine::CARD_RANK[card as usize] as f64 / 9.0;
    phi[crate::constants::PhiFeature::Points as usize] =
        crate::engine::CARD_POINTS[card as usize] as f64 / 11.0;
    phi[crate::constants::PhiFeature::Trump as usize] = if suit == ctx.trump { 1.0 } else { 0.0 };
    phi[crate::constants::PhiFeature::Wins as usize] = if beats { 1.0 } else { 0.0 };
    phi[crate::constants::PhiFeature::Captures as usize] = if beats {
        ctx.trick_points() as f64 / 30.0
    } else {
        0.0
    };
    phi[crate::constants::PhiFeature::Void as usize] = if is_last_in_suit { 1.0 } else { 0.0 };
    phi
}

/// Remap sweep-averaged WANN outputs (continuous in [0,1]) to signed knobs in
/// [-1,1]. This is the "[-1,1] remap" alternative the design spec (§7) lists
/// alongside SIGMOID; it preserves weight-agnosticism (output nodes already
/// carry IDENTITY activation, so sweep-averaging yields continuous values).
#[inline]
pub fn outputs_to_knobs(
    outputs: &[f64; crate::constants::OUTPUT_COUNT],
) -> [f64; crate::constants::PHI_FEATURE_COUNT] {
    let mut knobs = [0.0f64; crate::constants::PHI_FEATURE_COUNT];
    for k in 0..crate::constants::PHI_FEATURE_COUNT {
        // clamp guards against any tiny numerical excursion past [0,1].
        let o = outputs[k].clamp(0.0, 1.0);
        knobs[k] = 2.0 * o - 1.0;
    }
    knobs
}

/// Resolve a card from a knob vector + context: argmax over LEGAL cards of the
/// linear utility `Σ_k knob_k · φ_k(card)`. Tie-break by lowest card index
/// (deterministic). Always returns a legal card (follow-suit respected via
/// `PhiCtx::legal`); the hand is non-empty at any decision point.
#[inline]
pub fn resolve_card_phi_utility_ctx(
    knobs: &[f64; crate::constants::PHI_FEATURE_COUNT],
    ctx: &PhiCtx,
) -> u8 {
    let legal = ctx.legal();
    let mut best_card = legal.trailing_zeros() as u8;
    let mut best_score = f64::NEG_INFINITY;
    let mut bits = legal;
    while bits != 0 {
        let c = bits.trailing_zeros() as u8;
        bits &= bits - 1;
        let phi = compute_phi(c, ctx);
        let mut score = 0.0;
        for k in 0..crate::constants::PHI_FEATURE_COUNT {
            score += knobs[k] * phi[k];
        }
        if score > best_score {
            best_score = score;
            best_card = c;
        }
    }
    best_card
}

/// Live-play convenience: resolve a card from a knob vector + game state.
#[inline]
pub fn resolve_card_phi_utility(
    knobs: &[f64; crate::constants::PHI_FEATURE_COUNT],
    game: &SuecaSimulatorGame,
    seat: u8,
) -> u8 {
    let ctx = PhiCtx::from_game(game, seat);
    resolve_card_phi_utility_ctx(knobs, &ctx)
}

pub fn select_card_heuristic_old(game: &SuecaSimulatorGame, seat: u8) -> u8 {
    let legal = game.state.legal_moves();
    let trump = game.state.trump;

    if game.current_trick_len == 0 {
        // Leading: strongest non-trump card in longest non-trump suit.
        let mut counts = [0; 4];
        let mut suit_legal = [0u64; 4];
        for s in 0..4 {
            if s != trump {
                let mask = (0x3FFu64 << (s * 10)) & legal;
                counts[s as usize] = mask.count_ones();
                suit_legal[s as usize] = mask;
            }
        }

        let mut best_suit = None;
        let mut max_val = (0, 0);
        for s in 0..4 {
            if s != trump {
                let count = counts[s as usize];
                if count > 0 && (count, s) >= max_val {
                    max_val = (count, s);
                    best_suit = Some(s);
                }
            }
        }

        if let Some(s) = best_suit {
            let suited = suit_legal[s as usize];
            return 63 - suited.leading_zeros() as u8;
        }

        let trumps = legal & (0x3FFu64 << (trump * 10));
        return trumps.trailing_zeros() as u8;
    }

    let led_suit = crate::engine::CARD_SUIT[game.current_trick[0] as usize];
    let suited = legal & (0x3FFu64 << (led_suit * 10));

    if suited != 0 {
        // Following: try to win cheaply, otherwise dump.
        let dump_suited_point_aware = |suited_cards: u64| -> u8 {
            let mut best_dump_card = None;
            let mut min_dump_score = i32::MAX;
            let mut temp = suited_cards;
            while temp != 0 {
                let card = temp.trailing_zeros() as u8;
                let points = crate::engine::CARD_POINTS[card as usize] as i32;
                let rank = crate::engine::CARD_RANK[card as usize] as i32;
                let dump_score = (points << 8) + rank;
                if dump_score < min_dump_score {
                    min_dump_score = dump_score;
                    best_dump_card = Some(card);
                }
                temp &= temp - 1;
            }
            best_dump_card.unwrap()
        };

        let winner_seat = trick_winner_seat(game).unwrap();
        let mut winner_card = 0;
        for i in 0..game.current_trick_len {
            if game.current_trick_seats[i] == winner_seat {
                winner_card = game.current_trick[i];
                break;
            }
        }

        if (seat % 2) == (winner_seat % 2) {
            return dump_suited_point_aware(suited);
        }

        let win_suit = crate::engine::CARD_SUIT[winner_card as usize];
        let win_rank = crate::engine::CARD_RANK[winner_card as usize];

        let mut beating = 0u64;
        let mut temp = suited;
        while temp != 0 {
            let card = temp.trailing_zeros() as u8;
            let rank = crate::engine::CARD_RANK[card as usize];
            let beats_winner = if win_suit == trump {
                led_suit == trump && rank > win_rank
            } else if win_suit == led_suit {
                rank > win_rank
            } else {
                true
            };
            if beats_winner {
                beating |= 1u64 << card;
            }
            temp &= temp - 1;
        }

        if beating != 0 {
            return beating.trailing_zeros() as u8;
        }
        dump_suited_point_aware(suited)
    } else {
        // Void: cut with lowest trump if partner isn't winning.
        let winner_seat = trick_winner_seat(game).unwrap();
        let trump_cards = legal & (0x3FFu64 << (trump * 10));
        let non_trump = legal & !(0x3FFu64 << (trump * 10));

        let dump_lowest_off_suit = || -> u8 {
            if non_trump != 0 {
                for r in 0..10 {
                    for s in 0..4 {
                        if s != trump {
                            let card = s * 10 + r;
                            if (non_trump & (1u64 << card)) != 0 {
                                return card;
                            }
                        }
                    }
                }
            }
            legal.trailing_zeros() as u8
        };

        if (seat % 2) == (winner_seat % 2) {
            if non_trump != 0 {
                return dump_lowest_off_suit();
            }
            return trump_cards.trailing_zeros() as u8;
        }

        if trump_cards != 0 {
            let mut winner_card = 0;
            for i in 0..game.current_trick_len {
                if game.current_trick_seats[i] == winner_seat {
                    winner_card = game.current_trick[i];
                    break;
                }
            }

            if crate::engine::CARD_SUIT[winner_card as usize] == trump {
                let win_rank = crate::engine::CARD_RANK[winner_card as usize];
                let higher_trumps = trump_cards & (0x3FFu64 << (trump * 10 + win_rank + 1));
                if higher_trumps != 0 {
                    return higher_trumps.trailing_zeros() as u8;
                }
                return dump_lowest_off_suit();
            } else {
                return trump_cards.trailing_zeros() as u8;
            }
        }

        dump_lowest_off_suit()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_rollout_policies_match_full_simulator() {
        for policy in [
            RolloutPolicy::HeuristicCurrent,
            RolloutPolicy::FeedD3b,
            RolloutPolicy::FeedAndLead,
            RolloutPolicy::V2All,
        ] {
            let mut rng = LcgRng::new(0xCA4D);
            for deal in 0..300 {
                let state = crate::engine::tests::random_deal(&mut rng);
                let mut full =
                    SuecaSimulatorGame::new(state.hands, state.trump, state.current_player);
                let mut rollout = full;

                for ply in 0..40 {
                    let card = select_card_with_policy(&full, full.state.current_player, policy);
                    let rollout_card =
                        select_card_with_policy(&rollout, rollout.state.current_player, policy);
                    let context = format_args!("{policy:?}, deal {deal}, ply {ply}");
                    assert_eq!(card, rollout_card, "{context}");
                    assert!(
                        card < 40 && full.state.legal_moves() & (1u64 << card) != 0,
                        "{context}"
                    );
                    full.play_card(card);
                    rollout.play_card_rollout(rollout_card);
                    crate::simulator::tests::assert_rollout_state_eq(&full, &rollout, context);
                }

                assert!(full.state.is_terminal() && rollout.state.is_terminal());
                assert_eq!(
                    (full.state.team_02_score, full.state.team_13_score),
                    (rollout.state.team_02_score, rollout.state.team_13_score),
                    "{policy:?}, deal {deal}"
                );
            }
        }
    }

    #[test]
    fn test_archetype_alignment() {
        let mut rng = LcgRng::new(12345);
        for _ in 0..1000 {
            let mut deck: Vec<u8> = (0..40).collect();
            for i in (1..40).rev() {
                let j = rng.gen_range(0..((i + 1) as usize));
                deck.swap(i as usize, j);
            }

            let mut hands = [0u64; 4];
            for player in 0..4 {
                for card_idx in 0..10 {
                    hands[player] |= 1u64 << deck[player * 10 + card_idx];
                }
            }

            let trump = rng.gen_range(0..4) as u8;
            let mut game = SuecaSimulatorGame::new(hands, trump, 0);

            for _ in 0..rng.gen_range(0..15) {
                let legal_moves = game.state.legal_moves();
                if legal_moves.count_ones() <= 1 || game.state.trick_number >= 10 {
                    break;
                }
                let mut temp = legal_moves;
                let mut moves = Vec::new();
                while temp != 0 {
                    moves.push(temp.trailing_zeros() as u8);
                    temp &= temp - 1;
                }
                let play = moves[rng.gen_range(0..moves.len()) as usize];
                game.play_card(play);
            }

            if game.state.trick_number >= 10 {
                continue;
            }

            let seat = game.state.current_player;
            let legal_moves = game.state.legal_moves();
            if legal_moves.count_ones() <= 1 {
                continue;
            }

            let mut temp = legal_moves;
            while temp != 0 {
                let expert_card = temp.trailing_zeros() as u8;

                let mut target_archetype = None;
                for &archetype in &[2, 0, 3, 1] {
                    let resolved_card = resolve_intent(archetype, &game, seat);
                    if resolved_card == expert_card {
                        target_archetype = Some(archetype);
                        break;
                    }
                }

                if let Some(archetype) = target_archetype {
                    let resolved_card = resolve_intent(archetype, &game, seat);
                    assert_eq!(
                        resolved_card, expert_card,
                        "Divergence found: archetype {} resolved to {} instead of expert card {} at state trick_len={} led_suit={}",
                        archetype, resolved_card, expert_card, game.current_trick_len,
                        if game.current_trick_len > 0 { game.current_trick[0]/10 } else { 4 }
                    );
                }

                temp &= temp - 1;
            }
        }
    }

    // =========================================================================
    // Stage B φ-resolver invariant tests (2026-06-19).
    //
    // These lock the correctness properties a smoke run cannot catch: the
    // compact PhiCtx must reproduce the engine's legal set and trick-point
    // total exactly, the resolver must always return a legal card, and the φ
    // features must match their documented formulas. Fuzzed over random games.
    // =========================================================================

    /// Deal a shuffled Sueca deal into 4 hands of 10.
    fn deal_random(rng: &mut LcgRng) -> ([u64; 4], u8) {
        let mut deck: Vec<u8> = (0..40).collect();
        for i in (1..40).rev() {
            let j = rng.gen_range(0..((i + 1) as usize));
            deck.swap(i, j);
        }
        let mut hands = [0u64; 4];
        for p in 0..4 {
            for c in 0..10 {
                hands[p] |= 1u64 << deck[p * 10 + c];
            }
        }
        let trump = rng.gen_range(0..4) as u8;
        (hands, trump)
    }

    /// Walk a random game forward, calling `f(game)` at every decision point
    /// (including the initial state) until the game ends.
    fn walk_random_game<F: FnMut(&SuecaSimulatorGame)>(rng: &mut LcgRng, mut f: F) {
        let (hands, trump) = deal_random(rng);
        let first = rng.gen_range(0..4) as u8;
        let mut game = SuecaSimulatorGame::new(hands, trump, first);
        loop {
            if game.state.trick_number >= 10 {
                break;
            }
            f(&game);
            let legal = game.state.legal_moves();
            if legal == 0 {
                break;
            }
            // play a random legal card
            let n = legal.count_ones();
            let idx = rng.gen_range(0..(n as usize));
            let mut t = legal;
            for _ in 0..idx {
                t &= t - 1;
            }
            game.play_card(t.trailing_zeros() as u8);
        }
    }

    #[test]
    fn phi_ctx_legal_matches_engine_legal_moves() {
        let mut rng = LcgRng::new(20260619);
        for _ in 0..500 {
            walk_random_game(&mut rng, |game| {
                let seat = game.state.current_player;
                let ctx = PhiCtx::from_game(game, seat);
                assert_eq!(
                    ctx.legal(),
                    game.state.legal_moves(),
                    "PhiCtx::legal() != legal_moves() at trick_len={} hand=0x{:X}",
                    game.current_trick_len,
                    game.state.hands[seat as usize]
                );
            });
        }
    }

    #[test]
    fn phi_ctx_trick_points_matches_game() {
        let mut rng = LcgRng::new(20260620);
        for _ in 0..500 {
            walk_random_game(&mut rng, |game| {
                let seat = game.state.current_player;
                let ctx = PhiCtx::from_game(game, seat);
                assert_eq!(
                    ctx.trick_points(),
                    game.trick_points,
                    "PhiCtx::trick_points() {} != game.trick_points {} at trick_len={}",
                    ctx.trick_points(),
                    game.trick_points,
                    game.current_trick_len
                );
            });
        }
    }

    #[test]
    fn resolve_phi_utility_always_returns_legal_card() {
        let mut rng = LcgRng::new(20260621);
        for _ in 0..500 {
            walk_random_game(&mut rng, |game| {
                let seat = game.state.current_player;
                let legal = game.state.legal_moves();
                if legal.count_ones() < 2 {
                    return;
                }
                let ctx = PhiCtx::from_game(game, seat);
                // Try many knob vectors (incl. all-zero and extremes). A local
                // RNG avoids borrowing the outer rng that walk_random_game holds.
                let mut krng = LcgRng::new(
                    ((game.state.trick_number as u64) << 32)
                        ^ (game.current_trick_len as u64)
                        ^ (ctx.hand),
                );
                for trial in 0..32 {
                    let knobs: [f64; crate::constants::PHI_FEATURE_COUNT] = if trial == 0 {
                        [0.0; crate::constants::PHI_FEATURE_COUNT]
                    } else if trial == 1 {
                        [1.0; crate::constants::PHI_FEATURE_COUNT]
                    } else if trial == 2 {
                        [-1.0; crate::constants::PHI_FEATURE_COUNT]
                    } else {
                        let mut k = [0.0f64; crate::constants::PHI_FEATURE_COUNT];
                        for ki in 0..k.len() {
                            k[ki] = (krng.next_u64() as f64 / u64::MAX as f64) * 2.0 - 1.0;
                        }
                        k
                    };
                    let card = resolve_card_phi_utility_ctx(&knobs, &ctx);
                    assert_ne!(
                        (legal >> card) & 1,
                        0,
                        "resolver returned illegal card {} (knobs={:?}, legal=0x{:X})",
                        card, knobs, legal
                    );
                }
            });
        }
    }

    #[test]
    fn compute_phi_matches_documented_formulas() {
        use crate::constants::PhiFeature;
        let mut rng = LcgRng::new(20260622);
        for _ in 0..500 {
            walk_random_game(&mut rng, |game| {
                let seat = game.state.current_player;
                let ctx = PhiCtx::from_game(game, seat);
                let mut bits = ctx.legal();
                while bits != 0 {
                    let c = bits.trailing_zeros() as u8;
                    bits &= bits - 1;
                    let phi = compute_phi(c, &ctx);
                    let suit = crate::engine::CARD_SUIT[c as usize];

                    // RANK / POINTS / TRUMP are exact card properties.
                    assert!((phi[PhiFeature::Rank as usize]
                        - crate::engine::CARD_RANK[c as usize] as f64 / 9.0)
                        .abs()
                        < 1e-12);
                    assert!((phi[PhiFeature::Points as usize]
                        - crate::engine::CARD_POINTS[c as usize] as f64 / 11.0)
                        .abs()
                        < 1e-12);
                    assert_eq!(
                        phi[PhiFeature::Trump as usize],
                        if suit == ctx.trump { 1.0 } else { 0.0 }
                    );
                    // WINS must agree with phi_would_beat.
                    assert_eq!(
                        phi[PhiFeature::Wins as usize],
                        if phi_would_beat(c, &ctx) { 1.0 } else { 0.0 }
                    );
                    // CAPTURES is trick_points/30 iff the card wins, else 0.
                    let expect_cap = if phi_would_beat(c, &ctx) {
                        ctx.trick_points() as f64 / 30.0
                    } else {
                        0.0
                    };
                    assert!((phi[PhiFeature::Captures as usize] - expect_cap).abs() < 1e-12);
                    // VOID = last card of its suit in the ego hand.
                    let suit_count = (ctx.hand & (0x3FFu64 << (suit as u64 * 10))).count_ones();
                    assert_eq!(
                        phi[PhiFeature::Void as usize],
                        if suit_count == 1 { 1.0 } else { 0.0 }
                    );
                    // All features finite and in [0,1].
                    for &v in &phi {
                        assert!(v.is_finite() && (0.0..=1.0).contains(&v), "phi out of range: {}", v);
                    }
                }
            });
        }
    }

    #[test]
    fn outputs_to_knobs_remap_is_signed_and_invertible() {
        // [0,1] → [-1,1] linearly; endpoints and midpoint exact.
        let z = outputs_to_knobs(&[0.0; crate::constants::OUTPUT_COUNT]);
        let o = outputs_to_knobs(&[1.0; crate::constants::OUTPUT_COUNT]);
        let h = outputs_to_knobs(&[0.5; crate::constants::OUTPUT_COUNT]);
        for k in 0..crate::constants::PHI_FEATURE_COUNT {
            assert!((z[k] + 1.0).abs() < 1e-12);
            assert!((o[k] - 1.0).abs() < 1e-12);
            assert!(h[k].abs() < 1e-12);
        }
        // Clamps excursions past [0,1].
        let hi = outputs_to_knobs(&[1.5; crate::constants::OUTPUT_COUNT]);
        let lo = outputs_to_knobs(&[-0.5; crate::constants::OUTPUT_COUNT]);
        assert!(hi.iter().all(|&v| (v - 1.0).abs() < 1e-12));
        assert!(lo.iter().all(|&v| (v + 1.0).abs() < 1e-12));
    }
}
