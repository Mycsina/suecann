use crate::engine::GameState;

/// Wrapper around GameState for Sueca simulation state.
#[derive(Clone, Copy, Debug)]
pub struct SuecaSimulatorGame {
    pub state: GameState,
    pub current_trick: [u8; 4],
    pub current_trick_seats: [u8; 4],
    pub current_trick_len: usize,
    pub voids: [u8; 4], // Suit bitmask per player: 1 << suit
    pub trick_points: u8,
}

impl SuecaSimulatorGame {
    pub fn new(hands: [u64; 4], trump: u8, first_player: u8) -> Self {
        Self {
            state: GameState::new(hands, trump, first_player),
            current_trick: [40; 4],
            current_trick_seats: [4; 4],
            current_trick_len: 0,
            voids: [0; 4],
            trick_points: 0,
        }
    }

    pub fn play_card(&mut self, card: u8) {
        let seat = self.state.current_player;
        let suit = crate::engine::CARD_SUIT[card as usize];

        // Track voids
        if self.current_trick_len > 0 {
            let led_suit = self.state.led_suit;
            if suit != led_suit {
                self.voids[seat as usize] |= 1 << led_suit;
            }
        }

        self.current_trick[self.current_trick_len] = card;
        self.current_trick_seats[self.current_trick_len] = seat;
        self.current_trick_len += 1;

        self.state
            .play_card_and_resolve(card, &mut self.trick_points);

        if self.state.cards_played_in_trick == 0 {
            self.current_trick_len = 0;
        }
    }

    /// Fast card play that leaves `state.hash`, `voids`, and `current_trick_seats` stale.
    /// Use only with rollout policies that do not read those fields.
    #[inline(always)]
    pub fn play_card_rollout(&mut self, card: u8) {
        self.current_trick[self.current_trick_len] = card;
        self.current_trick_len += 1;
        self.state
            .play_card_and_resolve_no_hash(card, &mut self.trick_points);
        if self.state.cards_played_in_trick == 0 {
            self.current_trick_len = 0;
        }
    }
}

/// Determine trick winner from the current trick state in O(1).
#[inline(always)]
pub fn trick_winner_seat(game: &SuecaSimulatorGame) -> Option<u8> {
    if game.current_trick_len == 0 {
        None
    } else {
        Some(game.state.current_trick_winner)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::engine::tests::{assert_state_eq_except_hash, random_deal};
    use crate::heuristic::select_card_heuristic;
    use crate::rng::LcgRng;
    use std::fmt;

    #[track_caller]
    pub(crate) fn assert_rollout_state_eq(
        full: &SuecaSimulatorGame,
        rollout: &SuecaSimulatorGame,
        context: fmt::Arguments<'_>,
    ) {
        assert_state_eq_except_hash(full.state, rollout.state, context);
        assert_eq!(
            full.current_trick_len, rollout.current_trick_len,
            "{context}"
        );
        assert_eq!(
            full.current_trick[..full.current_trick_len],
            rollout.current_trick[..rollout.current_trick_len],
            "{context}"
        );
        assert_eq!(full.trick_points, rollout.trick_points, "{context}");
    }

    #[test]
    fn test_heuristic_rollout_matches_full_simulator() {
        let mut rng = LcgRng::new(0xCA4D);
        for deal in 0..500 {
            let state = random_deal(&mut rng);
            let mut full = SuecaSimulatorGame::new(state.hands, state.trump, state.current_player);
            let mut rollout = full;

            for ply in 1..=40 {
                let card = select_card_heuristic(&full, full.state.current_player);
                let rollout_card = select_card_heuristic(&rollout, rollout.state.current_player);
                assert_eq!(card, rollout_card, "deal {deal}, ply {ply}");
                assert_ne!(
                    full.state.legal_moves() & (1u64 << card),
                    0,
                    "deal {deal}, ply {ply}"
                );
                full.play_card(card);
                rollout.play_card_rollout(rollout_card);
                assert_rollout_state_eq(&full, &rollout, format_args!("deal {deal}, ply {ply}"));
            }

            assert!(full.state.is_terminal(), "deal {deal}");
            assert!(rollout.state.is_terminal(), "deal {deal}");
            assert_eq!(
                full.state.team_02_score, rollout.state.team_02_score,
                "deal {deal}"
            );
            assert_eq!(
                full.state.team_13_score, rollout.state.team_13_score,
                "deal {deal}"
            );
        }
    }
}
