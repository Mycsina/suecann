use rand::{Rng, rngs::StdRng, seq::SliceRandom};
use sueca_solver::engine::{CARD_RANK, CARD_SUIT, GameState};
use sueca_solver::heuristic::{select_card_heuristic, select_card_heuristic_old};
use sueca_solver::simulator::SuecaSimulatorGame;

const TRICKS_PER_HAND: u8 = 10;
const TOTAL_POINTS: u8 = 120;
pub const TIE_POINTS: u8 = TOTAL_POINTS / 2;

pub fn random_deal(rng: &mut StdRng) -> SuecaSimulatorGame {
    let mut deck = std::array::from_fn::<_, 40, _>(|index| index as u8);
    deck.shuffle(rng);
    let mut hands = [0; 4];
    for (hand, cards) in hands.iter_mut().zip(deck.chunks_exact(10)) {
        *hand = cards.iter().fold(0, |mask, card| mask | (1 << card));
    }
    let trump = rng.random_range(0..4);
    let first_player = rng.random_range(0..4);
    SuecaSimulatorGame::new(hands, trump, first_player)
}

pub fn eligible_moves(state: &GameState) -> Option<(u8, u8)> {
    if state.trick_number < TRICKS_PER_HAND - 3 {
        return None;
    }
    eligible_moves_any_trick(state)
}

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

    let legal_cards = || (0..40).filter(|&card| legal & (1 << card) != 0);
    let by_rank = |card: &u8| (CARD_RANK[*card as usize], *card);
    let trump = legal_cards()
        .filter(|&card| {
            CARD_SUIT[card as usize] == state.trump
                && GameState::beats_card(
                    card,
                    state.current_trick_best_card,
                    state.trump,
                    state.led_suit,
                )
        })
        .min_by_key(by_rank)?;
    let discard = legal_cards()
        .filter(|&card| CARD_SUIT[card as usize] != state.trump)
        .min_by_key(by_rank)?;
    Some((trump, discard))
}

pub fn play_legal(game: &mut SuecaSimulatorGame, card: u8) {
    assert!(card < 40 && game.state.legal_moves() & (1 << card) != 0);
    game.play_card(card);
}

pub fn policy_card(game: &SuecaSimulatorGame, old: [bool; 4]) -> u8 {
    let seat = game.state.current_player;
    if old[seat as usize] {
        select_card_heuristic_old(game, seat)
    } else {
        select_card_heuristic(game, seat)
    }
}

pub fn team_points(state: &GameState, seat: u8) -> u8 {
    assert!(state.is_terminal());
    assert_eq!(state.hands, [0; 4]);
    assert_eq!(state.team_02_score + state.team_13_score, TOTAL_POINTS);
    if seat % 2 == 0 {
        state.team_02_score
    } else {
        state.team_13_score
    }
}

#[derive(Default)]
pub struct PairedDifferences {
    sum: f64,
    sum_of_squares: f64,
}

impl PairedDifferences {
    pub fn add(&mut self, difference: f64) {
        self.sum += difference;
        self.sum_of_squares += difference * difference;
    }

    pub fn summary(&self, n: usize, scale: f64) -> String {
        if n == 0 {
            return "n/a".to_string();
        }
        let count = n as f64;
        let mean = self.sum / count;
        if n == 1 {
            return format!("{:+.3} [n/a]", scale * mean);
        }
        let variance = (self.sum_of_squares - self.sum * mean) / (count - 1.0);
        let half_width = 1.96 * (variance / count).sqrt();
        format!(
            "{:+.3} [{:+.3}, {:+.3}]",
            scale * mean,
            scale * (mean - half_width),
            scale * (mean + half_width),
        )
    }
}
