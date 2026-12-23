use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use sueca_solver::engine::{CARD_RANK, CARD_SUIT, GameState};
use sueca_solver::heuristic::select_card_heuristic;
use sueca_solver::simulator::SuecaSimulatorGame;

const TRICKS_PER_HAND: u8 = 10;
const TOTAL_POINTS: u8 = 120;
const TIE_POINTS: u8 = TOTAL_POINTS / 2;

fn random_deal(rng: &mut StdRng) -> SuecaSimulatorGame {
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

fn eligible_moves(state: &GameState) -> Option<(u8, u8)> {
    if !(TRICKS_PER_HAND - 3..TRICKS_PER_HAND).contains(&state.trick_number)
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

fn play_legal(game: &mut SuecaSimulatorGame, card: u8) {
    assert!(card < 40 && game.state.legal_moves() & (1 << card) != 0);
    game.play_card(card);
}

fn play_heuristic(game: &mut SuecaSimulatorGame) {
    let card = select_card_heuristic(game, game.state.current_player);
    play_legal(game, card);
}

fn finish_hand(mut game: SuecaSimulatorGame, card: u8) -> u8 {
    let acting_team = game.state.current_player % 2;
    play_legal(&mut game, card);
    while !game.state.is_terminal() {
        play_heuristic(&mut game);
    }

    assert_eq!(game.state.hands, [0; 4]);
    assert_eq!(
        game.state.team_02_score + game.state.team_13_score,
        TOTAL_POINTS
    );
    if acting_team == 0 {
        game.state.team_02_score
    } else {
        game.state.team_13_score
    }
}

fn first_comparison(mut game: SuecaSimulatorGame) -> Option<(usize, u8, u8)> {
    while !game.state.is_terminal() {
        if let Some((trump, discard)) = eligible_moves(&game.state) {
            let position = usize::from(game.state.cards_played_in_trick) + 1;
            return Some((
                position,
                finish_hand(game, trump),
                finish_hand(game, discard),
            ));
        }
        play_heuristic(&mut game);
    }
    None
}

#[derive(Default)]
struct PairedDifferences {
    sum: f64,
    sum_of_squares: f64,
}

impl PairedDifferences {
    fn add(&mut self, difference: f64) {
        self.sum += difference;
        self.sum_of_squares += difference * difference;
    }

    fn summary(&self, n: usize, scale: f64) -> String {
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

#[derive(Default)]
struct Arm {
    points: u64,
    wins: usize,
    ties: usize,
}

impl Arm {
    fn add(&mut self, points: u8) {
        self.points += u64::from(points);
        self.wins += usize::from(points > TIE_POINTS);
        self.ties += usize::from(points == TIE_POINTS);
    }
}

#[derive(Default)]
struct Comparison {
    n: usize,
    trump: Arm,
    discard: Arm,
    equal_points: usize,
    points_difference: PairedDifferences,
    win_difference: PairedDifferences,
}

impl Comparison {
    fn add(&mut self, trump_points: u8, discard_points: u8) {
        self.n += 1;
        self.trump.add(trump_points);
        self.discard.add(discard_points);
        self.equal_points += usize::from(trump_points == discard_points);
        self.points_difference
            .add(f64::from(trump_points) - f64::from(discard_points));
        self.win_difference
            .add(f64::from(trump_points > TIE_POINTS) - f64::from(discard_points > TIE_POINTS));
    }

    fn print(&self, label: &str) {
        println!("{label} (n={})", self.n);
        if self.n == 0 {
            return;
        }
        let n = self.n as f64;
        for (name, arm) in [("trump", &self.trump), ("discard", &self.discard)] {
            println!(
                "  {name:<7} mean points {:6.3}, strict wins {:>5} ({:6.2}%), ties {:>4} ({:5.2}%)",
                arm.points as f64 / n,
                arm.wins,
                100.0 * arm.wins as f64 / n,
                arm.ties,
                100.0 * arm.ties as f64 / n,
            );
        }
        println!(
            "  paired points difference {}",
            self.points_difference.summary(self.n, 1.0),
        );
        println!(
            "  paired strict win difference {} percentage points",
            self.win_difference.summary(self.n, 100.0),
        );
        println!("  equal points across arms: {}", self.equal_points);
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let deals = args.next().map_or(100_000, |value| {
        value
            .parse::<usize>()
            .expect("deal count must be an integer")
    });
    let seed = args.next().map_or(42, |value| {
        value
            .parse::<u64>()
            .expect("seed must be an unsigned integer")
    });
    assert!(
        deals > 0 && args.next().is_none(),
        "usage: trump_or_discard [deals] [seed]"
    );

    let mut rng = StdRng::seed_from_u64(seed);
    let mut overall = Comparison::default();
    let mut by_position = std::array::from_fn::<_, 3, _>(|_| Comparison::default());
    for _ in 0..deals {
        if let Some((position, trump_points, discard_points)) =
            first_comparison(random_deal(&mut rng))
        {
            overall.add(trump_points, discard_points);
            by_position[position - 2].add(trump_points, discard_points);
        }
    }

    println!(
        "deals={deals}, seed={seed}, eligible={} ({:.2}%)",
        overall.n,
        100.0 * overall.n as f64 / deals as f64,
    );
    println!("Differences are trump minus discard with paired normal 95% confidence intervals.");
    overall.print("Overall");
    for (comparison, label) in
        by_position
            .iter()
            .zip(["Second to play", "Third to play", "Fourth to play"])
    {
        comparison.print(label);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decision() -> GameState {
        let mut game = SuecaSimulatorGame::new(
            [1 << 8, (1 << 31) | (1 << 20) | (1 << 10), 1 << 30, 1 << 3],
            3,
            0,
        );
        game.state.trick_number = 7;
        for card in [8, 3, 30] {
            play_legal(&mut game, card);
        }
        game.state
    }

    #[test]
    fn cheapest_winning_trump_and_rank_then_id_discard() {
        let mut state = decision();
        assert_eq!(eligible_moves(&state), Some((31, 10)));
        state.hands[1] = (1 << 31) | (1 << 12) | (1 << 20);
        assert_eq!(eligible_moves(&state), Some((31, 20)));
        state.hands[1] = (1 << 32) | (1 << 31) | (1 << 20);
        assert_eq!(eligible_moves(&state), Some((31, 20)));
    }

    #[test]
    fn rejects_missing_conditions() {
        let state = decision();
        for ineligible in [
            GameState {
                trick_number: 6,
                ..state
            },
            GameState {
                trick_number: 10,
                ..state
            },
            GameState {
                cards_played_in_trick: 0,
                ..state
            },
            GameState {
                led_suit: state.trump,
                ..state
            },
            GameState {
                current_trick_winner: 3,
                ..state
            },
            GameState {
                current_trick_best_card: 32,
                ..state
            },
        ] {
            assert_eq!(eligible_moves(&ineligible), None);
        }
        for hand in [(1 << 31) | (1 << 7), 1 << 31, 1 << 20] {
            let mut ineligible = state;
            ineligible.hands[1] = hand;
            assert_eq!(eligible_moves(&ineligible), None);
        }
    }

    #[test]
    fn paired_differences_include_hand_ties_as_nonwins() {
        let mut comparison = Comparison::default();
        comparison.add(61, 60);
        comparison.add(59, 62);
        comparison.add(60, 59);
        comparison.add(62, 61);
        comparison.add(60, 60);
        assert_eq!(comparison.n, 5);
        assert_eq!((comparison.trump.wins, comparison.trump.ties), (2, 2));
        assert_eq!((comparison.discard.wins, comparison.discard.ties), (2, 2));
        assert_eq!(comparison.equal_points, 1);
        assert_eq!(
            comparison.points_difference.summary(5, 1.0),
            "+0.000 [-1.518, +1.518]"
        );
        assert_eq!(
            comparison.win_difference.summary(5, 100.0),
            "+0.000 [-61.981, +61.981]"
        );
    }
}
