#[allow(dead_code)]
mod learned;
#[path = "worlds/misspecified.rs"]
mod misspecified;
#[path = "worlds/mixed.rs"]
mod mixed;
mod strategy;

use rand::{SeedableRng, rngs::StdRng};
use strategy::{
    PairedDifferences, TIE_POINTS, eligible_moves, play_legal, policy_card, random_deal,
    team_points,
};
use sueca_solver::{engine::GameState, simulator::SuecaSimulatorGame};

const DECK: u64 = (1 << 40) - 1;
const CURRENT_POLICY: [bool; 4] = [false; 4];

struct Position {
    game: SuecaSimulatorGame,
    first: u8,
    history: Vec<(u8, u8)>,
    played: [u64; 4],
    trump: u8,
    discard: u8,
}

fn sample_position(rng: &mut StdRng) -> Option<Position> {
    first_position(random_deal(rng), CURRENT_POLICY)
}

fn first_position(mut game: SuecaSimulatorGame, old: [bool; 4]) -> Option<Position> {
    let first = game.state.current_player;
    let mut history = Vec::with_capacity(39);
    let mut played = [0; 4];
    while !game.state.is_terminal() {
        if let Some((trump, discard)) = eligible_moves(&game.state) {
            return Some(Position {
                game,
                first,
                history,
                played,
                trump,
                discard,
            });
        }
        let seat = game.state.current_player;
        let card = policy_card(&game, old);
        history.push((seat, card));
        played[usize::from(seat)] |= 1 << card;
        play_legal(&mut game, card);
    }
    None
}

fn enumerate(
    unseen: u64,
    voids: &[u8; 4],
    capacity: &mut [u32; 4],
    hands: &mut [u64; 4],
    visit: &mut impl FnMut([u64; 4]),
) {
    if unseen == 0 {
        assert_eq!(*capacity, [0; 4]);
        visit(*hands);
        return;
    }
    let card = unseen.trailing_zeros();
    let bit = 1 << card;
    let suit = 1 << (card / 10);
    for seat in 0..4 {
        if capacity[seat] == 0 || voids[seat] & suit != 0 {
            continue;
        }
        capacity[seat] -= 1;
        hands[seat] |= bit;
        enumerate(unseen ^ bit, voids, capacity, hands, visit);
        hands[seat] ^= bit;
        capacity[seat] += 1;
    }
}

impl Position {
    fn worlds(&self, mut visit: impl FnMut([u64; 4])) {
        let ego = usize::from(self.game.state.current_player);
        let mut hands = [0; 4];
        hands[ego] = self.game.state.hands[ego];
        let unseen = DECK & !(hands[ego] | self.played.iter().fold(0, |all, hand| all | hand));
        let mut capacity = self.played.map(|cards| 10 - cards.count_ones());
        capacity[ego] = 0;
        assert_eq!(unseen.count_ones(), capacity.iter().sum::<u32>());
        enumerate(
            unseen,
            &self.game.voids,
            &mut capacity,
            &mut hands,
            &mut visit,
        );
    }

    fn replay(&self, remaining: [u64; 4]) -> Option<(SuecaSimulatorGame, bool, bool)> {
        let mut policy_matches = true;
        let mut no_earlier_eligible = true;
        let game = self.replay_public(remaining, |game, card| {
            policy_matches = policy_matches && policy_card(game, CURRENT_POLICY) == card;
            no_earlier_eligible = no_earlier_eligible && eligible_moves(&game.state).is_none();
        })?;
        Some((game, policy_matches, no_earlier_eligible))
    }

    fn replay_public(
        &self,
        remaining: [u64; 4],
        mut observe: impl FnMut(&SuecaSimulatorGame, u8),
    ) -> Option<SuecaSimulatorGame> {
        // Replay the public cards from a fresh deal so the hash tracks this allocation.
        let original = std::array::from_fn(|seat| remaining[seat] | self.played[seat]);
        assert!(original.iter().all(|hand| hand.count_ones() == 10));
        let mut game = SuecaSimulatorGame::new(original, self.game.state.trump, self.first);
        for &(seat, card) in &self.history {
            if game.state.current_player != seat || game.state.legal_moves() & (1 << card) == 0 {
                return None;
            }
            observe(&game, card);
            play_legal(&mut game, card);
        }
        assert_eq!(game.state.hands, remaining);
        assert_eq!(game.state.current_player, self.game.state.current_player);
        assert_eq!(game.state.trick_number, self.game.state.trick_number);
        assert_eq!(game.state.team_02_score, self.game.state.team_02_score);
        assert_eq!(game.state.team_13_score, self.game.state.team_13_score);
        assert_eq!(game.voids, self.game.voids);
        let len = game.current_trick_len;
        assert_eq!(len, self.game.current_trick_len);
        assert_eq!(game.current_trick[..len], self.game.current_trick[..len]);
        Some(game)
    }
}

fn minimax(state: GameState, trick_points: u8, team: u8) -> u8 {
    if state.is_terminal() {
        return team_points(&state, team);
    }
    let maximize = state.current_player % 2 == team;
    let mut best = if maximize { 0 } else { 120 };
    let mut legal = state.legal_moves();
    assert_ne!(legal, 0);
    while legal != 0 {
        let card = legal.trailing_zeros() as u8;
        legal &= legal - 1;
        let mut next = state;
        let mut next_points = trick_points;
        next.play_card_and_resolve(card, &mut next_points);
        let points = minimax(next, next_points, team);
        best = if maximize {
            best.max(points)
        } else {
            best.min(points)
        };
    }
    best
}

fn branch(mut game: SuecaSimulatorGame, card: u8, team: u8) -> (u8, u8) {
    play_legal(&mut game, card);
    let exact = minimax(game.state, game.trick_points, team);
    while !game.state.is_terminal() {
        let next = policy_card(&game, CURRENT_POLICY);
        play_legal(&mut game, next);
    }
    (team_points(&game.state, team), exact)
}

#[derive(Default)]
struct Rankings {
    discard: usize,
    tie: usize,
    trump: usize,
}

impl Rankings {
    fn add(&mut self, difference: i64) {
        use std::cmp::Ordering::*;
        match difference.cmp(&0) {
            Less => self.discard += 1,
            Equal => self.tie += 1,
            Greater => self.trump += 1,
        }
    }

    fn reverses(&self) -> bool {
        self.discard > 0 && self.trump > 0
    }

    fn display(&self) -> String {
        format!("{}/{}/{}", self.discard, self.tie, self.trump)
    }
}

#[derive(Default)]
struct Method {
    points: i64,
    wins: i64,
    ties: [usize; 2],
    worlds: Rankings,
}

impl Method {
    fn add(&mut self, trump: u8, discard: u8) -> i64 {
        let difference = i64::from(trump) - i64::from(discard);
        self.points += difference;
        self.wins += i64::from(trump > TIE_POINTS) - i64::from(discard > TIE_POINTS);
        self.ties[0] += usize::from(trump == TIE_POINTS);
        self.ties[1] += usize::from(discard == TIE_POINTS);
        self.worlds.add(difference);
        difference
    }

    fn prefers_trump(&self) -> bool {
        (self.wins, self.points) >= (0, 0)
    }
}

#[derive(Default)]
struct Evaluation {
    count: usize,
    actual: usize,
    heuristic: Method,
    exact: Method,
    world_disagreements: usize,
    world_opposites: usize,
}

impl Evaluation {
    fn add(&mut self, trump: (u8, u8), discard: (u8, u8), actual: bool) {
        self.actual += usize::from(actual);
        self.count += 1;
        let heuristic = self.heuristic.add(trump.0, discard.0).signum();
        let exact = self.exact.add(trump.1, discard.1).signum();
        self.world_disagreements += usize::from(heuristic != exact);
        self.world_opposites += usize::from(heuristic * exact == -1);
    }
}

fn evaluate(position: &Position) -> ([Evaluation; 4], [u8; 2]) {
    let [
        mut actual_only,
        mut legal,
        mut compatible,
        mut selection_adjusted,
    ] = std::array::from_fn(|_| Evaluation::default());
    let team = position.game.state.current_player % 2;
    let mut actual_scores = None;
    position.worlds(|remaining| {
        let (world, policy_matches, no_earlier_eligible) = position
            .replay(remaining)
            .expect("void-compatible allocation failed public replay");
        let actual = remaining == position.game.state.hands;
        let trump = branch(world, position.trump, team);
        let discard = branch(world, position.discard, team);
        legal.add(trump, discard, actual);
        if policy_matches {
            compatible.add(trump, discard, actual);
            if no_earlier_eligible {
                selection_adjusted.add(trump, discard, actual);
            }
        }
        if actual {
            actual_only.add(trump, discard, actual);
            actual_scores = Some([trump.0, discard.0]);
        }
    });
    let groups = [actual_only, legal, compatible, selection_adjusted];
    for group in &groups {
        assert_eq!(
            group.actual, 1,
            "actual allocation must appear exactly once"
        );
    }
    (groups, actual_scores.expect("missing actual scores"))
}

#[derive(Default)]
struct MethodTotals {
    points: PairedDifferences,
    wins: PairedDifferences,
    ties: [f64; 2],
    positions: Rankings,
    reversals: usize,
}

impl MethodTotals {
    fn add(&mut self, method: &Method, worlds: f64) {
        self.points.add(method.points as f64 / worlds);
        self.wins.add(method.wins as f64 / worlds);
        self.ties[0] += method.ties[0] as f64 / worlds;
        self.ties[1] += method.ties[1] as f64 / worlds;
        self.positions.add(method.points);
        self.reversals += usize::from(method.worlds.reverses());
    }

    fn print(&self, label: &str, positions: usize) {
        let n = positions as f64;
        println!(
            "  {label} points {}, strict wins {} pp, trump/discard ties {:.3}%/{:.3}%",
            self.points.summary(positions, 1.0),
            self.wins.summary(positions, 100.0),
            100.0 * self.ties[0] / n,
            100.0 * self.ties[1] / n,
        );
        println!(
            "    position rankings {} (discard/tie/trump), within-position reversals {} ({:.2}%)",
            self.positions.display(),
            self.reversals,
            100.0 * self.reversals as f64 / n,
        );
    }
}

#[derive(Default)]
struct Summary {
    positions: usize,
    worlds: usize,
    heuristic: MethodTotals,
    exact: MethodTotals,
    position_disagreements: usize,
    position_opposites: usize,
    world_disagreements: f64,
    world_opposites: f64,
}

impl Summary {
    fn add(&mut self, evaluation: &Evaluation) {
        self.positions += 1;
        self.worlds += evaluation.count;
        let worlds = evaluation.count as f64;
        self.heuristic.add(&evaluation.heuristic, worlds);
        self.exact.add(&evaluation.exact, worlds);
        let heuristic = evaluation.heuristic.points.signum();
        let exact = evaluation.exact.points.signum();
        self.position_disagreements += usize::from(heuristic != exact);
        self.position_opposites += usize::from(heuristic * exact == -1);
        self.world_disagreements += evaluation.world_disagreements as f64 / worlds;
        self.world_opposites += evaluation.world_opposites as f64 / worlds;
    }

    fn print(&self, label: &str) {
        println!(
            "{label} positions={}, worlds={}",
            self.positions, self.worlds
        );
        if self.positions == 0 {
            return;
        }
        self.heuristic.print("Heuristic", self.positions);
        self.exact.print("Perfect information", self.positions);
        let n = self.positions as f64;
        println!(
            "  Position ranking disagreements {} ({:.2}%), opposite rankings {} ({:.2}%)",
            self.position_disagreements,
            100.0 * self.position_disagreements as f64 / n,
            self.position_opposites,
            100.0 * self.position_opposites as f64 / n,
        );
        println!(
            "  Mean within-position world disagreement {:.2}%, opposite rankings {:.2}%",
            100.0 * self.world_disagreements / n,
            100.0 * self.world_opposites / n,
        );
    }
}

#[derive(Default)]
struct ChoiceComparison {
    points: PairedDifferences,
    wins: PairedDifferences,
    disagreements: usize,
}

impl ChoiceComparison {
    fn add(&mut self, actual_scores: [u8; 2], challenger: bool, reference: bool) {
        let challenger_points = actual_scores[usize::from(!challenger)];
        let reference_points = actual_scores[usize::from(!reference)];
        self.points
            .add(f64::from(challenger_points) - f64::from(reference_points));
        self.wins.add(
            f64::from(challenger_points > TIE_POINTS) - f64::from(reference_points > TIE_POINTS),
        );
        self.disagreements += usize::from(challenger != reference);
    }

    fn print(&self, label: &str, n: usize) {
        println!(
            "  {label}: {} different choices, points {}, strict wins {} pp",
            self.disagreements,
            self.points.summary(n, 1.0),
            self.wins.summary(n, 100.0)
        );
    }
}

#[derive(Default)]
struct ChoiceSummary {
    n: usize,
    legal_vs_trump: ChoiceComparison,
    compatible_vs_trump: ChoiceComparison,
    learned_vs_trump: ChoiceComparison,
    compatible_vs_legal: ChoiceComparison,
}

impl ChoiceSummary {
    fn add(&mut self, actual_scores: [u8; 2], legal: bool, compatible: bool, learned: bool) {
        self.n += 1;
        self.legal_vs_trump.add(actual_scores, legal, true);
        self.compatible_vs_trump
            .add(actual_scores, compatible, true);
        self.learned_vs_trump.add(actual_scores, learned, true);
        self.compatible_vs_legal
            .add(actual_scores, compatible, legal);
    }

    fn print(&self, label: &str) {
        println!("{label} positions={}", self.n);
        self.legal_vs_trump.print("Legal vs always trump", self.n);
        self.compatible_vs_trump
            .print("Policy compatible vs always trump", self.n);
        self.learned_vs_trump
            .print("Frozen learned rule vs always trump", self.n);
        self.compatible_vs_legal
            .print("Policy compatible vs legal", self.n);
    }
}

fn main() {
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().is_some_and(|value| value == "mixed") {
        args.next();
        mixed::run(args);
        return;
    }
    if args.peek().is_some_and(|value| value == "misspecified") {
        args.next();
        misspecified::run(args);
        return;
    }
    let positions = args.next().map_or(2_000, |value| {
        value
            .parse::<usize>()
            .expect("position count must be an integer")
    });
    let seed = args.next().map_or(60_719, |value| {
        value
            .parse::<u64>()
            .expect("seed must be an unsigned integer")
    });
    assert!(
        positions > 0 && args.next().is_none(),
        "usage: endgame_worlds [positions] [seed]"
    );

    let mut rng = StdRng::seed_from_u64(seed);
    let mut overall: [Summary; 4] = Default::default();
    let mut by_position: [[Summary; 3]; 4] = Default::default();
    let mut choices = ChoiceSummary::default();
    let mut choices_by_position: [ChoiceSummary; 3] = Default::default();
    let mut deals = 0;
    while overall[0].positions < positions {
        deals += 1;
        if let Some(position) = sample_position(&mut rng) {
            let (groups, actual_scores) = evaluate(&position);
            let order = position.game.current_trick_len - 1;
            for (group, result) in groups.iter().enumerate() {
                overall[group].add(result);
                by_position[group][order].add(result);
            }
            let legal = groups[1].heuristic.prefers_trump();
            let compatible = groups[2].heuristic.prefers_trump();
            let learned =
                learned::choose(&position.game, position.trump, position.discard) == position.trump;
            choices.add(actual_scores, legal, compatible, learned);
            choices_by_position[order].add(actual_scores, legal, compatible, learned);
        }
    }

    println!("seed={seed}, deals={deals}, eligible positions={positions}");
    println!("Worlds weighted uniformly within position. Positions weighted equally.");
    println!("Differences are trump minus discard, with paired 95% normal intervals.");
    println!("Rankings compare final card points.");
    println!("A within-position reversal requires worlds favoring each action strictly.");
    println!("Disagreement includes differences involving ties. Opposite rankings exclude ties.");
    for (group, label) in [
        "Actual deal",
        "Legal worlds",
        "Policy-compatible worlds (public play only)",
        "Policy-compatible worlds with first-eligibility adjustment (diagnostic)",
    ]
    .iter()
    .enumerate()
    {
        println!("{label}");
        overall[group].print("Overall");
        for (summary, position) in
            by_position[group]
                .iter()
                .zip(["Second to play", "Third to play", "Fourth to play"])
        {
            summary.print(position);
        }
    }
    println!(
        "Retained {} of {} legal worlds ({:.2}%) consistent with observed policy choices.",
        overall[2].worlds,
        overall[1].worlds,
        100.0 * overall[2].worlds as f64 / overall[1].worlds as f64
    );
    println!(
        "Of policy-compatible worlds, {} of {} ({:.2}%) also match first eligibility.",
        overall[3].worlds,
        overall[2].worlds,
        100.0 * overall[3].worlds as f64 / overall[2].worlds as f64
    );
    println!("Actual-deal evaluation of action choices with heuristic continuations.");
    println!("Inference choices maximize expected strict wins, then points, then prefer trump.");
    choices.print("Overall");
    for (summary, position) in
        choices_by_position
            .iter()
            .zip(["Second to play", "Third to play", "Fourth to play"])
    {
        summary.print(position);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocates_distinct_cards_once_per_hand_assignment() {
        let mut worlds = Vec::new();
        enumerate(
            (1 << 1) | (1 << 11) | (1 << 21),
            &[0; 4],
            &mut [0, 1, 1, 1],
            &mut [1, 0, 0, 0],
            &mut |world| {
                assert_eq!(world[0], 1);
                worlds.push(world);
            },
        );
        assert_eq!(worlds.len(), 6);
        worlds.sort_unstable();
        worlds.dedup();
        assert_eq!(worlds.len(), 6);
    }

    #[test]
    fn voids_exclude_incompatible_allocations() {
        let mut worlds = Vec::new();
        enumerate(
            (1 << 1) | (1 << 11),
            &[0, 1, 2, 0],
            &mut [0, 1, 1, 0],
            &mut [0; 4],
            &mut |world| worlds.push(world),
        );
        assert_eq!(worlds, [[0, 1 << 11, 1 << 1, 0]]);
    }

    #[test]
    fn minimax_scores_the_final_trick_for_either_team() {
        let mut game = GameState::new([1 << 9, 1 << 30, 1, 1 << 10], 3, 0);
        game.trick_number = 9;
        game.team_02_score = 60;
        game.team_13_score = 49;
        assert_eq!(minimax(game, 0, 0), 60);
        assert_eq!(minimax(game, 0, 1), 60);
    }

    #[test]
    fn replay_reconstructs_actual_game_and_hash() {
        let mut rng = StdRng::seed_from_u64(42);
        let position = (0..100).find_map(|_| sample_position(&mut rng)).unwrap();
        let (actual, compatible, first_eligible) =
            position.replay(position.game.state.hands).unwrap();
        assert_eq!(actual.state, position.game.state);
        assert!(compatible);
        assert!(first_eligible);
        let (groups, _) = evaluate(&position);
        assert_eq!(groups[0].count, 1);
        assert!(groups[1].count >= groups[2].count);
        assert!(groups[2].count >= groups[3].count);
        assert!(groups[3].count > 0);
    }

    #[test]
    fn some_legal_worlds_disagree_with_the_observed_policy() {
        let mut rng = StdRng::seed_from_u64(42);
        let witness = (0..100)
            .filter_map(|_| sample_position(&mut rng))
            .any(|position| {
                let mut found = false;
                position.worlds(|remaining| {
                    let (_, policy_matches, _) = position.replay(remaining).unwrap();
                    found |= !policy_matches;
                });
                found
            });
        assert!(witness);
    }

    #[test]
    fn minimax_selects_the_best_lead_in_a_two_trick_fixture() {
        let mut game = GameState::new(
            [
                (1 << 9) | (1 << 30),
                (1 << 1) | (1 << 29),
                (1 << 10) | (1 << 31),
                (1 << 19) | 1,
            ],
            3,
            0,
        );
        game.trick_number = 8;
        game.team_02_score = 40;
        game.team_13_score = 47;

        let mut ace_first = game;
        let mut trick_points = 0;
        ace_first.play_card_and_resolve(9, &mut trick_points);
        assert_eq!(minimax(ace_first, trick_points, 0), 73);

        let mut trump_first = game;
        let mut trick_points = 0;
        trump_first.play_card_and_resolve(30, &mut trick_points);
        assert_eq!(minimax(trump_first, trick_points, 0), 40);
        assert_eq!(minimax(game, 0, 0), 73);
    }
}
