use rand::{Rng, SeedableRng, rngs::StdRng};
use sueca_solver::simulator::SuecaSimulatorGame;

use super::{
    CURRENT_POLICY, ChoiceComparison, Position, TIE_POINTS, first_position, learned, play_legal,
    policy_card, random_deal, team_points,
};

const PROFILES: usize = 16;
const ALL_OLD: [bool; 4] = [true; 4];

fn profile(index: usize) -> [bool; 4] {
    std::array::from_fn(|seat| index & (1 << seat) != 0)
}

fn profile_index(old: [bool; 4]) -> usize {
    old.iter()
        .enumerate()
        .map(|(seat, &is_old)| usize::from(is_old) << seat)
        .sum()
}

fn contains(allowed: [u8; 4], old: [bool; 4]) -> bool {
    allowed
        .into_iter()
        .zip(old)
        .all(|(seat, is_old)| seat & (1 << usize::from(is_old)) != 0)
}

fn compatible_profiles(position: &Position, hands: [u64; 4]) -> (SuecaSimulatorGame, [u8; 4]) {
    let mut allowed = [0b11; 4];
    let world = position
        .replay_public(hands, |game, observed| {
            let seat = usize::from(game.state.current_player);
            if allowed[seat] & 0b01 != 0 && policy_card(game, CURRENT_POLICY) != observed {
                allowed[seat] &= 0b10;
            }
            if allowed[seat] & 0b10 != 0 && policy_card(game, ALL_OLD) != observed {
                allowed[seat] &= 0b01;
            }
        })
        .expect("void-compatible allocation failed public replay");
    (world, allowed)
}

fn rollout(mut game: SuecaSimulatorGame, card: u8, old: [bool; 4]) -> u8 {
    let seat = game.state.current_player;
    play_legal(&mut game, card);
    while !game.state.is_terminal() {
        let card = policy_card(&game, old);
        play_legal(&mut game, card);
    }
    team_points(&game.state, seat)
}

#[derive(Default)]
struct Estimates {
    pairs: usize,
    points: i64,
    wins: i64,
}

impl Estimates {
    fn add(&mut self, [trump, discard]: [u8; 2]) {
        self.pairs += 1;
        self.points += i64::from(trump) - i64::from(discard);
        self.wins += i64::from(trump > TIE_POINTS) - i64::from(discard > TIE_POINTS);
    }

    fn chooses_trump(&self) -> bool {
        assert!(self.pairs > 0);
        (self.wins, self.points) >= (0, 0)
    }
}

#[derive(Default)]
struct Inference {
    actual_scores: Option<[u8; 2]>,
    legal_current: Estimates,
    legal_prior: Estimates,
    unknown_posterior: Estimates,
    known_posterior: Estimates,
    compatible_worlds: usize,
}

impl Inference {
    fn observe(
        &mut self,
        allowed: [u8; 4],
        scores: [[u8; 2]; PROFILES],
        known: usize,
        actual: bool,
    ) {
        self.legal_current.add(scores[0]);
        let mut compatible_world = false;
        for (index, scores) in scores.into_iter().enumerate() {
            self.legal_prior.add(scores);
            if contains(allowed, profile(index)) {
                compatible_world = true;
                self.unknown_posterior.add(scores);
                if index == known {
                    self.known_posterior.add(scores);
                    if actual {
                        assert!(self.actual_scores.replace(scores).is_none());
                    }
                }
            }
        }
        self.compatible_worlds += usize::from(compatible_world);
    }
}

fn infer(position: &Position, actual_old: [bool; 4]) -> Inference {
    let mut inference = Inference::default();
    let known = profile_index(actual_old);
    position.worlds(|remaining| {
        let (world, compatible) = compatible_profiles(position, remaining);
        let scores = std::array::from_fn(|index| {
            let old = profile(index);
            [position.trump, position.discard].map(|card| rollout(world, card, old))
        });
        inference.observe(
            compatible,
            scores,
            known,
            remaining == position.game.state.hands,
        );
    });
    assert!(
        inference.actual_scores.is_some(),
        "the actual allocation and profile must reproduce the observed history"
    );
    inference
}

#[derive(Default)]
struct Summary {
    positions: usize,
    legal_worlds: usize,
    legal_pairs: usize,
    compatible_worlds: usize,
    compatible_pairs: usize,
    known_worlds: usize,
    legal_current: ChoiceComparison,
    legal_prior: ChoiceComparison,
    unknown: ChoiceComparison,
    known: ChoiceComparison,
    learned: ChoiceComparison,
    unknown_vs_prior: ChoiceComparison,
    unknown_vs_current: ChoiceComparison,
}

impl Summary {
    fn add(&mut self, inference: &Inference, learned: bool) {
        self.positions += 1;
        self.legal_worlds += inference.legal_current.pairs;
        self.legal_pairs += inference.legal_prior.pairs;
        self.compatible_worlds += inference.compatible_worlds;
        self.compatible_pairs += inference.unknown_posterior.pairs;
        self.known_worlds += inference.known_posterior.pairs;

        let actual = inference.actual_scores.unwrap();
        let legal_current = inference.legal_current.chooses_trump();
        let legal_prior = inference.legal_prior.chooses_trump();
        let unknown = inference.unknown_posterior.chooses_trump();
        let known = inference.known_posterior.chooses_trump();
        self.legal_current.add(actual, legal_current, true);
        self.legal_prior.add(actual, legal_prior, true);
        self.unknown.add(actual, unknown, true);
        self.known.add(actual, known, true);
        self.learned.add(actual, learned, true);
        self.unknown_vs_prior.add(actual, unknown, legal_prior);
        self.unknown_vs_current.add(actual, unknown, legal_current);
    }

    fn print(&self, label: &str) {
        let n = self.positions;
        println!("{label} positions={n}");
        if n == 0 {
            return;
        }
        let count = n as f64;
        for (name, total) in [
            ("Legal worlds", self.legal_worlds),
            ("Legal world/profile pairs", self.legal_pairs),
            ("Unknown-policy compatible worlds", self.compatible_worlds),
            ("Unknown-policy compatible pairs", self.compatible_pairs),
            ("Known-policy compatible worlds", self.known_worlds),
        ] {
            println!(
                "  {name}: {total} total, {:.3} per position",
                total as f64 / count
            );
        }
        self.legal_current
            .print("Legal worlds with current continuations vs always trump", n);
        self.legal_prior
            .print("Legal worlds with the policy prior vs always trump", n);
        self.unknown
            .print("Unknown-policy posterior vs always trump", n);
        self.known
            .print("Known-policy posterior (diagnostic) vs always trump", n);
        self.learned.print("Frozen learned rule vs always trump", n);
        self.unknown_vs_prior.print(
            "Unknown-policy posterior vs legal worlds with the policy prior",
            n,
        );
        self.unknown_vs_current.print(
            "Unknown-policy posterior vs legal worlds with current continuations",
            n,
        );
    }
}

pub(super) fn run(mut args: impl Iterator<Item = String>) {
    let positions = args.next().map_or(10_000, |value| {
        value
            .parse::<usize>()
            .expect("position count must be an integer")
    });
    let seed = args.next().map_or(713_031, |value| {
        value
            .parse::<u64>()
            .expect("seed must be an unsigned integer")
    });
    assert!(
        positions > 0 && args.next().is_none(),
        "usage: endgame_worlds mixed [positions] [seed]"
    );

    let mut rng = StdRng::seed_from_u64(seed);
    let mut overall = Summary::default();
    let mut by_position: [Summary; 3] = Default::default();
    let mut deals = 0;
    while overall.positions < positions {
        deals += 1;
        let game = random_deal(&mut rng);
        let old = std::array::from_fn(|_| rng.random::<bool>());
        if let Some(position) = first_position(game, old) {
            let inference = infer(&position, old);
            let learned =
                learned::choose(&position.game, position.trump, position.discard) == position.trump;
            overall.add(&inference, learned);
            by_position[position.game.current_trick_len - 1].add(&inference, learned);
        }
    }

    println!("Mixed seat policies, seed={seed}, deals={deals}, eligible positions={positions}");
    println!("Every seat independently draws current or old with equal probability before play.");
    println!("The prior gives each legal world/profile pair equal weight within a position.");
    println!(
        "The posterior keeps the pairs that reproduce the observed cards. It does not condition on first eligibility."
    );
    println!("Choices maximize expected strict wins, then points, then prefer trump.");
    println!(
        "Evaluation uses the actual deal and mixed continuation on each branch. Positions have equal weight."
    );
    println!("Differences compare the named choices, with paired 95% normal intervals.");
    overall.print("Overall");
    for (summary, position) in
        by_position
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
    fn compatible_pairs_weight_worlds_by_their_profile_count() {
        let mut result = Inference::default();
        result.observe([0b11, 0b11, 0b01, 0b01], [[62, 59]; PROFILES], 0, true);
        result.observe([0b01; 4], [[54, 64]; PROFILES], 0, false);
        assert_eq!(result.actual_scores, Some([62, 59]));
        assert_eq!(result.legal_prior.pairs, 32);
        assert_eq!(result.unknown_posterior.pairs, 5);
        assert_eq!(result.unknown_posterior.points, 2);
        assert_eq!(result.unknown_posterior.wins, 3);
        assert_eq!(result.known_posterior.pairs, 2);
        assert_eq!(result.known_posterior.points, -7);
        assert!(result.unknown_posterior.chooses_trump());
        assert!(!result.known_posterior.chooses_trump());
    }

    #[test]
    fn seat_masks_match_independently_replayed_profiles() {
        let mut rng = StdRng::seed_from_u64(713_031);
        let old = [true, false, false, true];
        let position = (0..100)
            .find_map(|_| first_position(random_deal(&mut rng), old))
            .unwrap();
        position.worlds(|hands| {
            let (_, allowed) = compatible_profiles(&position, hands);
            for index in 0..PROFILES {
                let old = profile(index);
                let mut matches = true;
                position
                    .replay_public(hands, |game, observed| {
                        matches &= policy_card(game, old) == observed;
                    })
                    .unwrap();
                assert_eq!(contains(allowed, old), matches);
            }
        });
    }
}
