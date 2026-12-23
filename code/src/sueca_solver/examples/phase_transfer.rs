mod strategy;

use rand::{Rng, SeedableRng, rngs::StdRng};
use strategy::{
    PairedDifferences, TIE_POINTS, eligible_moves_any_trick, play_legal, policy_card, random_deal,
    team_points,
};
use sueca_solver::simulator::SuecaSimulatorGame;

const TRICKS: usize = 9;
const SCENARIOS: [(&str, bool, bool, bool); 4] = [
    ("All current", false, false, false),
    ("All old", true, true, true),
    (
        "Current focal and partner, old opponents",
        false,
        false,
        true,
    ),
    (
        "Current focal and opponents, old partner",
        false,
        true,
        false,
    ),
];

#[derive(Clone, Copy)]
struct Decision {
    acting: u8,
    discard_points: Option<u8>,
}

fn finish_heuristic(mut game: SuecaSimulatorGame, old: [bool; 4]) -> SuecaSimulatorGame {
    while !game.state.is_terminal() {
        let card = policy_card(&game, old);
        play_legal(&mut game, card);
    }
    game
}

fn baseline_with_first_decisions(
    mut game: SuecaSimulatorGame,
    old: [bool; 4],
) -> (SuecaSimulatorGame, [Option<Decision>; TRICKS]) {
    let mut decisions = [None; TRICKS];
    while !game.state.is_terminal() {
        let incumbent = policy_card(&game, old);
        let trick = usize::from(game.state.trick_number);
        if trick < TRICKS
            && decisions[trick].is_none()
            && let Some((trump, discard)) = eligible_moves_any_trick(&game.state)
        {
            assert_eq!(incumbent, trump);
            let acting = game.state.current_player;
            let discard_points = if game.trick_points == 0 {
                let mut branch = game;
                play_legal(&mut branch, discard);
                let final_game = finish_heuristic(branch, old);
                Some(team_points(&final_game.state, acting))
            } else {
                None
            };
            decisions[trick] = Some(Decision {
                acting,
                discard_points,
            });
        }
        play_legal(&mut game, incumbent);
    }
    (game, decisions)
}

fn repeated_rule(mut game: SuecaSimulatorGame, old: [bool; 4], focal: u8) -> (u8, usize) {
    let mut changed = 0;
    while !game.state.is_terminal() {
        let incumbent = policy_card(&game, old);
        let card = if game.state.current_player == focal
            && usize::from(game.state.trick_number) < TRICKS
            && game.trick_points == 0
            && let Some((trump, discard)) = eligible_moves_any_trick(&game.state)
        {
            assert_eq!(incumbent, trump);
            changed += 1;
            discard
        } else {
            incumbent
        };
        play_legal(&mut game, card);
    }
    (team_points(&game.state, focal), changed)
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
    incumbent: Arm,
    simple: Arm,
    points_delta: PairedDifferences,
    win_delta: PairedDifferences,
}

impl Comparison {
    fn add(&mut self, incumbent: u8, simple: u8) {
        self.n += 1;
        self.incumbent.add(incumbent);
        self.simple.add(simple);
        self.points_delta
            .add(f64::from(simple) - f64::from(incumbent));
        self.win_delta
            .add(f64::from(simple > TIE_POINTS) - f64::from(incumbent > TIE_POINTS));
    }

    fn print(&self, label: &str) {
        if self.n == 0 {
            println!("{label:<20} n={:>6}", self.n);
            return;
        }
        let n = self.n as f64;
        println!(
            "{label:<20} n={:>6} | points {:6.3}/{:6.3}, delta {} | strict wins {} ({:.2}%)/{} ({:.2}%), delta {} pp | ties {}/{}",
            self.n,
            self.incumbent.points as f64 / n,
            self.simple.points as f64 / n,
            self.points_delta.summary(self.n, 1.0),
            self.incumbent.wins,
            100.0 * self.incumbent.wins as f64 / n,
            self.simple.wins,
            100.0 * self.simple.wins as f64 / n,
            self.win_delta.summary(self.n, 100.0),
            self.incumbent.ties,
            self.simple.ties,
        );
    }
}

#[derive(Default)]
struct Results {
    all_eligible: [Comparison; TRICKS],
    zero_points: [Comparison; TRICKS],
    repeated: Comparison,
    changed_actions: usize,
    changed_hands: usize,
}

impl Results {
    fn add_deal(&mut self, game: SuecaSimulatorGame, old: [bool; 4], focal: u8) {
        let (baseline, decisions) = baseline_with_first_decisions(game, old);
        for (trick, decision) in decisions.into_iter().enumerate() {
            if let Some(decision) = decision {
                let incumbent = team_points(&baseline.state, decision.acting);
                let simple = decision.discard_points.unwrap_or(incumbent);
                self.all_eligible[trick].add(incumbent, simple);
                if decision.discard_points.is_some() {
                    self.zero_points[trick].add(incumbent, simple);
                }
            }
        }

        let incumbent = team_points(&baseline.state, focal);
        let (simple, changed) = repeated_rule(game, old, focal);
        if changed == 0 {
            assert_eq!(incumbent, simple);
        }
        self.repeated.add(incumbent, simple);
        self.changed_actions += changed;
        self.changed_hands += usize::from(changed > 0);
    }

    fn print(&self, label: &str) {
        println!("\n{label}");
        for trick in 0..TRICKS {
            self.all_eligible[trick].print(&format!("Trick {} eligible", trick + 1));
            self.zero_points[trick].print(&format!("Trick {} zero points", trick + 1));
        }
        self.repeated.print("Repeated, all deals");
        println!(
            "Repeated rule changed {} actions across {}/{} focal hands ({:.2}%).",
            self.changed_actions,
            self.changed_hands,
            self.repeated.n,
            100.0 * self.changed_hands as f64 / self.repeated.n as f64,
        );
    }
}

fn old_seats(focal: u8, old_focal: bool, old_partner: bool, old_opponents: bool) -> [bool; 4] {
    let mut old = [old_opponents; 4];
    old[focal as usize] = old_focal;
    old[((focal + 2) % 4) as usize] = old_partner;
    old
}

fn main() {
    let mut args = std::env::args().skip(1);
    let deals = args.next().map_or(100_000, |value| {
        value
            .parse::<usize>()
            .expect("deal count must be an integer")
    });
    let seed = args.next().map_or(188921, |value| {
        value
            .parse::<u64>()
            .expect("seed must be an unsigned integer")
    });
    assert!(
        deals > 0 && args.next().is_none(),
        "usage: phase_transfer [deals] [seed]"
    );

    let mut rng = StdRng::seed_from_u64(seed);
    let mut results: [Results; SCENARIOS.len()] = std::array::from_fn(|_| Results::default());
    for _ in 0..deals {
        let game = random_deal(&mut rng);
        let focal = rng.random_range(0..4);
        for (result, (_, old_focal, old_partner, old_opponents)) in
            results.iter_mut().zip(SCENARIOS)
        {
            let old = old_seats(focal, old_focal, old_partner, old_opponents);
            result.add_deal(game, old, focal);
        }
    }

    println!("deals={deals}, seed={seed}; same deals and random focal seat in each scenario");
    println!(
        "One-shot cohorts use the first eligible decision in each trick on the uninterrupted incumbent path."
    );
    println!(
        "Rows show incumbent/simple and simple-minus-incumbent with paired normal 95% confidence intervals."
    );
    println!(
        "Eligible rows include decisions that stay unchanged. Zero-point rows use only cases where the simple rule discards."
    );
    println!(
        "One-shot outcomes are for the decision seat's team. Repeated outcomes are for one fixed, randomly assigned focal seat per deal."
    );
    for (result, (label, _, _, _)) in results.iter().zip(SCENARIOS) {
        result.print(label);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use strategy::eligible_moves;

    #[test]
    fn early_eligibility_does_not_change_pilot_scope() {
        let mut game = SuecaSimulatorGame::new([1, (1 << 10) | (1 << 30), 1 << 2, 1 << 1], 3, 0);
        for card in [0, 1, 2] {
            play_legal(&mut game, card);
        }
        assert_eq!(eligible_moves_any_trick(&game.state), Some((30, 10)));
        assert_eq!(eligible_moves(&game.state), None);
        game.state.trick_number = 7;
        assert_eq!(eligible_moves(&game.state), Some((30, 10)));
    }

    #[test]
    fn cohorts_use_first_eligible_decision_without_changing_baseline() {
        let mut rng = StdRng::seed_from_u64(333);
        let mut eligible = 0;
        let mut unchanged = 0;
        for _ in 0..200 {
            let mut reference = random_deal(&mut rng);
            let old = [false; 4];
            let (baseline, decisions) = baseline_with_first_decisions(reference, old);
            let mut first = [None; TRICKS];
            while !reference.state.is_terminal() {
                let trick = usize::from(reference.state.trick_number);
                if trick < TRICKS
                    && eligible_moves_any_trick(&reference.state).is_some()
                    && first[trick].is_none()
                {
                    first[trick] =
                        Some((reference.state.current_player, reference.trick_points == 0));
                }
                let card = policy_card(&reference, old);
                play_legal(&mut reference, card);
            }
            assert_eq!(baseline.state, reference.state);
            assert_eq!(
                decisions.map(|entry| entry
                    .map(|decision| (decision.acting, decision.discard_points.is_some()))),
                first
            );
            eligible += first.iter().flatten().count();
            unchanged += first
                .iter()
                .flatten()
                .filter(|(_, zero_points)| !zero_points)
                .count();
        }
        assert!(eligible > unchanged && unchanged > 0);
    }

    #[test]
    fn unchanged_hands_contribute_to_unconditional_differences() {
        let mut comparison = Comparison::default();
        comparison.add(60, 61);
        comparison.add(59, 59);
        assert_eq!(comparison.incumbent.ties, 1);
        assert_eq!(comparison.simple.wins, 1);
        assert_eq!(
            comparison.points_delta.summary(comparison.n, 1.0),
            "+0.500 [-0.480, +1.480]"
        );
        assert_eq!(
            comparison.win_delta.summary(comparison.n, 100.0),
            "+50.000 [-48.000, +148.000]"
        );
    }
}
