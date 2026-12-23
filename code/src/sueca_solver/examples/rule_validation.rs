mod learned;
mod strategy;

use rand::{SeedableRng, rngs::StdRng};
use strategy::{
    PairedDifferences, TIE_POINTS, eligible_moves, play_legal, policy_card, random_deal,
    team_points,
};
use sueca_solver::simulator::SuecaSimulatorGame;

const SEATS: u8 = 4;

#[derive(Clone, Copy)]
enum Background {
    Incumbent,
    LearnedOpponents,
    LearnedEveryoneElse,
}

#[derive(Clone, Copy)]
struct Scenario {
    label: &'static str,
    old_focal: bool,
    old_partner: bool,
    old_opponents: bool,
    team_rule: bool,
    background: Background,
}

const SCENARIOS: [Scenario; 7] = [
    Scenario {
        label: "All current, rule on focal seat",
        old_focal: false,
        old_partner: false,
        old_opponents: false,
        team_rule: false,
        background: Background::Incumbent,
    },
    Scenario {
        label: "All old, rule on focal seat",
        old_focal: true,
        old_partner: true,
        old_opponents: true,
        team_rule: false,
        background: Background::Incumbent,
    },
    Scenario {
        label: "Current focal and partner, old opponents, rule on focal seat",
        old_focal: false,
        old_partner: false,
        old_opponents: true,
        team_rule: false,
        background: Background::Incumbent,
    },
    Scenario {
        label: "Current focal and opponents, old partner, rule on focal seat",
        old_focal: false,
        old_partner: true,
        old_opponents: false,
        team_rule: false,
        background: Background::Incumbent,
    },
    Scenario {
        label: "All current, rule on both focal teammates",
        old_focal: false,
        old_partner: false,
        old_opponents: false,
        team_rule: true,
        background: Background::Incumbent,
    },
    Scenario {
        label: "Current partner, learned opponents, rule on focal seat",
        old_focal: false,
        old_partner: false,
        old_opponents: false,
        team_rule: false,
        background: Background::LearnedOpponents,
    },
    Scenario {
        label: "Learned partner and opponents, rule on focal seat",
        old_focal: false,
        old_partner: false,
        old_opponents: false,
        team_rule: false,
        background: Background::LearnedEveryoneElse,
    },
];

impl Scenario {
    fn old_seats(self, focal: u8) -> [bool; SEATS as usize] {
        let mut old = [self.old_opponents; SEATS as usize];
        old[focal as usize] = self.old_focal;
        old[((focal + 2) % SEATS) as usize] = self.old_partner;
        old
    }

    fn applies_rule(self, focal: u8, acting: u8) -> bool {
        acting == focal || (self.team_rule && acting % 2 == focal % 2)
    }

    fn seat_policy(self, focal: u8, acting: u8, tested: Policy) -> Policy {
        if self.applies_rule(focal, acting) {
            return tested;
        }
        match self.background {
            Background::Incumbent => Policy::Incumbent,
            Background::LearnedOpponents if acting % 2 == focal % 2 => Policy::Incumbent,
            Background::LearnedOpponents | Background::LearnedEveryoneElse => Policy::Learned,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Policy {
    Incumbent,
    Learned,
    AlwaysTrump,
    TrumpWithPoints,
}

const POLICIES: [Policy; 4] = [
    Policy::Incumbent,
    Policy::Learned,
    Policy::AlwaysTrump,
    Policy::TrumpWithPoints,
];

#[derive(Default)]
struct HandResult {
    points: u8,
    eligible: usize,
    changed: usize,
}

fn simulate(
    mut game: SuecaSimulatorGame,
    scenario: Scenario,
    focal: u8,
    policy: Policy,
) -> HandResult {
    let old = scenario.old_seats(focal);
    let mut result = HandResult::default();
    while !game.state.is_terminal() {
        let incumbent_card = policy_card(&game, old);
        let acting = game.state.current_player;
        let tested_seat = scenario.applies_rule(focal, acting);
        let seat_policy = scenario.seat_policy(focal, acting, policy);
        let card = if (tested_seat || seat_policy == Policy::Learned)
            && let Some((trump, discard)) = eligible_moves(&game.state)
        {
            let card = match seat_policy {
                Policy::Incumbent => incumbent_card,
                Policy::Learned => {
                    let card = learned::choose(&game, trump, discard);
                    assert!(card == trump || card == discard);
                    card
                }
                Policy::AlwaysTrump => trump,
                Policy::TrumpWithPoints => {
                    if game.trick_points > 0 {
                        trump
                    } else {
                        discard
                    }
                }
            };
            if tested_seat {
                result.eligible += 1;
                result.changed += usize::from(card != incumbent_card);
            }
            card
        } else {
            incumbent_card
        };
        play_legal(&mut game, card);
    }
    result.points = team_points(&game.state, focal);
    result
}

#[derive(Default)]
struct ArmTotals {
    points: u64,
    wins: usize,
    ties: usize,
    eligible: usize,
    changed: usize,
    hands_with_change: usize,
}

impl ArmTotals {
    fn add(&mut self, result: &HandResult) {
        self.points += u64::from(result.points);
        self.wins += usize::from(result.points > TIE_POINTS);
        self.ties += usize::from(result.points == TIE_POINTS);
        self.eligible += result.eligible;
        self.changed += result.changed;
        self.hands_with_change += usize::from(result.changed > 0);
    }

    fn print(&self, label: &str, hands: usize) {
        let n = hands as f64;
        println!(
            "  {label:<12} mean points {:6.3}, strict wins {} ({:.2}%), ties {} ({:.2}%), changed actions {}/{} eligible, hands with changes {}",
            self.points as f64 / n,
            self.wins,
            100.0 * self.wins as f64 / n,
            self.ties,
            100.0 * self.ties as f64 / n,
            self.changed,
            self.eligible,
            self.hands_with_change,
        );
    }
}

#[derive(Default)]
struct PairedOutcome {
    points: PairedDifferences,
    wins: PairedDifferences,
}

#[derive(Default)]
struct ScenarioTotals {
    arms: [ArmTotals; POLICIES.len()],
    contrasts: [PairedOutcome; CONTRASTS.len()],
}

const CONTRASTS: [(Policy, Policy, &str); 5] = [
    (
        Policy::Learned,
        Policy::Incumbent,
        "Learned minus incumbent",
    ),
    (
        Policy::AlwaysTrump,
        Policy::Incumbent,
        "Always trump minus incumbent",
    ),
    (
        Policy::Learned,
        Policy::AlwaysTrump,
        "Learned minus always trump",
    ),
    (
        Policy::TrumpWithPoints,
        Policy::Incumbent,
        "Trump with points minus incumbent",
    ),
    (
        Policy::Learned,
        Policy::TrumpWithPoints,
        "Learned minus trump with points",
    ),
];

impl ScenarioTotals {
    fn add_deal(&mut self, results: &[[HandResult; POLICIES.len()]; SEATS as usize]) {
        let mut points = [0.0; POLICIES.len()];
        let mut wins = [0.0; POLICIES.len()];
        for seat_results in results {
            for (arm, result) in seat_results.iter().enumerate() {
                self.arms[arm].add(result);
                points[arm] += f64::from(result.points);
                wins[arm] += f64::from(result.points > TIE_POINTS);
            }
        }
        // Seats share the same deal. Each observation for the CI is a deal mean.
        for ((left, right, _), total) in CONTRASTS.into_iter().zip(&mut self.contrasts) {
            total
                .points
                .add((points[left as usize] - points[right as usize]) / f64::from(SEATS));
            total
                .wins
                .add((wins[left as usize] - wins[right as usize]) / f64::from(SEATS));
        }
    }

    fn print(&self, scenario: Scenario, deals: usize) {
        let hands = deals * usize::from(SEATS);
        println!("{} (deals={deals}, focal hands={hands})", scenario.label);
        for (total, label) in
            self.arms
                .iter()
                .zip(["incumbent", "learned", "always trump", "trump with points"])
        {
            total.print(label, hands);
        }
        let always_trump_matches_incumbent = self.arms[Policy::AlwaysTrump as usize].changed == 0;
        if always_trump_matches_incumbent {
            println!(
                "  Always trump matched the incumbent on every eligible action at tested seats."
            );
        }
        for ((left, right, label), total) in CONTRASTS.into_iter().zip(&self.contrasts) {
            if always_trump_matches_incumbent
                && (left == Policy::AlwaysTrump || right == Policy::AlwaysTrump)
            {
                continue;
            }
            println!(
                "  {label}: points {}, strict wins {} percentage points",
                total.points.summary(deals, 1.0),
                total.wins.summary(deals, 100.0),
            );
        }
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let deals = args.next().map_or(100_000, |value| {
        value
            .parse::<usize>()
            .expect("deal count must be an integer")
    });
    let seed = args.next().map_or(991773, |value| {
        value
            .parse::<u64>()
            .expect("seed must be an unsigned integer")
    });
    assert!(
        deals > 0 && args.next().is_none(),
        "usage: rule_validation [deals] [seed]"
    );

    let mut rng = StdRng::seed_from_u64(seed);
    let mut totals: [ScenarioTotals; SCENARIOS.len()] =
        std::array::from_fn(|_| ScenarioTotals::default());
    for _ in 0..deals {
        let game = random_deal(&mut rng);
        for (total, scenario) in totals.iter_mut().zip(SCENARIOS) {
            let results = std::array::from_fn(|focal| {
                POLICIES.map(|policy| simulate(game, scenario, focal as u8, policy))
            });
            total.add_deal(&results);
        }
    }

    println!("deals={deals}, seed={seed}, each deal played in all four focal seats");
    println!(
        "Changes count tested seats only and compare applied cards to the incumbent in the same state."
    );
    println!(
        "Differences include all deals and use paired normal 95% confidence intervals clustered by deal."
    );
    for (total, scenario) in totals.iter().zip(SCENARIOS) {
        total.print(scenario, deals);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn baseline_assignments_follow_focal_partnership() {
        assert_eq!(SCENARIOS[2].old_seats(1), [true, false, true, false]);
        assert_eq!(SCENARIOS[3].old_seats(3), [false, true, false, false]);
        assert!(!SCENARIOS[0].applies_rule(1, 3));
        assert!(SCENARIOS[4].applies_rule(1, 3));
        assert!(!SCENARIOS[4].applies_rule(1, 2));
    }

    #[test]
    fn background_adoption_stays_fixed_across_focal_policies() {
        for policy in POLICIES {
            let assignments = |scenario: Scenario| {
                std::array::from_fn::<_, 4, _>(|seat| scenario.seat_policy(1, seat as u8, policy))
            };
            assert_eq!(
                assignments(SCENARIOS[5]),
                [Policy::Learned, policy, Policy::Learned, Policy::Incumbent]
            );
            assert_eq!(
                assignments(SCENARIOS[6]),
                [Policy::Learned, policy, Policy::Learned, Policy::Learned]
            );
        }
    }

    #[test]
    fn confidence_interval_treats_the_deal_as_one_observation() {
        fn deal(learned_points: u8) -> [[HandResult; POLICIES.len()]; SEATS as usize] {
            std::array::from_fn(|_| {
                [60, learned_points, 60, 60].map(|points| HandResult {
                    points,
                    ..HandResult::default()
                })
            })
        }
        let mut totals = ScenarioTotals::default();
        totals.add_deal(&deal(61));
        totals.add_deal(&deal(59));
        assert_eq!(totals.arms[0].ties, 8);
        assert_eq!(totals.arms[1].wins, 4);
        assert_eq!(
            totals.contrasts[0].points.summary(2, 1.0),
            "+0.000 [-1.960, +1.960]"
        );
        assert_eq!(
            totals.contrasts[0].wins.summary(2, 100.0),
            "+50.000 [-48.000, +148.000]"
        );
    }

    #[test]
    fn both_teammates_rule_uses_identical_policies_for_partner_rotations() {
        let mut rng = StdRng::seed_from_u64(333);
        let scenario = SCENARIOS[4];
        for _ in 0..50 {
            let game = random_deal(&mut rng);
            for policy in POLICIES {
                for focal in 0..2 {
                    let result = simulate(game, scenario, focal, policy);
                    let partner = simulate(game, scenario, focal + 2, policy);
                    assert_eq!(result.points, partner.points);
                    assert_eq!(result.eligible, partner.eligible);
                    assert_eq!(result.changed, partner.changed);
                }
            }
        }
    }

    #[test]
    fn always_trump_matches_both_incumbents_on_eligible_decisions() {
        let mut rng = StdRng::seed_from_u64(333);
        let mut eligible = 0;
        for _ in 0..50 {
            let game = random_deal(&mut rng);
            for scenario in SCENARIOS {
                for focal in 0..SEATS {
                    let incumbent = simulate(game, scenario, focal, Policy::Incumbent);
                    let always_trump = simulate(game, scenario, focal, Policy::AlwaysTrump);
                    assert_eq!(incumbent.points, always_trump.points);
                    assert_eq!(incumbent.eligible, always_trump.eligible);
                    assert_eq!(always_trump.changed, 0);
                    eligible += always_trump.eligible;
                }
            }
        }
        assert!(eligible > 0);
    }
}
