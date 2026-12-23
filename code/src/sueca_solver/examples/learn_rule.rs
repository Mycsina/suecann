mod learned;
mod strategy;

use rand::{Rng, SeedableRng, rngs::StdRng};
use sueca_solver::simulator::SuecaSimulatorGame;

use learned::{FROZEN_RULE, Feature, Features, Node, choose, leaf, plays_trump};
use strategy::{
    PairedDifferences, TIE_POINTS, eligible_moves, play_legal, policy_card, random_deal,
    team_points,
};

const TRAINING_DEALS: usize = 300_000;
const TRAINING_SEED: u64 = 48_721;
const VALIDATION_DEALS: usize = 100_000;
const VALIDATION_SEED: u64 = 77_531;
const MAX_DEPTH: u8 = 3;
const MIN_LEAF: usize = 1_000;

#[derive(Clone, Copy)]
enum Policies {
    Current,
    Old,
    Mixed,
}

impl Policies {
    fn sample(self, rng: &mut StdRng) -> [bool; 4] {
        match self {
            Self::Current => [false; 4],
            Self::Old => [true; 4],
            Self::Mixed => std::array::from_fn(|_| rng.random()),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Current => "all-current",
            Self::Old => "all-old",
            Self::Mixed => "mixed",
        }
    }
}

struct Decision {
    game: SuecaSimulatorGame,
    old: [bool; 4],
    trump: u8,
    discard: u8,
}

impl Decision {
    fn first(mut game: SuecaSimulatorGame, old: [bool; 4]) -> Option<Self> {
        while !game.state.is_terminal() {
            if let Some((trump, discard)) = eligible_moves(&game.state) {
                return Some(Self {
                    game,
                    old,
                    trump,
                    discard,
                });
            }
            let card = policy_card(&game, old);
            play_legal(&mut game, card);
        }
        None
    }

    fn finish(&self, card: u8) -> u8 {
        let mut game = self.game;
        let seat = game.state.current_player;
        play_legal(&mut game, card);
        while !game.state.is_terminal() {
            let card = policy_card(&game, self.old);
            play_legal(&mut game, card);
        }
        team_points(&game.state, seat)
    }

    fn outcomes(&self) -> Observation {
        let trump = self.finish(self.trump);
        let discard = self.finish(self.discard);
        let incumbent_card = policy_card(&self.game, self.old);
        let incumbent = match incumbent_card {
            card if card == self.trump => trump,
            card if card == self.discard => discard,
            card => self.finish(card),
        };
        Observation {
            features: Features::from_game(&self.game, self.trump, self.discard),
            trump,
            discard,
            incumbent,
            old: self.old,
        }
    }
}

struct Observation {
    features: Features,
    trump: u8,
    discard: u8,
    incumbent: u8,
    old: [bool; 4],
}

impl Observation {
    fn win_lift(&self) -> i32 {
        i32::from(self.trump > TIE_POINTS) - i32::from(self.discard > TIE_POINTS)
    }
}

fn fit(observations: &[&Observation], depth: u8, min_leaf: usize, nodes: &mut Vec<Node>) {
    let total_lift: i32 = observations.iter().map(|row| row.win_lift()).sum();
    let index = nodes.len();
    nodes.push(Node::Leaf(total_lift > 0));
    if depth == 0 || observations.len() < 2 * min_leaf {
        return;
    }

    // Score each split by the strict wins gained over always discarding.
    // The feature order and lower threshold break ties deterministically.
    let mut best_score = total_lift.max(0);
    let mut best_split = None;
    for feature in Feature::ALL {
        let mut counts = [0; 121];
        let mut lifts = [0; 121];
        for row in observations {
            let value = row.features.get(feature) as usize;
            counts[value] += 1;
            lifts[value] += row.win_lift();
        }
        let mut below_count = 0;
        let mut below_lift: i32 = 0;
        for threshold in 0..counts.len() {
            if counts[threshold] == 0 {
                continue;
            }
            below_count += counts[threshold];
            below_lift += lifts[threshold];
            if below_count < min_leaf || observations.len() - below_count < min_leaf {
                continue;
            }
            let score = below_lift.max(0) + (total_lift - below_lift).max(0);
            if score > best_score {
                best_score = score;
                best_split = Some((feature, threshold as u8));
            }
        }
    }
    if let Some((feature, threshold)) = best_split {
        let (below, above): (Vec<_>, Vec<_>) = observations
            .iter()
            .copied()
            .partition(|row| row.features.get(feature) <= threshold);
        fit(&below, depth - 1, min_leaf, nodes);
        nodes[index] = Node::Split {
            feature,
            threshold,
            above: nodes.len(),
        };
        fit(&above, depth - 1, min_leaf, nodes);
    }
}

fn sample(deals: usize, seed: u64, policies: Policies, mut observe: impl FnMut(Decision)) {
    let mut deal_rng = StdRng::seed_from_u64(seed);
    let mut policy_rng = StdRng::seed_from_u64(seed ^ (1 << 63));
    for _ in 0..deals {
        let deal = random_deal(&mut deal_rng);
        let old = policies.sample(&mut policy_rng);
        if let Some(decision) = Decision::first(deal, old) {
            observe(decision);
        }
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

    fn print(&self, label: &str, n: usize) {
        println!(
            "  {label:<12} mean points {:.3}, strict wins {} ({:.3}%), ties {}",
            self.points as f64 / n as f64,
            self.wins,
            100.0 * self.wins as f64 / n as f64,
            self.ties
        );
    }
}

#[derive(Default)]
struct Comparison {
    baseline: Arm,
    point_diff: PairedDifferences,
    win_diff: PairedDifferences,
    equal_points: usize,
}

impl Comparison {
    fn add(&mut self, rule: u8, baseline: u8) {
        self.baseline.add(baseline);
        self.point_diff.add(f64::from(rule) - f64::from(baseline));
        self.win_diff
            .add(f64::from(rule > TIE_POINTS) - f64::from(baseline > TIE_POINTS));
        self.equal_points += usize::from(rule == baseline);
    }

    fn print(&self, subject: &str, label: &str, n: usize) {
        self.baseline.print(label, n);
        println!(
            "    {subject} minus {label}: points {}, strict wins {} pp, equal points {}",
            self.point_diff.summary(n, 1.0),
            self.win_diff.summary(n, 100.0),
            self.equal_points,
        );
    }
}

#[derive(Default)]
struct Report {
    n: usize,
    rule_trumps: usize,
    rule: Arm,
    incumbent: Comparison,
    trump: Comparison,
    discard: Comparison,
}

impl Report {
    fn add(&mut self, row: &Observation, rule_trumps: bool) {
        self.n += 1;
        self.rule_trumps += usize::from(rule_trumps);
        let rule = if rule_trumps { row.trump } else { row.discard };
        self.rule.add(rule);
        self.incumbent.add(rule, row.incumbent);
        self.trump.add(rule, row.trump);
        self.discard.add(rule, row.discard);
    }

    fn print(&self, deals: usize) {
        println!(
            "  eligible {} ({:.3}%), rule plays trump {} times",
            self.n,
            100.0 * self.n as f64 / deals as f64,
            self.rule_trumps,
        );
        if self.n > 0 {
            self.rule.print("rule", self.n);
            self.incumbent.print("rule", "incumbent", self.n);
            self.trump.print("rule", "always trump", self.n);
            self.discard.print("rule", "discard", self.n);
        }
    }
}

fn train(deals: usize, seed: u64, check: bool) {
    let mut rows = Vec::new();
    sample(deals, seed, Policies::Mixed, |decision| {
        rows.push(decision.outcomes());
    });
    let mut nodes = Vec::new();
    let rows_ref: Vec<_> = rows.iter().collect();
    fit(&rows_ref, MAX_DEPTH, MIN_LEAF, &mut nodes);
    println!("Training deals={deals}, seed={seed}, max depth={MAX_DEPTH}, min leaf={MIN_LEAF}");
    println!("Tree node 0 is the root. A split goes to the next node at or below its threshold.");
    let mut support = vec![0; nodes.len()];
    let mut wins = vec![0; nodes.len()];
    let mut profiles = [0; 16];
    let mut report = Report::default();
    for row in &rows {
        let terminal = leaf(&nodes, &row.features);
        support[terminal] += 1;
        wins[terminal] += row.win_lift();
        let mut profile = 0;
        for (seat, old) in row.old.iter().enumerate() {
            profile |= usize::from(*old) << seat;
        }
        profiles[profile] += 1;
        report.add(row, plays_trump(&nodes, &row.features));
    }
    for (index, node) in nodes.iter().enumerate() {
        println!("  {index} {node:?}");
        if let Node::Leaf(_) = node {
            println!(
                "    n={}, trump minus discard strict wins={:+}",
                support[index], wins[index]
            );
        }
    }
    println!("Eligible by old-policy seat mask (0 through 15): {profiles:?}");
    report.print(deals);
    if check {
        assert_eq!(nodes, FROZEN_RULE, "refit differs from the frozen rule");
        println!("Refit matches the frozen rule.");
    }
}

#[derive(Default)]
struct LeafReport {
    n: usize,
    trump: Arm,
    comparison: Comparison,
}

impl LeafReport {
    fn add(&mut self, row: &Observation) {
        self.n += 1;
        self.trump.add(row.trump);
        self.comparison.add(row.trump, row.discard);
    }

    fn print(&self, index: usize, trumps: bool) {
        let rule_action = if trumps { "trump" } else { "discard" };
        println!(
            "  leaf {index}: rule plays {rule_action}, eligible {}",
            self.n
        );
        if self.n > 0 {
            self.trump.print("trump", self.n);
            self.comparison.print("trump", "discard", self.n);
        }
    }
}

fn validate(deals: usize, seed: u64) {
    println!("Single-intervention validation, deals={deals} per policy mix, seed={seed}");
    println!("The trick-points rule plays trump iff the current trick has points.");
    for policies in [Policies::Current, Policies::Old, Policies::Mixed] {
        println!("{}", policies.label());
        let mut report = Report::default();
        let mut stump = Comparison::default();
        let mut leaves: Vec<_> = (0..FROZEN_RULE.len())
            .map(|_| LeafReport::default())
            .collect();
        sample(deals, seed, policies, |decision| {
            let rule = choose(&decision.game, decision.trump, decision.discard);
            let row = decision.outcomes();
            let rule_trumps = rule == decision.trump;
            let rule_points = if rule_trumps { row.trump } else { row.discard };
            let stump_points = if decision.game.trick_points > 0 {
                row.trump
            } else {
                row.discard
            };
            report.add(&row, rule_trumps);
            stump.add(rule_points, stump_points);
            leaves[leaf(FROZEN_RULE, &row.features)].add(&row);
        });
        report.print(deals);
        if report.n > 0 {
            stump.print("rule", "trick-points rule", report.n);
        }
        for (index, node) in FROZEN_RULE.iter().enumerate() {
            if let Node::Leaf(trumps) = node {
                leaves[index].print(index, *trumps);
            }
        }
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let usage = "usage: learn_rule [train [deals] [seed] | check | validate [deals] [seed]]";
    let mode = args.next().unwrap_or_else(|| "train".to_owned());
    let (default_deals, default_seed) = match mode.as_str() {
        "train" | "check" => (TRAINING_DEALS, TRAINING_SEED),
        "validate" => (VALIDATION_DEALS, VALIDATION_SEED),
        _ => panic!("{usage}"),
    };
    if mode == "check" {
        assert!(args.next().is_none(), "{usage}");
        train(default_deals, default_seed, true);
    } else {
        let deals = args.next().map_or(default_deals, |value| {
            value
                .parse()
                .expect("deal count must be a positive integer")
        });
        let seed = args.next().map_or(default_seed, |value| {
            value.parse().expect("seed must be an unsigned integer")
        });
        assert!(deals > 0 && args.next().is_none(), "{usage}");
        if mode == "train" {
            train(deals, seed, false);
        } else {
            assert_ne!(seed, TRAINING_SEED, "validation needs a fresh deal seed");
            validate(deals, seed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sueca_solver::engine::CARD_POINTS;

    #[test]
    fn observable_features_are_invariant_to_hidden_allocations() {
        let mut decisions = 0;
        sample(100, 42, Policies::Mixed, |decision| {
            decisions += 1;
            let Decision {
                game,
                trump,
                discard,
                ..
            } = decision;
            let mut redistributed = game;
            let seat = game.state.current_player as usize;
            redistributed
                .state
                .hands
                .swap((seat + 1) % 4, (seat + 3) % 4);
            let original = Features::from_game(&game, trump, discard);
            let new = Features::from_game(&redistributed, trump, discard);
            for feature in Feature::ALL {
                assert_eq!(original.get(feature), new.get(feature), "{feature:?}");
            }
            assert_eq!(
                choose(&game, trump, discard),
                choose(&redistributed, trump, discard)
            );
        });
        assert!(decisions > 0);
    }

    #[test]
    fn decisions_match_first_continuation_and_public_card_count() {
        let mut rng = StdRng::seed_from_u64(42);
        let mut eligible = 0;
        for _ in 0..100 {
            let deal = random_deal(&mut rng);
            let old = Policies::Mixed.sample(&mut rng);
            let mut game = deal;
            let mut played = 0;
            while !game.state.is_terminal() {
                if let Some((trump, discard)) = eligible_moves(&game.state) {
                    eligible += 1;
                    let decision = Decision::first(deal, old).unwrap();
                    assert_eq!(decision.game.state, game.state);
                    assert_eq!((decision.trump, decision.discard), (trump, discard));
                    let features = Features::from_game(&game, trump, discard);
                    let seat = game.state.current_player as usize;
                    let trump_mask = 0x3ff << (10 * game.state.trump);
                    let outside_own_hand = trump_mask & !played & !game.state.hands[seat];
                    assert_eq!(
                        features.get(Feature::OutstandingTrumps),
                        outside_own_hand.count_ones() as u8
                    );
                    assert_eq!(
                        features.get(Feature::TrickPoints),
                        game.current_trick[..game.current_trick_len]
                            .iter()
                            .map(|&card| CARD_POINTS[card as usize])
                            .sum::<u8>()
                    );
                    let incumbent = decision.outcomes().incumbent;
                    while !game.state.is_terminal() {
                        let card = policy_card(&game, old);
                        play_legal(&mut game, card);
                    }
                    assert_eq!(incumbent, team_points(&game.state, seat as u8));
                    break;
                }
                let card = policy_card(&game, old);
                played |= 1_u64 << card;
                play_legal(&mut game, card);
            }
        }
        assert!(eligible > 0);
    }

    #[test]
    fn later_voids_follow_counterclockwise_order() {
        let mut game = SuecaSimulatorGame::new([1 << 30, 0, 0, 0], 3, 0);
        game.state.current_trick_best_card = 8;
        game.state.set_led_suit(0);
        game.state.cards_played_in_trick = 2;
        game.voids[1] = 1;
        assert_eq!(
            Features::from_game(&game, 30, 10).get(Feature::LaterLedSuitVoids),
            0
        );
        game.voids[3] = 1;
        assert_eq!(
            Features::from_game(&game, 30, 10).get(Feature::LaterLedSuitVoids),
            1
        );
    }

    #[test]
    fn fitting_uses_strict_wins_and_respects_support() {
        let rows: Vec<_> = (0..3)
            .flat_map(|group| {
                (0..2).map(move |_| {
                    let mut game = SuecaSimulatorGame::new([1 << 30, 0, 0, 0], 3, 0);
                    game.state.cards_played_in_trick = 3;
                    game.state.current_trick_best_card = 8;
                    game.trick_points = group;
                    let (trump, discard) = match group {
                        0 => (60, 61),
                        1 => (59, 60),
                        _ => (61, 60),
                    };
                    Observation {
                        features: Features::from_game(&game, 30, 0),
                        trump,
                        discard,
                        incumbent: trump,
                        old: [false; 4],
                    }
                })
            })
            .collect();
        let refs: Vec<_> = rows.iter().collect();
        let mut nodes = Vec::new();
        fit(&refs, 3, 2, &mut nodes);
        assert_eq!(
            nodes,
            [
                Node::Split {
                    feature: Feature::TrickPoints,
                    threshold: 0,
                    above: 2
                },
                Node::Leaf(false),
                Node::Leaf(true),
            ]
        );
        nodes.clear();
        fit(&refs, 3, 3, &mut nodes);
        assert_eq!(nodes, [Node::Leaf(false)]);
        nodes.clear();
        fit(&refs, 0, 2, &mut nodes);
        assert_eq!(nodes, [Node::Leaf(false)]);
    }
}
