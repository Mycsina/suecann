#[allow(dead_code)]
mod learned;
#[allow(dead_code)]
mod strategy;

use rand::{Rng, SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use strategy::{
    PairedDifferences, TIE_POINTS, eligible_moves_any_trick, play_legal, random_deal, team_points,
};
use sueca_solver::engine::{CARD_POINTS, CARD_RANK, CARD_SUIT};
use sueca_solver::heuristic::select_card_heuristic;
use sueca_solver::pimc::{
    PimcObjective, net_match_points, select_best_move, solve_pimc_rollout_stats_serial,
};
use sueca_solver::simulator::SuecaSimulatorGame;

const DECK: u64 = (1 << 40) - 1;
const FEATURE_COUNT: usize = 15;
const FEATURE_NAMES: [&str; FEATURE_COUNT] = [
    "trick_number",
    "order_in_trick",
    "trick_points",
    "own_team_score",
    "opp_team_score",
    "own_trumps",
    "outstanding_trumps",
    "winning_trump_rank",
    "winning_trump_points",
    "discard_points",
    "trick_already_trumped",
    "later_known_voids_led",
    "later_opp_known_void_led",
    "discard_creates_void",
    "discard_is_master",
];

fn pimc_late_strict_win_card(game: &SuecaSimulatorGame, worlds: usize, seed: u64) -> u8 {
    let legal = game.state.legal_moves();
    if legal.count_ones() == 1 {
        return legal.trailing_zeros() as u8;
    }
    let objective = if game.state.trick_number < 5 {
        PimcObjective::CardPoints
    } else {
        PimcObjective::StrictWin
    };
    let stats = solve_pimc_rollout_stats_serial(game, worlds, seed);
    select_best_move(&stats, objective).expect("non-terminal state has at least one legal move")
}

fn finish_pimc(
    mut game: SuecaSimulatorGame,
    first_card: u8,
    worlds: usize,
    seed: u64,
) -> u8 {
    let seat = game.state.current_player;
    play_legal(&mut game, first_card);
    let mut step = 0u64;
    while !game.state.is_terminal() {
        let step_seed = seed.wrapping_add(step.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let card = pimc_late_strict_win_card(&game, worlds, step_seed);
        play_legal(&mut game, card);
        step += 1;
    }
    team_points(&game.state, seat)
}

fn finish_heuristic(mut game: SuecaSimulatorGame, first_card: u8) -> u8 {
    let seat = game.state.current_player;
    play_legal(&mut game, first_card);
    while !game.state.is_terminal() {
        let card = select_card_heuristic(&game, game.state.current_player);
        play_legal(&mut game, card);
    }
    team_points(&game.state, seat)
}

fn extract_features(game: &SuecaSimulatorGame, trump: u8, discard: u8) -> [i16; FEATURE_COUNT] {
    let seat = game.state.current_player;
    let hand = game.state.hands[usize::from(seat)];
    let trump_suit = game.state.trump;
    let trump_mask = 0x3FFu64 << (10 * trump_suit);
    let led_suit = game.state.led_suit;
    let led_bit = 1u8 << led_suit;

    let own_score = if seat % 2 == 0 {
        game.state.team_02_score
    } else {
        game.state.team_13_score
    };
    let opp_score = if seat % 2 == 0 {
        game.state.team_13_score
    } else {
        game.state.team_02_score
    };

    let all_hands =
        game.state.hands[0] | game.state.hands[1] | game.state.hands[2] | game.state.hands[3];
    let own_trumps = (hand & trump_mask).count_ones() as i16;
    let outstanding_trumps = ((all_hands & !hand) & trump_mask).count_ones() as i16;

    // Count players still to act in this trick (counterclockwise: (seat + 3) % 4, etc.).
    let remaining_in_trick = 3 - game.current_trick_len;
    let mut later_voids = 0i16;
    let mut later_opp_void = 0i16;
    let mut cursor = (seat + 3) % 4;
    for _ in 0..remaining_in_trick {
        if game.voids[usize::from(cursor)] & led_bit != 0 {
            later_voids += 1;
            if cursor % 2 != seat % 2 {
                later_opp_void = 1;
            }
        }
        cursor = (cursor + 3) % 4;
    }

    let discard_suit = CARD_SUIT[usize::from(discard)];
    let discard_suit_mask = 0x3FFu64 << (10 * discard_suit);
    let discard_creates_void = i16::from((hand & discard_suit_mask).count_ones() == 1);

    // Master check: is discard the highest unplayed card in its suit?
    let mut played_mask = DECK & !all_hands;
    for &c in &game.current_trick[..game.current_trick_len] {
        played_mask |= 1u64 << c;
    }
    let unplayed_in_suit = (DECK & !played_mask) & discard_suit_mask;
    let discard_is_master = if unplayed_in_suit == 0 {
        0
    } else {
        let highest = 63 - unplayed_in_suit.leading_zeros() as u8;
        i16::from(highest == discard)
    };

    let trick_already_trumped =
        i16::from(CARD_SUIT[usize::from(game.state.current_trick_best_card)] == trump_suit);

    [
        i16::from(game.state.trick_number) + 1,
        game.current_trick_len as i16 + 1,
        i16::from(game.trick_points),
        i16::from(own_score),
        i16::from(opp_score),
        own_trumps,
        outstanding_trumps,
        i16::from(CARD_RANK[usize::from(trump)]),
        i16::from(CARD_POINTS[usize::from(trump)]),
        i16::from(CARD_POINTS[usize::from(discard)]),
        trick_already_trumped,
        later_voids,
        later_opp_void,
        discard_creates_void,
        discard_is_master,
    ]
}

#[derive(Clone)]
struct Sample {
    features: [i16; FEATURE_COUNT],
    pimc_trump_pts: u8,
    pimc_discard_pts: u8,
    heur_trump_pts: u8,
    heur_discard_pts: u8,
    pimc_chose_trump: bool,
    pimc_chose_other: bool,
    frozen_tree_trump: bool,
}

impl Sample {
    fn delta_points(&self, use_pimc: bool) -> f64 {
        let (t, d) = if use_pimc {
            (self.pimc_trump_pts, self.pimc_discard_pts)
        } else {
            (self.heur_trump_pts, self.heur_discard_pts)
        };
        f64::from(t) - f64::from(d)
    }

    fn delta_win(&self, use_pimc: bool) -> f64 {
        let (t, d) = if use_pimc {
            (self.pimc_trump_pts, self.pimc_discard_pts)
        } else {
            (self.heur_trump_pts, self.heur_discard_pts)
        };
        f64::from(t > TIE_POINTS) - f64::from(d > TIE_POINTS)
    }

    fn delta_match_pts(&self, use_pimc: bool) -> f64 {
        let (t, d) = if use_pimc {
            (self.pimc_trump_pts, self.pimc_discard_pts)
        } else {
            (self.heur_trump_pts, self.heur_discard_pts)
        };
        f64::from(net_match_points(t)) - f64::from(net_match_points(d))
    }

    fn value(&self, obj: RuleObjective, trump: bool, use_pimc: bool) -> f64 {
        let pts = match (use_pimc, trump) {
            (true, true) => self.pimc_trump_pts,
            (true, false) => self.pimc_discard_pts,
            (false, true) => self.heur_trump_pts,
            (false, false) => self.heur_discard_pts,
        };
        match obj {
            RuleObjective::CardPoints => f64::from(pts),
            RuleObjective::StrictWin => f64::from(pts > TIE_POINTS),
            RuleObjective::NetMatchPoints => f64::from(net_match_points(pts)),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RuleObjective {
    CardPoints,
    StrictWin,
    NetMatchPoints,
}

impl RuleObjective {
    fn name(self) -> &'static str {
        match self {
            Self::CardPoints => "CardPoints",
            Self::StrictWin => "StrictWin",
            Self::NetMatchPoints => "NetMatchPoints",
        }
    }

    fn delta(self, s: &Sample, use_pimc: bool) -> f64 {
        match self {
            Self::CardPoints => s.delta_points(use_pimc),
            Self::StrictWin => s.delta_win(use_pimc),
            Self::NetMatchPoints => s.delta_match_pts(use_pimc),
        }
    }
}

fn sample_deal(deal_seed: u64, worlds: usize) -> Option<Sample> {
    let mut rng = StdRng::seed_from_u64(deal_seed);
    let mut game = random_deal(&mut rng);
    let mut candidates: Vec<(SuecaSimulatorGame, u8, u8, u8)> = Vec::new();
    let mut step = 0u64;
    while !game.state.is_terminal() {
        let step_seed = deal_seed.wrapping_add(step.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let chosen = pimc_late_strict_win_card(&game, worlds, step_seed);
        if game.state.trick_number < 9
            && let Some((trump, discard)) = eligible_moves_any_trick(&game.state)
        {
            candidates.push((game, trump, discard, chosen));
        }
        play_legal(&mut game, chosen);
        step += 1;
    }
    if candidates.is_empty() {
        return None;
    }
    let pick = rng.random_range(0..candidates.len());
    let (state, trump, discard, chosen) = candidates[pick];
    let branch_seed = rng.random::<u64>();
    let pimc_trump_pts = finish_pimc(state, trump, worlds, branch_seed);
    let pimc_discard_pts = finish_pimc(state, discard, worlds, branch_seed);
    let heur_trump_pts = finish_heuristic(state, trump);
    let heur_discard_pts = finish_heuristic(state, discard);
    let features = extract_features(&state, trump, discard);
    let frozen_tree_trump = if state.state.trick_number >= 7 {
        learned::choose(&state, trump, discard) == trump
    } else {
        true
    };
    let pimc_chose_trump = CARD_SUIT[usize::from(chosen)] == state.state.trump;
    let pimc_chose_other = chosen != trump && chosen != discard;

    Some(Sample {
        features,
        pimc_trump_pts,
        pimc_discard_pts,
        heur_trump_pts,
        heur_discard_pts,
        pimc_chose_trump,
        pimc_chose_other,
        frozen_tree_trump,
    })
}

fn collect_dataset(n_deals: usize, worlds: usize, seed: u64) -> Vec<Sample> {
    (0..n_deals)
        .into_par_iter()
        .filter_map(|idx| {
            let deal_seed = seed.wrapping_add((idx as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
            sample_deal(deal_seed, worlds)
        })
        .collect()
}

#[derive(Clone, Debug)]
enum Tree {
    Leaf {
        play_trump: bool,
        support: usize,
        mean_delta: f64,
    },
    Split {
        feature: usize,
        threshold: i16,
        left: Box<Tree>,  // feature <= threshold
        right: Box<Tree>, // feature > threshold
    },
}

impl Tree {
    fn predict(&self, features: &[i16; FEATURE_COUNT]) -> bool {
        match self {
            Self::Leaf { play_trump, .. } => *play_trump,
            Self::Split {
                feature,
                threshold,
                left,
                right,
            } => {
                if features[*feature] <= *threshold {
                    left.predict(features)
                } else {
                    right.predict(features)
                }
            }
        }
    }

    fn internal_nodes(&self) -> usize {
        match self {
            Self::Leaf { .. } => 0,
            Self::Split { left, right, .. } => 1 + left.internal_nodes() + right.internal_nodes(),
        }
    }

    fn format_lines(&self, indent: usize, out: &mut Vec<String>) {
        let pad = " ".repeat(indent);
        match self {
            Self::Leaf {
                play_trump,
                support,
                mean_delta,
            } => {
                let action = if *play_trump { "TRUMP" } else { "DISCARD" };
                out.push(format!(
                    "{pad}-> {action} (n={support}, train delta={mean_delta:+.4})"
                ));
            }
            Self::Split {
                feature,
                threshold,
                left,
                right,
            } => {
                let name = FEATURE_NAMES[*feature];
                out.push(format!("{pad}IF {name} <= {threshold}:"));
                left.format_lines(indent + 2, out);
                out.push(format!("{pad}ELSE ({name} > {threshold}):"));
                right.format_lines(indent + 2, out);
            }
        }
    }
}

fn fit_tree(
    samples: &[Sample],
    indices: &[usize],
    obj: RuleObjective,
    max_depth: usize,
    min_leaf: usize,
) -> Tree {
    let total_delta: f64 = indices.iter().map(|&i| obj.delta(&samples[i], true)).sum();
    let base_trump = total_delta >= 0.0;
    let base_gain = if base_trump { total_delta } else { 0.0 };
    let leaf = Tree::Leaf {
        play_trump: base_trump,
        support: indices.len(),
        mean_delta: if indices.is_empty() {
            0.0
        } else {
            total_delta / indices.len() as f64
        },
    };
    if max_depth == 0 || indices.len() < 2 * min_leaf {
        return leaf;
    }

    let mut best_gain = base_gain;
    let mut best_split: Option<(usize, i16)> = None;

    for feat in 0..FEATURE_COUNT {
        let mut pairs: Vec<(i16, f64)> = indices
            .iter()
            .map(|&i| (samples[i].features[feat], obj.delta(&samples[i], true)))
            .collect();
        pairs.sort_unstable_by_key(|&(v, _)| v);

        let mut left_sum = 0.0;
        let mut left_n = 0usize;
        let total_n = pairs.len();
        let mut pos = 0;
        while pos < total_n {
            let val = pairs[pos].0;
            while pos < total_n && pairs[pos].0 == val {
                left_sum += pairs[pos].1;
                left_n += 1;
                pos += 1;
            }
            let right_n = total_n - left_n;
            if left_n >= min_leaf && right_n >= min_leaf {
                let right_sum = total_delta - left_sum;
                let split_gain = left_sum.max(0.0) + right_sum.max(0.0);
                if split_gain > best_gain + 1e-9 {
                    best_gain = split_gain;
                    best_split = Some((feat, val));
                }
            }
        }
    }

    let Some((feature, threshold)) = best_split else {
        return leaf;
    };

    let (left_idx, right_idx): (Vec<usize>, Vec<usize>) = indices
        .iter()
        .copied()
        .partition(|&i| samples[i].features[feature] <= threshold);

    let left = fit_tree(samples, &left_idx, obj, max_depth - 1, min_leaf);
    let right = fit_tree(samples, &right_idx, obj, max_depth - 1, min_leaf);
    // Collapse redundant split if both children are identical leaves.
    if let (
        Tree::Leaf {
            play_trump: a, ..
        },
        Tree::Leaf {
            play_trump: b, ..
        },
    ) = (&left, &right)
        && a == b
    {
        return leaf;
    }
    Tree::Split {
        feature,
        threshold,
        left: Box::new(left),
        right: Box::new(right),
    }
}

fn evaluate_policy(
    label: &str,
    samples: &[Sample],
    use_pimc: bool,
    decide: impl Fn(&Sample) -> bool,
) {
    let mut pts_vs_trump = PairedDifferences::default();
    let mut win_vs_trump = PairedDifferences::default();
    let mut mp_vs_trump = PairedDifferences::default();
    let mut regret_pts = PairedDifferences::default();
    let mut regret_win = PairedDifferences::default();
    let mut trumps = 0usize;

    for s in samples {
        let choose_trump = decide(s);
        trumps += usize::from(choose_trump);
        let p_chosen = s.value(RuleObjective::CardPoints, choose_trump, use_pimc);
        let p_trump = s.value(RuleObjective::CardPoints, true, use_pimc);
        let p_best = p_trump.max(s.value(RuleObjective::CardPoints, false, use_pimc));
        let w_chosen = s.value(RuleObjective::StrictWin, choose_trump, use_pimc);
        let w_trump = s.value(RuleObjective::StrictWin, true, use_pimc);
        let w_best = w_trump.max(s.value(RuleObjective::StrictWin, false, use_pimc));
        let m_chosen = s.value(RuleObjective::NetMatchPoints, choose_trump, use_pimc);
        let m_trump = s.value(RuleObjective::NetMatchPoints, true, use_pimc);

        pts_vs_trump.add(p_chosen - p_trump);
        win_vs_trump.add(w_chosen - w_trump);
        mp_vs_trump.add(m_chosen - m_trump);
        regret_pts.add(p_best - p_chosen);
        regret_win.add(w_best - w_chosen);
    }
    let n = samples.len();
    println!(
        "  {label:<28} trump {:5.1}% | vs always-trump: pts {}, win {} pp, mp {} | E[regret]: pts {}, win {} pp",
        100.0 * trumps as f64 / n as f64,
        pts_vs_trump.summary(n, 1.0),
        win_vs_trump.summary(n, 100.0),
        mp_vs_trump.summary(n, 1.0),
        regret_pts.summary(n, 1.0),
        regret_win.summary(n, 100.0),
    );
}

fn print_strata(samples: &[Sample], label: &str, filter: impl Fn(&Sample) -> bool) {
    let subset: Vec<&Sample> = samples.iter().filter(|s| filter(s)).collect();
    let n = subset.len();
    if n == 0 {
        return;
    }
    let mut pimc_pts = PairedDifferences::default();
    let mut pimc_win = PairedDifferences::default();
    let mut pimc_mp = PairedDifferences::default();
    let mut heur_pts = PairedDifferences::default();
    let mut heur_win = PairedDifferences::default();
    let mut pimc_trumped = 0usize;
    for s in subset {
        pimc_pts.add(s.delta_points(true));
        pimc_win.add(s.delta_win(true));
        pimc_mp.add(s.delta_match_pts(true));
        heur_pts.add(s.delta_points(false));
        heur_win.add(s.delta_win(false));
        pimc_trumped += usize::from(s.pimc_chose_trump);
    }
    println!(
        "  {label:<24} n={:>5} | PIMC chose trump {:5.1}% | PIMC(T-D): pts {}, win {} pp, mp {} | Heur(T-D): pts {}, win {} pp",
        n,
        100.0 * pimc_trumped as f64 / n as f64,
        pimc_pts.summary(n, 1.0),
        pimc_win.summary(n, 100.0),
        pimc_mp.summary(n, 1.0),
        heur_pts.summary(n, 1.0),
        heur_win.summary(n, 100.0),
    );
}

fn two_condition_pimc_rule(game: &SuecaSimulatorGame, trump: u8, discard: u8) -> bool {
    let f = extract_features(game, trump, discard);
    let trick_points = f[2];
    let discard_is_master = f[14];
    !(trick_points <= 2 && discard_is_master == 0)
}

fn play_repeated_rule(
    mut game: SuecaSimulatorGame,
    focal_team: u8,
    use_rule: bool,
    only_late: bool,
) -> (u8, usize) {
    let mut changed = 0usize;
    while !game.state.is_terminal() {
        let seat = game.state.current_player;
        let incumbent = select_card_heuristic(&game, seat);
        let card = if use_rule
            && seat % 2 == focal_team
            && game.state.trick_number < 9
            && (!only_late || game.state.trick_number >= 7)
            && let Some((trump, discard)) = eligible_moves_any_trick(&game.state)
        {
            if !two_condition_pimc_rule(&game, trump, discard) {
                if incumbent != discard {
                    changed += 1;
                }
                discard
            } else {
                incumbent
            }
        } else {
            incumbent
        };
        play_legal(&mut game, card);
    }
    (team_points(&game.state, focal_team), changed)
}

fn run_repeated_validation(n_deals: usize, seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed);
    let deals: Vec<SuecaSimulatorGame> = (0..n_deals).map(|_| random_deal(&mut rng)).collect();

    for (label, only_late) in [
        ("2-cond PIMC rule (tricks 1-9, both teammates)", false),
        ("2-cond PIMC rule (tricks 7-9, both teammates)", true),
    ] {
        let mut pts_delta = PairedDifferences::default();
        let mut win_delta = PairedDifferences::default();
        let mut mp_delta = PairedDifferences::default();
        let mut total_changes = 0usize;

        let rows: Vec<(f64, f64, f64, usize)> = deals
            .par_iter()
            .map(|&game| {
                let mut d_pts = 0.0;
                let mut d_win = 0.0;
                let mut d_mp = 0.0;
                let mut changes = 0usize;
                for team in 0..2u8 {
                    let (base, _) = play_repeated_rule(game, team, false, only_late);
                    let (rule, c) = play_repeated_rule(game, team, true, only_late);
                    changes += c;
                    d_pts += f64::from(rule) - f64::from(base);
                    d_win += f64::from(rule > TIE_POINTS) - f64::from(base > TIE_POINTS);
                    d_mp += f64::from(net_match_points(rule)) - f64::from(net_match_points(base));
                }
                (d_pts / 2.0, d_win / 2.0, d_mp / 2.0, changes)
            })
            .collect();

        for (dp, dw, dm, c) in rows {
            pts_delta.add(dp);
            win_delta.add(dw);
            mp_delta.add(dm);
            total_changes += c;
        }
        println!(
            "{label} vs Heuristic(current) (deals={n_deals}, hands={}): changed {total_changes} actions | pts {}, strict wins {} pp, net mp {}",
            2 * n_deals,
            pts_delta.summary(n_deals, 1.0),
            win_delta.summary(n_deals, 100.0),
            mp_delta.summary(n_deals, 1.0),
        );
    }
}

fn main() {
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().is_some_and(|v| v == "validate") {
        args.next();
        let deals = args.next().map_or(50_000, |v| v.parse::<usize>().unwrap());
        let seed = args.next().map_or(731_909, |v| v.parse::<u64>().unwrap());
        run_repeated_validation(deals, seed);
        return;
    }
    let train_deals = args.next().map_or(8_000, |v| {
        v.parse::<usize>().expect("train_deals must be an integer")
    });
    let test_deals = args.next().map_or(8_000, |v| {
        v.parse::<usize>().expect("test_deals must be an integer")
    });
    let worlds = args.next().map_or(16, |v| {
        v.parse::<usize>().expect("worlds must be an integer")
    });
    let seed = args.next().map_or(641_209, |v| {
        v.parse::<u64>().expect("seed must be an unsigned integer")
    });
    assert!(
        train_deals > 0 && test_deals > 0 && worlds > 0 && args.next().is_none(),
        "usage: pimc_trump_rule [train_deals] [test_deals] [worlds] [seed]"
    );

    let train = collect_dataset(train_deals, worlds, seed);
    let test = collect_dataset(test_deals, worlds, seed ^ 0xDEAD_BEEF_CAFE_BABEu64);

    println!(
        "PIMC trump-or-discard discovery: train_deals={train_deals} (eligible={}), test_deals={test_deals} (eligible={}), worlds={worlds}, seed={seed}",
        train.len(),
        test.len()
    );
    println!("Teacher policy: PIMC-LateStrictWin({worlds}) on all four seats (CardPoints tricks 1-5, StrictWin tricks 6-10).");
    println!("One eligible decision sampled uniformly per deal along the PIMC trajectory across tricks 1-9.");

    println!("\n=== Stratified counterfactual effect (trump minus discard) on held-out test set ===");
    print_strata(&test, "Overall (tricks 1-9)", |_| true);
    for t in 1..=9 {
        print_strata(&test, &format!("Trick {t}"), |s| s.features[0] == t);
    }
    print_strata(&test, "Order: 2nd to play", |s| s.features[1] == 2);
    print_strata(&test, "Order: 3rd to play", |s| s.features[1] == 3);
    print_strata(&test, "Order: 4th to play", |s| s.features[1] == 4);
    print_strata(&test, "Trick points == 0", |s| s.features[2] == 0);
    print_strata(&test, "Trick points 1..=9", |s| {
        s.features[2] >= 1 && s.features[2] <= 9
    });
    print_strata(&test, "Trick points >= 10", |s| s.features[2] >= 10);
    print_strata(&test, "Tricks 7-9, pts == 0", |s| {
        s.features[0] >= 7 && s.features[2] == 0
    });
    print_strata(&test, "Tricks 7-9, pts > 0", |s| {
        s.features[0] >= 7 && s.features[2] > 0
    });
    print_strata(&test, "Tricks 1-6, pts == 0", |s| {
        s.features[0] <= 6 && s.features[2] == 0
    });
    print_strata(&test, "Tricks 1-6, pts > 0", |s| {
        s.features[0] <= 6 && s.features[2] > 0
    });
    print_strata(&test, "Already trumped == 0", |s| s.features[10] == 0);
    print_strata(&test, "Already trumped == 1", |s| s.features[10] == 1);

    let all_train: Vec<usize> = (0..train.len()).collect();
    let min_leaf = (train.len() / 25).max(150);

    for obj in [
        RuleObjective::StrictWin,
        RuleObjective::CardPoints,
        RuleObjective::NetMatchPoints,
    ] {
        println!("\n=== Pareto frontier optimized for {} (min_leaf={min_leaf}) ===", obj.name());
        let d1 = fit_tree(&train, &all_train, obj, 1, min_leaf);
        let d2 = fit_tree(&train, &all_train, obj, 2, min_leaf);
        let d3 = fit_tree(&train, &all_train, obj, 3, min_leaf);

        println!("Fitted depth-1 ({} splits):", d1.internal_nodes());
        let mut lines = Vec::new();
        d1.format_lines(2, &mut lines);
        for l in &lines {
            println!("{l}");
        }
        println!("Fitted depth-2 ({} splits):", d2.internal_nodes());
        lines.clear();
        d2.format_lines(2, &mut lines);
        for l in &lines {
            println!("{l}");
        }
        println!("Fitted depth-3 ({} splits):", d3.internal_nodes());
        lines.clear();
        d3.format_lines(2, &mut lines);
        for l in &lines {
            println!("{l}");
        }

        println!("Held-out evaluation under PIMC-{worlds} continuations (n={}):", test.len());
        evaluate_policy("Always trump (0 splits)", &test, true, |_| true);
        evaluate_policy("Always discard (0 splits)", &test, true, |_| false);
        evaluate_policy("Late 0-pt discard (tricks 7-9)", &test, true, |s| {
            !(s.features[0] >= 7 && s.features[2] == 0)
        });
        evaluate_policy("Frozen heuristic tree (7-9)", &test, true, |s| {
            s.frozen_tree_trump
        });
        evaluate_policy(
            &format!("PIMC tree depth-1 ({} splits)", d1.internal_nodes()),
            &test,
            true,
            |s| d1.predict(&s.features),
        );
        evaluate_policy(
            &format!("PIMC tree depth-2 ({} splits)", d2.internal_nodes()),
            &test,
            true,
            |s| d2.predict(&s.features),
        );
        evaluate_policy(
            &format!("PIMC tree depth-3 ({} splits)", d3.internal_nodes()),
            &test,
            true,
            |s| d3.predict(&s.features),
        );
        evaluate_policy("PIMC-16 own choice (trump?)", &test, true, |s| {
            s.pimc_chose_trump
        });

        println!("Same rules evaluated under Heuristic(current) continuations (n={}):", test.len());
        evaluate_policy("Late 0-pt discard (tricks 7-9)", &test, false, |s| {
            !(s.features[0] >= 7 && s.features[2] == 0)
        });
        evaluate_policy("Frozen heuristic tree (7-9)", &test, false, |s| {
            s.frozen_tree_trump
        });
        evaluate_policy(
            &format!("PIMC tree depth-1 ({} splits)", d1.internal_nodes()),
            &test,
            false,
            |s| d1.predict(&s.features),
        );
        evaluate_policy(
            &format!("PIMC tree depth-2 ({} splits)", d2.internal_nodes()),
            &test,
            false,
            |s| d2.predict(&s.features),
        );
        evaluate_policy(
            &format!("PIMC tree depth-3 ({} splits)", d3.internal_nodes()),
            &test,
            false,
            |s| d3.predict(&s.features),
        );
    }

    let other_count = test.iter().filter(|s| s.pimc_chose_other).count();
    println!(
        "\nDiagnostic: on {}/{} ({:.2}%) held-out eligible decisions, PIMC chose a card other than lowest winning trump or lowest discard (e.g., higher trump or higher-point discard).",
        other_count,
        test.len(),
        100.0 * other_count as f64 / test.len() as f64,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observable_features_are_invariant_to_hidden_hand_reallocation() {
        let mut rng = StdRng::seed_from_u64(777);
        let mut checked = 0;
        for _ in 0..200 {
            let mut game = random_deal(&mut rng);
            while !game.state.is_terminal() {
                if game.state.trick_number < 9
                    && let Some((trump, discard)) = eligible_moves_any_trick(&game.state)
                {
                    let baseline = extract_features(&game, trump, discard);
                    // Permute the other three players' hands while preserving their sizes.
                    let ego = usize::from(game.state.current_player);
                    let mut others: Vec<u8> = Vec::new();
                    let mut sizes = [0usize; 4];
                    for seat in 0..4 {
                        if seat != ego {
                            let mut h = game.state.hands[seat];
                            sizes[seat] = h.count_ones() as usize;
                            while h != 0 {
                                others.push(h.trailing_zeros() as u8);
                                h &= h - 1;
                            }
                        }
                    }
                    others.reverse();
                    let mut alt = game;
                    let mut idx = 0;
                    for seat in 0..4 {
                        if seat != ego {
                            let mut mask = 0u64;
                            for _ in 0..sizes[seat] {
                                mask |= 1u64 << others[idx];
                                idx += 1;
                            }
                            alt.state.hands[seat] = mask;
                        }
                    }
                    assert_eq!(baseline, extract_features(&alt, trump, discard));
                    checked += 1;
                    break;
                }
                let c = select_card_heuristic(&game, game.state.current_player);
                play_legal(&mut game, c);
            }
        }
        assert!(checked >= 50);
    }

    #[test]
    fn tree_fitter_finds_exact_separating_rule() {
        let mut samples = Vec::new();
        for i in 0..20 {
            let mut features = [0i16; FEATURE_COUNT];
            features[2] = if i < 10 { 0 } else { 11 };
            let (t, d) = if i < 10 { (50, 70) } else { (75, 50) };
            samples.push(Sample {
                features,
                pimc_trump_pts: t,
                pimc_discard_pts: d,
                heur_trump_pts: t,
                heur_discard_pts: d,
                pimc_chose_trump: i >= 10,
                pimc_chose_other: false,
                frozen_tree_trump: i >= 10,
            });
        }
        let all: Vec<usize> = (0..samples.len()).collect();
        let tree = fit_tree(&samples, &all, RuleObjective::StrictWin, 1, 5);
        assert_eq!(tree.internal_nodes(), 1);
        for (i, s) in samples.iter().enumerate() {
            assert_eq!(tree.predict(&s.features), i >= 10);
        }
    }
}
