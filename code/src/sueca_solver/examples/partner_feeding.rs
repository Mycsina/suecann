#[allow(dead_code)]
mod strategy;

use rand::{Rng, SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use strategy::{PairedDifferences, TIE_POINTS, play_legal, random_deal, team_points};
use sueca_solver::engine::{CARD_POINTS, CARD_RANK, CARD_SUIT, GameState};
use sueca_solver::heuristic::select_card_heuristic;
use sueca_solver::pimc::{
    PimcObjective, net_match_points, select_best_move, solve_pimc_rollout_stats_serial,
};
use sueca_solver::simulator::SuecaSimulatorGame;

const FEATURE_COUNT: usize = 15;
const FEATURE_NAMES: [&str; FEATURE_COUNT] = [
    "order_in_trick",
    "must_follow_suit",
    "partner_boss_secure",
    "partner_winning_trump",
    "rem_opp_void_led",
    "rem_opp_void_trump",
    "outstanding_trumps",
    "feed_points",
    "feed_is_master",
    "feed_creates_void",
    "feed_overtakes_partner",
    "own_team_score",
    "opp_team_score",
    "tricks_remaining",
    "trick_points",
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

fn unplayed_mask(game: &SuecaSimulatorGame) -> u64 {
    let all_hands =
        game.state.hands[0] | game.state.hands[1] | game.state.hands[2] | game.state.hands[3];
    all_hands
}

fn is_master_card(game: &SuecaSimulatorGame, card: u8) -> bool {
    let suit = CARD_SUIT[usize::from(card)];
    let suit_mask = 0x3FFu64 << (10 * suit);
    let remaining = unplayed_mask(game) & suit_mask;
    if remaining == 0 {
        return false;
    }
    let highest = 63 - remaining.leading_zeros() as u8;
    highest == card
}

#[derive(Clone, Copy)]
struct FeedingMoves {
    /// Highest-point legal non-trump card (ties: non-master, lower rank, lower ID).
    feed_max: u8,
    /// Highest-point legal non-trump card that is NOT a master; falls back to play_low if none.
    feed_non_master: u8,
    /// Lowest-point legal non-trump card (ties: lower rank, lower ID).
    play_low: u8,
}

/// Eligible when acting 3rd or 4th, partner is currently winning a non-trump-led trick
/// (or any trick where we have >=2 legal non-trump cards with different point values).
fn eligible_feeding_moves(game: &SuecaSimulatorGame) -> Option<FeedingMoves> {
    let state = &game.state;
    if state.trick_number >= 9 {
        return None;
    }
    // Must be 3rd or 4th to play and partner must currently be winning.
    if game.current_trick_len < 2 || state.current_trick_winner % 2 != state.current_player % 2 {
        return None;
    }
    let legal = state.legal_moves();
    let trump_mask = 0x3FFu64 << (10 * state.trump);
    let non_trump_legal = legal & !trump_mask;
    if non_trump_legal.count_ones() < 2 {
        return None;
    }

    let cards: Vec<u8> = (0..40u8)
        .filter(|&c| non_trump_legal & (1u64 << c) != 0)
        .collect();
    let max_pts = cards
        .iter()
        .map(|&c| CARD_POINTS[usize::from(c)])
        .max()
        .unwrap();
    let min_pts = cards
        .iter()
        .map(|&c| CARD_POINTS[usize::from(c)])
        .min()
        .unwrap();
    if max_pts == min_pts {
        return None;
    }

    let play_low = *cards
        .iter()
        .min_by_key(|&&c| (CARD_POINTS[usize::from(c)], CARD_RANK[usize::from(c)], c))
        .unwrap();

    // Highest points; prefer non-master on equal points, then lower rank, then lower ID.
    let feed_max = *cards
        .iter()
        .max_by_key(|&&c| {
            (
                CARD_POINTS[usize::from(c)],
                u8::from(!is_master_card(game, c)),
                std::cmp::Reverse(CARD_RANK[usize::from(c)]),
                std::cmp::Reverse(c),
            )
        })
        .unwrap();

    let feed_non_master = cards
        .iter()
        .copied()
        .filter(|&c| CARD_POINTS[usize::from(c)] > min_pts && !is_master_card(game, c))
        .max_by_key(|&c| {
            (
                CARD_POINTS[usize::from(c)],
                std::cmp::Reverse(CARD_RANK[usize::from(c)]),
                std::cmp::Reverse(c),
            )
        })
        .unwrap_or(play_low);

    Some(FeedingMoves {
        feed_max,
        feed_non_master,
        play_low,
    })
}

fn partner_boss_secure(game: &SuecaSimulatorGame) -> bool {
    if game.current_trick_len == 3 {
        return true;
    }
    let seat = game.state.current_player;
    let rem_opp = usize::from((seat + 3) % 4);
    let led_suit = game.state.led_suit;
    let trump = game.state.trump;
    let winner_card = game.state.current_trick_best_card;
    let unknown = unplayed_mask(game) & !game.state.hands[usize::from(seat)];
    let opp_void_led = game.voids[rem_opp] & (1u8 << led_suit) != 0;
    let opp_void_trump = game.voids[rem_opp] & (1u8 << trump) != 0;

    let mut mask = unknown;
    while mask != 0 {
        let card = mask.trailing_zeros() as u8;
        mask &= mask - 1;
        let suit = CARD_SUIT[usize::from(card)];
        // Skip cards the remaining opponent is publicly known not to hold.
        if suit == led_suit && opp_void_led {
            continue;
        }
        if suit == trump && opp_void_trump {
            continue;
        }
        if GameState::beats_card(card, winner_card, trump, led_suit) {
            return false;
        }
    }
    true
}

fn extract_features(game: &SuecaSimulatorGame, moves: FeedingMoves) -> [i16; FEATURE_COUNT] {
    let seat = game.state.current_player;
    let hand = game.state.hands[usize::from(seat)];
    let trump = game.state.trump;
    let led_suit = game.state.led_suit;
    let led_mask = 0x3FFu64 << (10 * led_suit);
    let trump_mask = 0x3FFu64 << (10 * trump);

    let must_follow_suit = i16::from((hand & led_mask) != 0);
    let partner_secure = i16::from(partner_boss_secure(game));
    let partner_winning_trump =
        i16::from(CARD_SUIT[usize::from(game.state.current_trick_best_card)] == trump);

    let (rem_opp_void_led, rem_opp_void_trump) = if game.current_trick_len == 2 {
        let rem_opp = usize::from((seat + 3) % 4);
        (
            i16::from(game.voids[rem_opp] & (1u8 << led_suit) != 0),
            i16::from(game.voids[rem_opp] & (1u8 << trump) != 0),
        )
    } else {
        (0, 0)
    };

    let outstanding_trumps = ((unplayed_mask(game) & !hand) & trump_mask).count_ones() as i16;
    let feed_suit = CARD_SUIT[usize::from(moves.feed_max)];
    let feed_suit_mask = 0x3FFu64 << (10 * feed_suit);
    let feed_creates_void = i16::from((hand & feed_suit_mask).count_ones() == 1);
    let feed_overtakes_partner = i16::from(GameState::beats_card(
        moves.feed_max,
        game.state.current_trick_best_card,
        trump,
        led_suit,
    ));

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

    [
        game.current_trick_len as i16 + 1,
        must_follow_suit,
        partner_secure,
        partner_winning_trump,
        rem_opp_void_led,
        rem_opp_void_trump,
        outstanding_trumps,
        i16::from(CARD_POINTS[usize::from(moves.feed_max)]),
        i16::from(is_master_card(game, moves.feed_max)),
        feed_creates_void,
        feed_overtakes_partner,
        i16::from(own_score),
        i16::from(opp_score),
        10 - i16::from(game.state.trick_number),
        i16::from(game.trick_points),
    ]
}

#[derive(Clone)]
struct Sample {
    features: [i16; FEATURE_COUNT],
    pimc_feed_pts: u8,
    pimc_non_master_pts: u8,
    pimc_low_pts: u8,
    heur_feed_pts: u8,
    heur_non_master_pts: u8,
    heur_low_pts: u8,
    heur_incumbent_pts: u8,
    pimc_chose_feed_max: bool,
    pimc_chose_low: bool,
    pimc_chose_pts_gt_min: bool,
}

impl Sample {
    fn delta_feed_vs_low(&self, use_pimc: bool) -> (f64, f64, f64) {
        let (f, l) = if use_pimc {
            (self.pimc_feed_pts, self.pimc_low_pts)
        } else {
            (self.heur_feed_pts, self.heur_low_pts)
        };
        (
            f64::from(f) - f64::from(l),
            f64::from(f > TIE_POINTS) - f64::from(l > TIE_POINTS),
            f64::from(net_match_points(f)) - f64::from(net_match_points(l)),
        )
    }

    fn delta_non_master_vs_low(&self, use_pimc: bool) -> (f64, f64, f64) {
        let (nm, l) = if use_pimc {
            (self.pimc_non_master_pts, self.pimc_low_pts)
        } else {
            (self.heur_non_master_pts, self.heur_low_pts)
        };
        (
            f64::from(nm) - f64::from(l),
            f64::from(nm > TIE_POINTS) - f64::from(l > TIE_POINTS),
            f64::from(net_match_points(nm)) - f64::from(net_match_points(l)),
        )
    }
}

fn sample_deal(deal_seed: u64, worlds: usize) -> Option<Sample> {
    let mut rng = StdRng::seed_from_u64(deal_seed);
    let mut game = random_deal(&mut rng);
    let mut candidates: Vec<(SuecaSimulatorGame, FeedingMoves, u8)> = Vec::new();
    let mut step = 0u64;
    while !game.state.is_terminal() {
        let step_seed = deal_seed.wrapping_add(step.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let chosen = pimc_late_strict_win_card(&game, worlds, step_seed);
        if let Some(moves) = eligible_feeding_moves(&game) {
            candidates.push((game, moves, chosen));
        }
        play_legal(&mut game, chosen);
        step += 1;
    }
    if candidates.is_empty() {
        return None;
    }
    let pick = rng.random_range(0..candidates.len());
    let (state, moves, chosen) = candidates[pick];
    let branch_seed = rng.random::<u64>();

    let pimc_feed_pts = finish_pimc(state, moves.feed_max, worlds, branch_seed);
    let pimc_low_pts = finish_pimc(state, moves.play_low, worlds, branch_seed);
    let pimc_non_master_pts = if moves.feed_non_master == moves.feed_max {
        pimc_feed_pts
    } else if moves.feed_non_master == moves.play_low {
        pimc_low_pts
    } else {
        finish_pimc(state, moves.feed_non_master, worlds, branch_seed)
    };

    let heur_feed_pts = finish_heuristic(state, moves.feed_max);
    let heur_low_pts = finish_heuristic(state, moves.play_low);
    let heur_non_master_pts = if moves.feed_non_master == moves.feed_max {
        heur_feed_pts
    } else if moves.feed_non_master == moves.play_low {
        heur_low_pts
    } else {
        finish_heuristic(state, moves.feed_non_master)
    };
    let heur_card = select_card_heuristic(&state, state.state.current_player);
    let heur_incumbent_pts = finish_heuristic(state, heur_card);

    let min_pts = CARD_POINTS[usize::from(moves.play_low)];
    Some(Sample {
        features: extract_features(&state, moves),
        pimc_feed_pts,
        pimc_non_master_pts,
        pimc_low_pts,
        heur_feed_pts,
        heur_non_master_pts,
        heur_low_pts,
        heur_incumbent_pts,
        pimc_chose_feed_max: chosen == moves.feed_max,
        pimc_chose_low: chosen == moves.play_low,
        pimc_chose_pts_gt_min: CARD_POINTS[usize::from(chosen)] > min_pts,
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
        feed: bool,
        support: usize,
        mean_delta: f64,
    },
    Split {
        feature: usize,
        threshold: i16,
        left: Box<Tree>,
        right: Box<Tree>,
    },
}

impl Tree {
    fn predict(&self, features: &[i16; FEATURE_COUNT]) -> bool {
        match self {
            Self::Leaf { feed, .. } => *feed,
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
                feed,
                support,
                mean_delta,
            } => {
                let action = if *feed { "FEED_MAX" } else { "PLAY_LOW" };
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
    use_win_obj: bool,
    max_depth: usize,
    min_leaf: usize,
) -> Tree {
    let delta_of = |s: &Sample| {
        let (dp, dw, _) = s.delta_feed_vs_low(true);
        if use_win_obj { dw } else { dp }
    };
    let total_delta: f64 = indices.iter().map(|&i| delta_of(&samples[i])).sum();
    let base_feed = total_delta >= 0.0;
    let base_gain = if base_feed { total_delta } else { 0.0 };
    let leaf = Tree::Leaf {
        feed: base_feed,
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
            .map(|&i| (samples[i].features[feat], delta_of(&samples[i])))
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

    let left = fit_tree(samples, &left_idx, use_win_obj, max_depth - 1, min_leaf);
    let right = fit_tree(samples, &right_idx, use_win_obj, max_depth - 1, min_leaf);
    if let (Tree::Leaf { feed: a, .. }, Tree::Leaf { feed: b, .. }) = (&left, &right)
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

fn print_strata(samples: &[Sample], label: &str, filter: impl Fn(&Sample) -> bool) {
    let subset: Vec<&Sample> = samples.iter().filter(|s| filter(s)).collect();
    let n = subset.len();
    if n == 0 {
        return;
    }
    let mut pimc_pts = PairedDifferences::default();
    let mut pimc_win = PairedDifferences::default();
    let mut pimc_mp = PairedDifferences::default();
    let mut nm_pts = PairedDifferences::default();
    let mut nm_win = PairedDifferences::default();
    let mut heur_pts = PairedDifferences::default();
    let mut heur_win = PairedDifferences::default();
    let mut pimc_fed_any = 0usize;

    for s in subset {
        let (dp, dw, dm) = s.delta_feed_vs_low(true);
        pimc_pts.add(dp);
        pimc_win.add(dw);
        pimc_mp.add(dm);
        let (nmp, nmw, _) = s.delta_non_master_vs_low(true);
        nm_pts.add(nmp);
        nm_win.add(nmw);
        let (hp, hw, _) = s.delta_feed_vs_low(false);
        heur_pts.add(hp);
        heur_win.add(hw);
        pimc_fed_any += usize::from(s.pimc_chose_pts_gt_min);
    }
    println!(
        "  {label:<28} n={:>5} | PIMC fed {:5.1}% | FeedMax-Low(PIMC): pts {}, win {} pp, mp {} | NonMaster-Low(PIMC): pts {}, win {} pp | FeedMax-Low(Heur): pts {}, win {} pp",
        n,
        100.0 * pimc_fed_any as f64 / n as f64,
        pimc_pts.summary(n, 1.0),
        pimc_win.summary(n, 100.0),
        pimc_mp.summary(n, 1.0),
        nm_pts.summary(n, 1.0),
        nm_win.summary(n, 100.0),
        heur_pts.summary(n, 1.0),
        heur_win.summary(n, 100.0),
    );
}

fn evaluate_policy(
    label: &str,
    samples: &[Sample],
    use_pimc: bool,
    score_fn: impl Fn(&Sample) -> u8,
) {
    let mut pts_vs_low = PairedDifferences::default();
    let mut win_vs_low = PairedDifferences::default();
    let mut mp_vs_low = PairedDifferences::default();
    let mut pts_vs_feed = PairedDifferences::default();
    let mut win_vs_feed = PairedDifferences::default();

    for s in samples {
        let chosen = score_fn(s);
        let low = if use_pimc { s.pimc_low_pts } else { s.heur_low_pts };
        let feed = if use_pimc { s.pimc_feed_pts } else { s.heur_feed_pts };
        pts_vs_low.add(f64::from(chosen) - f64::from(low));
        win_vs_low.add(f64::from(chosen > TIE_POINTS) - f64::from(low > TIE_POINTS));
        mp_vs_low.add(f64::from(net_match_points(chosen)) - f64::from(net_match_points(low)));
        pts_vs_feed.add(f64::from(chosen) - f64::from(feed));
        win_vs_feed.add(f64::from(chosen > TIE_POINTS) - f64::from(feed > TIE_POINTS));
    }
    let n = samples.len();
    println!(
        "  {label:<32} vs PlayLow: pts {}, win {} pp, mp {} | vs FeedMax: pts {}, win {} pp",
        pts_vs_low.summary(n, 1.0),
        win_vs_low.summary(n, 100.0),
        mp_vs_low.summary(n, 1.0),
        pts_vs_feed.summary(n, 1.0),
        win_vs_feed.summary(n, 100.0),
    );
}

fn discovered_feeding_card(game: &SuecaSimulatorGame, moves: FeedingMoves, keep_offsuit_ace: bool) -> u8 {
    let f = extract_features(game, moves);
    let must_follow = f[1] == 1;
    let partner_secure = f[2] == 1;
    let feed_pts = f[7];
    if must_follow {
        moves.feed_max
    } else if !partner_secure {
        moves.play_low
    } else if keep_offsuit_ace && feed_pts > 10 {
        // Off-suit Ace: instead of wasting the Ace, feed highest non-master point card or play low.
        moves.feed_non_master
    } else {
        moves.feed_max
    }
}

fn play_repeated_feeding(
    mut game: SuecaSimulatorGame,
    focal_team: u8,
    mode: u8, // 0 = incumbent, 1 = depth-2 (FeedMax if follow or secure, else PlayLow), 2 = depth-3 (+ keep off-suit Ace -> PlayLow), 3 = depth-3b (+ keep off-suit Ace -> FeedNonMaster)
) -> (u8, usize) {
    let mut changed = 0usize;
    while !game.state.is_terminal() {
        let seat = game.state.current_player;
        let incumbent = select_card_heuristic(&game, seat);
        let card = if mode > 0
            && seat % 2 == focal_team
            && let Some(moves) = eligible_feeding_moves(&game)
        {
            let proposed = match mode {
                1 => discovered_feeding_card(&game, moves, false),
                2 => {
                    let f = extract_features(&game, moves);
                    if f[1] == 1 || (f[2] == 1 && f[7] <= 10) {
                        moves.feed_max
                    } else {
                        moves.play_low
                    }
                }
                3 => discovered_feeding_card(&game, moves, true),
                _ => unreachable!(),
            };
            if proposed != incumbent {
                changed += 1;
            }
            proposed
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

    for (label, mode) in [
        ("Depth-2 feeding rule (follow OR secure -> FeedMax, else PlayLow)", 1u8),
        ("Depth-3 feeding rule (+ off-suit Ace -> PlayLow)", 2u8),
        ("Depth-3b feeding rule (+ off-suit Ace -> FeedNonMaster)", 3u8),
    ] {
        let rows: Vec<(f64, f64, f64, usize)> = deals
            .par_iter()
            .map(|&game| {
                let mut d_pts = 0.0;
                let mut d_win = 0.0;
                let mut d_mp = 0.0;
                let mut changes = 0usize;
                for team in 0..2u8 {
                    let (base, _) = play_repeated_feeding(game, team, 0);
                    let (rule, c) = play_repeated_feeding(game, team, mode);
                    changes += c;
                    d_pts += f64::from(rule) - f64::from(base);
                    d_win += f64::from(rule > TIE_POINTS) - f64::from(base > TIE_POINTS);
                    d_mp += f64::from(net_match_points(rule)) - f64::from(net_match_points(base));
                }
                (d_pts / 2.0, d_win / 2.0, d_mp / 2.0, changes)
            })
            .collect();

        let mut pts_delta = PairedDifferences::default();
        let mut win_delta = PairedDifferences::default();
        let mut mp_delta = PairedDifferences::default();
        let mut total_changes = 0usize;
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
        let seed = args.next().map_or(419_283, |v| v.parse::<u64>().unwrap());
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
    let seed = args.next().map_or(319_741, |v| {
        v.parse::<u64>().expect("seed must be an unsigned integer")
    });
    assert!(
        train_deals > 0 && test_deals > 0 && worlds > 0 && args.next().is_none(),
        "usage: partner_feeding [train_deals] [test_deals] [worlds] [seed]"
    );

    let train = collect_dataset(train_deals, worlds, seed);
    let test = collect_dataset(test_deals, worlds, seed ^ 0xCAFE_BABE_1234_5678u64);

    println!(
        "Partner-feeding strategy discovery: train_deals={train_deals} (eligible={}), test_deals={test_deals} (eligible={}), worlds={worlds}, seed={seed}",
        train.len(),
        test.len(),
    );
    println!("Eligible: 3rd or 4th to play, partner currently winning, >=2 legal non-trump cards with different point values.");
    println!("Teacher: PIMC-LateStrictWin({worlds}) on all four seats. One eligible decision sampled uniformly per deal.");

    println!("\n=== Stratified counterfactual effect on held-out test set ===");
    print_strata(&test, "Overall", |_| true);
    print_strata(&test, "3rd to play", |s| s.features[0] == 3);
    print_strata(&test, "4th to play", |s| s.features[0] == 4);
    print_strata(&test, "Following led suit", |s| s.features[1] == 1);
    print_strata(&test, "Void (off-suit discard)", |s| s.features[1] == 0);
    print_strata(&test, "3rd, partner boss secure", |s| {
        s.features[0] == 3 && s.features[2] == 1
    });
    print_strata(&test, "3rd, partner NOT secure", |s| {
        s.features[0] == 3 && s.features[2] == 0
    });
    print_strata(&test, "3rd, 4th-opp void led", |s| {
        s.features[0] == 3 && s.features[4] == 1
    });
    print_strata(&test, "Partner won with trump", |s| s.features[3] == 1);
    print_strata(&test, "Feed card is MASTER", |s| s.features[8] == 1);
    print_strata(&test, "Feed card is NOT master", |s| s.features[8] == 0);
    print_strata(&test, "4th + feed is MASTER", |s| {
        s.features[0] == 4 && s.features[8] == 1
    });
    print_strata(&test, "4th + feed NOT master", |s| {
        s.features[0] == 4 && s.features[8] == 0
    });
    print_strata(&test, "3rd + feed is MASTER", |s| {
        s.features[0] == 3 && s.features[8] == 1
    });
    print_strata(&test, "3rd + feed NOT master", |s| {
        s.features[0] == 3 && s.features[8] == 0
    });
    print_strata(&test, "Feed creates void", |s| s.features[9] == 1);
    print_strata(&test, "Feed does NOT create void", |s| s.features[9] == 0);
    print_strata(&test, "Feed overtakes partner", |s| s.features[10] == 1);
    print_strata(&test, "Feed pts >= 10 (A or 7)", |s| s.features[7] >= 10);
    print_strata(&test, "Feed pts 2..=4 (Q/J/K)", |s| s.features[7] <= 4);
    print_strata(&test, "Early (tricks 1-3)", |s| s.features[13] >= 8);
    print_strata(&test, "Mid (tricks 4-6)", |s| {
        s.features[13] >= 5 && s.features[13] <= 7
    });
    print_strata(&test, "Late (tricks 7-9)", |s| s.features[13] <= 4);

    let all_train: Vec<usize> = (0..train.len()).collect();
    let min_leaf = (train.len() / 25).max(150);

    for (obj_label, use_win) in [("CardPoints", false), ("StrictWin", true)] {
        println!("\n=== Pareto frontier (FeedMax vs PlayLow) optimized for {obj_label} (min_leaf={min_leaf}) ===");
        let d1 = fit_tree(&train, &all_train, use_win, 1, min_leaf);
        let d2 = fit_tree(&train, &all_train, use_win, 2, min_leaf);
        let d3 = fit_tree(&train, &all_train, use_win, 3, min_leaf);
        for (name, tree) in [("depth-1", &d1), ("depth-2", &d2), ("depth-3", &d3)] {
            println!("Fitted {name} ({} splits):", tree.internal_nodes());
            let mut lines = Vec::new();
            tree.format_lines(2, &mut lines);
            for l in &lines {
                println!("{l}");
            }
        }

        println!("Held-out evaluation under PIMC-{worlds} continuations (n={}):", test.len());
        evaluate_policy("Always PlayLow (0 splits)", &test, true, |s| s.pimc_low_pts);
        evaluate_policy("Always FeedMax (folk rule)", &test, true, |s| s.pimc_feed_pts);
        evaluate_policy("FeedNonMasterMax (no masters)", &test, true, |s| {
            s.pimc_non_master_pts
        });
        evaluate_policy("FeedNonMasterMax (4th/secure)", &test, true, |s| {
            if s.features[2] == 1 {
                s.pimc_non_master_pts
            } else {
                s.pimc_low_pts
            }
        });
        evaluate_policy(
            &format!("Tree depth-1 ({} splits)", d1.internal_nodes()),
            &test,
            true,
            |s| if d1.predict(&s.features) { s.pimc_feed_pts } else { s.pimc_low_pts },
        );
        evaluate_policy(
            &format!("Tree depth-2 ({} splits)", d2.internal_nodes()),
            &test,
            true,
            |s| if d2.predict(&s.features) { s.pimc_feed_pts } else { s.pimc_low_pts },
        );
        evaluate_policy(
            &format!("Tree depth-3 ({} splits)", d3.internal_nodes()),
            &test,
            true,
            |s| if d3.predict(&s.features) { s.pimc_feed_pts } else { s.pimc_low_pts },
        );

        println!("Same rules under Heuristic(current) continuations (n={}):", test.len());
        evaluate_policy("Always FeedMax (folk rule)", &test, false, |s| s.heur_feed_pts);
        evaluate_policy("FeedNonMasterMax (no masters)", &test, false, |s| {
            s.heur_non_master_pts
        });
        evaluate_policy("Heuristic(current) incumbent", &test, false, |s| {
            s.heur_incumbent_pts
        });
        evaluate_policy(
            &format!("Tree depth-2 ({} splits)", d2.internal_nodes()),
            &test,
            false,
            |s| if d2.predict(&s.features) { s.heur_feed_pts } else { s.heur_low_pts },
        );
        evaluate_policy(
            &format!("Tree depth-3 ({} splits)", d3.internal_nodes()),
            &test,
            false,
            |s| if d3.predict(&s.features) { s.heur_feed_pts } else { s.heur_low_pts },
        );
    }

    let chose_feed = test.iter().filter(|s| s.pimc_chose_feed_max).count();
    let chose_low = test.iter().filter(|s| s.pimc_chose_low).count();
    println!(
        "\nDiagnostic: PIMC-16 chose exact FeedMax {:.1}% ({}), exact PlayLow {:.1}% ({}), other {:.1}%.",
        100.0 * chose_feed as f64 / test.len() as f64,
        chose_feed,
        100.0 * chose_low as f64 / test.len() as f64,
        chose_low,
        100.0 * (test.len() - chose_feed - chose_low) as f64 / test.len() as f64,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feeding_features_are_invariant_to_hidden_hand_reallocation() {
        let mut rng = StdRng::seed_from_u64(4242);
        let mut checked = 0;
        for _ in 0..200 {
            let mut game = random_deal(&mut rng);
            while !game.state.is_terminal() {
                if let Some(moves) = eligible_feeding_moves(&game) {
                    let baseline = extract_features(&game, moves);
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
                    assert_eq!(baseline, extract_features(&alt, moves));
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
    fn fourth_seat_is_always_partner_boss_secure() {
        let mut rng = StdRng::seed_from_u64(99);
        let mut fourth_checked = 0;
        for _ in 0..300 {
            let mut game = random_deal(&mut rng);
            while !game.state.is_terminal() {
                if let Some(_) = eligible_feeding_moves(&game)
                    && game.current_trick_len == 3
                {
                    assert!(partner_boss_secure(&game));
                    fourth_checked += 1;
                }
                let c = select_card_heuristic(&game, game.state.current_player);
                play_legal(&mut game, c);
            }
        }
        assert!(fourth_checked >= 20);
    }
}
