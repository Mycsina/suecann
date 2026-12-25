use crate::engine::GameState;
use crate::heuristic::{select_card_heuristic, select_card_with_policy, RolloutPolicy};
use crate::search::{alpha_beta, TranspositionTable};
use rayon::prelude::*;
/// PIMC (Perfect Information Monte Carlo) engine for Sueca.
use std::cell::RefCell;

thread_local! {
    /// Thread-local Transposition Table to avoid any heap allocation during search.
    /// 16 = 65,536 entries, using ~1.5MB of RAM per thread.
    static THREAD_TT: RefCell<TranspositionTable> = RefCell::new(TranspositionTable::new(16));
}

use crate::rng::LcgRng;

/// Backtracking card sampler to distribute remaining unknown cards.
/// Strictly stack-allocated to ensure zero heap allocations.
fn sample_constraints(
    unknown_cards: &[u8],
    unknown_idx: usize,
    voids: [u8; 4],
    target_sizes: &mut [u8; 4],
    hands_out: &mut [u64; 4],
) -> bool {
    if unknown_idx == unknown_cards.len() {
        return true;
    }
    let card = unknown_cards[unknown_idx];
    let suit = crate::engine::CARD_SUIT[card as usize];
    let suit_mask = 1 << suit;

    for s in 0..4 {
        if target_sizes[s] > 0 && (voids[s] & suit_mask) == 0 {
            // Assign card to player s
            target_sizes[s] -= 1;
            hands_out[s] |= 1u64 << card;

            if sample_constraints(
                unknown_cards,
                unknown_idx + 1,
                voids,
                target_sizes,
                hands_out,
            ) {
                return true;
            }

            // Backtrack
            target_sizes[s] += 1;
            hands_out[s] &= !(1u64 << card);
        }
    }
    false
}

/// Sample a world using the historical backtracking and LCG algorithm.
pub fn sample_world_legacy(
    my_seat: u8,
    my_hand: u64,
    unknown_cards: &[u8],
    voids: [u8; 4],
    target_sizes: [u8; 4],
    hands_out: &mut [u64; 4],
    rng_state: &mut u64,
) -> bool {
    // 1. Initialize hands_out with my_hand
    *hands_out = [0; 4];
    hands_out[my_seat as usize] = my_hand;

    // 2. MRV heuristic: partition constrained cards (where at least one hidden
    //    player is void in that suit) to the front of the array. This makes
    //    backtracking fail fast at shallow recursion depths instead of wasting
    //    cycles on doomed deep branches.
    let num_unknowns = unknown_cards.len();
    let mut shuffled = [0u8; 40];
    let mut constrained_end = 0usize;
    let mut free_start = num_unknowns;

    for &card in unknown_cards {
        let suit_flag = 1u8 << crate::engine::CARD_SUIT[card as usize];
        let mut is_constrained = false;
        for s in 0..4 {
            if s != my_seat as usize && (voids[s] & suit_flag) != 0 {
                is_constrained = true;
                break;
            }
        }
        if is_constrained {
            shuffled[constrained_end] = card;
            constrained_end += 1;
        } else {
            free_start -= 1;
            shuffled[free_start] = card;
        }
    }

    // Fisher-Yates shuffle within each partition independently
    let mut r = LcgRng::new(*rng_state);
    let mut i = constrained_end;
    while i > 1 {
        let rand_idx = (r.next_u64() as usize) % i;
        i -= 1;
        shuffled.swap(i, rand_idx);
    }
    i = num_unknowns - free_start;
    while i > 1 {
        let rand_idx = (r.next_u64() as usize) % i;
        i -= 1;
        shuffled.swap(free_start + i, free_start + rand_idx);
    }
    *rng_state = r.next_u64(); // Update RNG state

    // 3. Backtrack/Constraint-solve assignment
    let mut temp_targets = target_sizes;
    temp_targets[my_seat as usize] = 0;

    sample_constraints(
        &shuffled[0..num_unknowns],
        0,
        voids,
        &mut temp_targets,
        hands_out,
    )
}

const SPLITMIX_STEP: u64 = 0x9E37_79B9_7F4A_7C15;
const FACT: [u64; 11] = [1, 1, 2, 6, 24, 120, 720, 5_040, 40_320, 362_880, 3_628_800];

pub(crate) fn world_seed(seed: u64, index: usize) -> u64 {
    seed.wrapping_add((index as u64 + 1).wrapping_mul(SPLITMIX_STEP))
}

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(SPLITMIX_STEP);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn unbiased_range_u64(state: &mut u64, bound: u64) -> u64 {
    let threshold = bound.wrapping_neg() % bound;
    loop {
        let r = splitmix64_next(state);
        if r >= threshold {
            return r % bound;
        }
    }
}

fn unbiased_shuffle_u8(slice: &mut [u8], state: &mut u64) {
    for i in (1..slice.len()).rev() {
        let j = unbiased_range_u64(state, (i + 1) as u64) as usize;
        slice.swap(i, j);
    }
}

fn multinomial(n: usize, k0: usize, k1: usize, k2: usize) -> u64 {
    FACT[n] / (FACT[k0] * FACT[k1] * FACT[k2])
}

/// Uniform sampler for assignments of unseen cards that respect hand sizes and voids.
pub struct ExactWorldSampler {
    my_seat: u8,
    my_hand: u64,
    other_seats: [u8; 3],
    caps: [usize; 3],
    hidden_voids: [u8; 3],
    suit_cards: [[u8; 10]; 4],
    suit_lens: [usize; 4],
    suffix_lens: [usize; 5],
    // dp[s][r0][r1] counts completions from suit s onward. The third remaining
    // capacity is determined by the number of cards in that suffix.
    dp: [[[u64; 11]; 11]; 5],
}

impl ExactWorldSampler {
    /// Build the count table once for reuse across all worlds in a decision.
    pub fn new(
        my_seat: u8,
        my_hand: u64,
        unknown_cards: &[u8],
        voids: [u8; 4],
        target_sizes: [usize; 4],
    ) -> Option<Self> {
        if my_seat >= 4 {
            return None;
        }
        let mut hidden = (0..4).filter(|&seat| seat != my_seat);
        let other_seats: [u8; 3] = std::array::from_fn(|_| hidden.next().unwrap());
        let caps = other_seats.map(|seat| target_sizes[seat as usize]);
        if caps.iter().any(|&cap| cap > 10) || caps.iter().sum::<usize>() != unknown_cards.len() {
            return None;
        }
        let hidden_voids = other_seats.map(|seat| voids[seat as usize]);
        let mut suit_cards = [[0; 10]; 4];
        let mut suit_lens = [0; 4];
        let mut seen = my_hand;
        for &card in unknown_cards {
            let suit = *crate::engine::CARD_SUIT.get(card as usize)? as usize;
            if seen & (1 << card) != 0 {
                return None;
            }
            seen |= 1 << card;
            suit_cards[suit][suit_lens[suit]] = card;
            suit_lens[suit] += 1;
        }
        let mut suffix_lens = [0; 5];
        for s in (0..4).rev() {
            suffix_lens[s] = suit_lens[s] + suffix_lens[s + 1];
        }
        let mut sampler = Self {
            my_seat,
            my_hand,
            other_seats,
            caps,
            hidden_voids,
            suit_cards,
            suit_lens,
            suffix_lens,
            dp: [[[0; 11]; 11]; 5],
        };
        sampler.dp[4][0][0] = 1;
        for s in (0..4).rev() {
            for r0 in 0..=caps[0] {
                for r1 in 0..=caps[1] {
                    let Some(r2) = sampler.remaining_third(s, r0, r1) else {
                        continue;
                    };
                    let mut count = 0u64;
                    for ([k0, k1, _], assignments) in sampler.allocations(s, [r0, r1, r2]) {
                        let ways = assignments
                            .checked_mul(sampler.dp[s + 1][r0 - k0][r1 - k1])
                            .expect("world count overflow");
                        count = count.checked_add(ways).expect("world count overflow");
                    }
                    sampler.dp[s][r0][r1] = count;
                }
            }
        }
        (sampler.total_worlds() != 0).then_some(sampler)
    }

    fn remaining_third(&self, suit: usize, r0: usize, r1: usize) -> Option<usize> {
        self.suffix_lens[suit]
            .checked_sub(r0 + r1)
            .filter(|&r2| r2 <= self.caps[2])
    }

    /// Enumerate suit allocations in seat order, with their labeled card counts.
    fn allocations(
        &self,
        suit: usize,
        [r0, r1, r2]: [usize; 3],
    ) -> impl Iterator<Item = ([usize; 3], u64)> {
        let n = self.suit_lens[suit];
        let [v0, v1, v2] = self.hidden_voids.map(|voids| voids & (1 << suit) != 0);
        let max_k0 = if v0 { 0 } else { n.min(r0) };
        let cap1 = if v1 { 0 } else { r1 };
        let cap2 = if v2 { 0 } else { r2 };

        (0..=max_k0).flat_map(move |k0| {
            (0..=(n - k0).min(cap1)).filter_map(move |k1| {
                let k2 = n - k0 - k1;
                (k2 <= cap2).then(|| ([k0, k1, k2], multinomial(n, k0, k1, k2)))
            })
        })
    }

    pub fn total_worlds(&self) -> u64 {
        self.dp[0][self.caps[0]][self.caps[1]]
    }

    pub fn sample(&self, rng_state: &mut u64) -> [u64; 4] {
        let mut hands = [0; 4];
        hands[self.my_seat as usize] = self.my_hand;
        let mut remaining = self.caps;
        for s in 0..4 {
            let n = self.suit_lens[s];
            if n == 0 {
                continue;
            }
            let [r0, r1, _] = remaining;
            let mut pick = unbiased_range_u64(rng_state, self.dp[s][r0][r1]);
            let (counts, _) = self
                .allocations(s, remaining)
                .find(|&([k0, k1, _], assignments)| {
                    let ways = assignments * self.dp[s + 1][r0 - k0][r1 - k1];
                    if pick < ways {
                        return true;
                    }
                    pick -= ways;
                    false
                })
                .expect("positive suffix count must contain the selected allocation");

            let mut cards = self.suit_cards[s];
            unbiased_shuffle_u8(&mut cards[..n], rng_state);
            let mut start = 0;
            for (j, count) in counts.into_iter().enumerate() {
                let end = start + count;
                for &card in &cards[start..end] {
                    hands[self.other_seats[j] as usize] |= 1 << card;
                }
                remaining[j] -= count;
                start = end;
            }
        }
        hands
    }

    /// Marginals indexed by engine card ID and absolute seat. Known cards have zero rows.
    pub fn exact_public_marginals(&self) -> [[f64; 4]; 40] {
        let [cap0, cap1, _] = self.caps;
        let mut fwd = [[[0u64; 11]; 11]; 5];
        fwd[0][cap0][cap1] = 1;
        let mut marginals = [[0.0; 4]; 40];
        for s in 0..4 {
            let n = self.suit_lens[s];
            let mut exp_k = [0u128; 3];
            for r0 in 0..=cap0 {
                for r1 in 0..=cap1 {
                    let prefixes = fwd[s][r0][r1];
                    if prefixes == 0 {
                        continue;
                    }
                    let r2 = self.suffix_lens[s] - r0 - r1;
                    for (counts @ [k0, k1, _], assignments) in self.allocations(s, [r0, r1, r2]) {
                        let next = &mut fwd[s + 1][r0 - k0][r1 - k1];
                        let ways = prefixes
                            .checked_mul(assignments)
                            .expect("prefix count overflow");
                        *next = next.checked_add(ways).expect("prefix count overflow");

                        let suffixes = self.dp[s + 1][r0 - k0][r1 - k1];
                        let weight = u128::from(ways) * u128::from(suffixes);
                        for (j, count) in counts.into_iter().enumerate() {
                            exp_k[j] += count as u128 * weight;
                        }
                    }
                }
            }
            if n == 0 {
                continue;
            }
            // Every unseen card in the suit is exchangeable.
            let denom = self.total_worlds() as f64 * n as f64;
            for &card in &self.suit_cards[s][..n] {
                for (j, &seat) in self.other_seats.iter().enumerate() {
                    marginals[card as usize][seat as usize] = exp_k[j] as f64 / denom;
                }
            }
        }
        marginals
    }
}

/// Sample one feasible world uniformly. Returns false if there is no feasible assignment.
pub fn sample_world(
    my_seat: u8,
    my_hand: u64,
    unknown_cards: &[u8],
    voids: [u8; 4],
    target_sizes: [u8; 4],
    hands_out: &mut [u64; 4],
    rng_state: &mut u64,
) -> bool {
    let Some(sampler) = ExactWorldSampler::new(
        my_seat,
        my_hand,
        unknown_cards,
        voids,
        target_sizes.map(usize::from),
    ) else {
        return false;
    };
    *hands_out = sampler.sample(rng_state);
    true
}

/// Result of PIMC evaluation for a single legal move.
#[derive(Debug, Clone, Copy)]
pub struct PimcResult {
    pub card: u8,
    pub ev: f64,
    pub std_error: f64, // standard error of the mean EV (σ/√n)
}

/// Decision objective maximized when selecting a card from PIMC rollout statistics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PimcObjective {
    /// Maximize expected team card points (0..=120).
    CardPoints,
    /// Maximize strict win probability (final points > 60; 60 is not a win).
    /// Breaks ties by expected card points, then lowest card ID.
    StrictWin,
    /// Maximize win-plus-half-tie probability (1.0 if >60, 0.5 if ==60, 0.0 if <60).
    /// Breaks ties by expected card points, then lowest card ID.
    WinWithHalfTie,
    /// Maximize expected net Sueca match points (+4 for 120, +2 for 91..=119,
    /// +1 for 61..=90, 0 for 60, -1 for 30..=59, -2 for 1..=29, -4 for 0).
    /// Breaks ties by expected card points, then lowest card ID.
    NetMatchPoints,
}

/// Multi-objective statistics for a single legal move from paired PIMC rollouts.
#[derive(Debug, Clone, Copy)]
pub struct PimcMoveStats {
    pub card: u8,
    pub worlds: u32,
    pub points_ev: f64,
    pub points_se: f64,
    pub strict_win_prob: f64,
    pub tie_prob: f64,
    pub match_points_ev: f64,
}

/// Statistics returned by the policy-aware rollout solvers.
pub type MoveRolloutStats = PimcMoveStats;

/// Net Sueca match-point differential (own game points minus opponent game points).
#[inline]
pub fn net_match_points(team_points: u8) -> i8 {
    match team_points {
        120 => 4,
        91..=119 => 2,
        61..=90 => 1,
        60 => 0,
        30..=59 => -1,
        1..=29 => -2,
        0 => -4,
        _ => unreachable!("Sueca team points must be in 0..=120"),
    }
}

/// Select the best card under a chosen objective from multi-objective rollout stats.
pub fn select_best_move(stats: &[PimcMoveStats], objective: PimcObjective) -> Option<u8> {
    const TIE_TOL: f64 = 1e-12;
    let primary = |s: &PimcMoveStats| match objective {
        PimcObjective::CardPoints => s.points_ev,
        PimcObjective::StrictWin => s.strict_win_prob,
        PimcObjective::WinWithHalfTie => s.strict_win_prob + 0.5 * s.tie_prob,
        PimcObjective::NetMatchPoints => s.match_points_ev,
    };

    stats
        .iter()
        .copied()
        .max_by(|a, b| {
            let pa = primary(a);
            let pb = primary(b);
            if (pa - pb).abs() > TIE_TOL {
                pa.total_cmp(&pb)
            } else if (a.points_ev - b.points_ev).abs() > TIE_TOL {
                a.points_ev.total_cmp(&b.points_ev)
            } else {
                // Prefer lower card ID deterministically on exact ties.
                b.card.cmp(&a.card)
            }
        })
        .map(|s| s.card)
}

/// Online multi-objective accumulator for rollout PIMC across rayon fold/reduce.
#[derive(Clone, Copy, Default)]
struct RolloutWelford {
    count: u32,
    mean: f64,
    m2: f64,
    strict_wins: u32,
    ties: u32,
    match_points_sum: i64,
}

impl RolloutWelford {
    #[inline]
    fn update_score(&mut self, score: u8) {
        let value = score as f64;
        self.count += 1;
        let delta = value - self.mean;
        self.mean += delta / self.count as f64;
        let delta2 = value - self.mean;
        self.m2 += delta * delta2;
        if score > 60 {
            self.strict_wins += 1;
        } else if score == 60 {
            self.ties += 1;
        }
        self.match_points_sum += i64::from(net_match_points(score));
    }

    #[inline]
    fn merge(&mut self, other: &RolloutWelford) {
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            *self = *other;
            return;
        }
        let total = self.count + other.count;
        let delta = other.mean - self.mean;
        self.mean =
            (self.count as f64 * self.mean + other.count as f64 * other.mean) / total as f64;
        self.m2 += other.m2
            + delta * delta * (self.count as f64 * other.count as f64) / total as f64;
        self.count = total;
        self.strict_wins += other.strict_wins;
        self.ties += other.ties;
        self.match_points_sum += other.match_points_sum;
    }

    #[inline]
    fn to_move_stats(&self, card: u8) -> PimcMoveStats {
        let n = self.count.max(1) as f64;
        let var = if self.count > 1 {
            self.m2 / (self.count as f64 - 1.0)
        } else {
            0.0
        };
        PimcMoveStats {
            card,
            worlds: self.count,
            points_ev: self.mean,
            points_se: (var / n).sqrt(),
            strict_win_prob: self.strict_wins as f64 / n,
            tie_prob: self.ties as f64 / n,
            match_points_ev: self.match_points_sum as f64 / n,
        }
    }
}

/// Flat Monte-Carlo PIMC with Elite (HeuristicBot) playouts returning all objectives
/// (expected card points, strict win probability, tie probability, net match points)
/// from the same paired determinized worlds.
pub fn solve_pimc_rollout_stats(
    game: &crate::simulator::SuecaSimulatorGame,
    n_worlds: usize,
    seed: u64,
) -> Vec<PimcMoveStats> {
    solve_pimc_rollout_stats_with_policy(game, n_worlds, seed, RolloutPolicy::HeuristicCurrent)
}

/// Parallel PIMC rollout statistics using the selected policy in sampled worlds.
pub fn solve_pimc_rollout_stats_with_policy(
    game: &crate::simulator::SuecaSimulatorGame,
    n_worlds: usize,
    seed: u64,
    policy: RolloutPolicy,
) -> Vec<MoveRolloutStats> {
    if policy == RolloutPolicy::HeuristicCurrent {
        return rollout_stats_parallel(game, n_worlds, seed, select_card_heuristic);
    }
    rollout_stats_parallel(game, n_worlds, seed, |game, seat| {
        select_card_with_policy(game, seat, policy)
    })
}

fn rollout_stats_parallel(
    game: &crate::simulator::SuecaSimulatorGame,
    n_worlds: usize,
    seed: u64,
    select_card: impl Fn(&crate::simulator::SuecaSimulatorGame, u8) -> u8 + Sync,
) -> Vec<PimcMoveStats> {
    let my_seat = game.state.current_player;
    let my_hand = game.state.hands[my_seat as usize];

    let legal_mask = game.state.legal_moves();
    let mut legal_moves = [0u8; 10];
    let mut legal_count = 0usize;
    let mut t = legal_mask;
    while t != 0 {
        legal_moves[legal_count] = t.trailing_zeros() as u8;
        legal_count += 1;
        t &= t - 1;
    }
    if legal_count == 0 {
        return Vec::new();
    }
    if legal_count == 1 {
        return vec![PimcMoveStats {
            card: legal_moves[0],
            worlds: 0,
            points_ev: 0.0,
            points_se: 0.0,
            strict_win_prob: 0.0,
            tie_prob: 0.0,
            match_points_ev: 0.0,
        }];
    }

    let all_hands =
        game.state.hands[0] | game.state.hands[1] | game.state.hands[2] | game.state.hands[3];
    let unknown_mask = all_hands & !my_hand;
    let mut unknown_cards = [0u8; 40];
    let mut num_unknowns = 0usize;
    let mut u = unknown_mask;
    while u != 0 {
        unknown_cards[num_unknowns] = u.trailing_zeros() as u8;
        num_unknowns += 1;
        u &= u - 1;
    }
    let unknown_slice = &unknown_cards[..num_unknowns];

    let target_sizes = game.state.hands.map(|hand| hand.count_ones() as usize);
    let Some(sampler) = ExactWorldSampler::new(
        my_seat, my_hand, unknown_slice, game.voids, target_sizes,
    ) else {
        return legal_moves[..legal_count]
            .iter()
            .map(|&card| RolloutWelford::default().to_move_stats(card))
            .collect();
    };
    let ego_team = my_seat % 2;

    let stats: [RolloutWelford; 40] = (0..n_worlds)
        .into_par_iter()
        .fold(
            || [RolloutWelford::default(); 40],
            |mut acc, world_idx| {
                let local_hands = sampler.sample(&mut world_seed(seed, world_idx));

                for i in 0..legal_count {
                    let m = legal_moves[i];
                    let mut g = *game;
                    g.state.hands = local_hands;
                    g.play_card_rollout(m);
                    while g.state.trick_number < 10 {
                        let s = g.state.current_player;
                        let c = select_card(&g, s);
                        g.play_card_rollout(c);
                    }
                    let score = if ego_team == 0 {
                        g.state.team_02_score
                    } else {
                        g.state.team_13_score
                    };
                    acc[m as usize].update_score(score);
                }
                acc
            },
        )
        .reduce(
            || [RolloutWelford::default(); 40],
            |mut a, b| {
                for i in 0..40 {
                    a[i].merge(&b[i]);
                }
                a
            },
        );

    let mut out = Vec::with_capacity(legal_count);
    for i in 0..legal_count {
        let m = legal_moves[i];
        out.push(stats[m as usize].to_move_stats(m));
    }
    out
}

/// Serial twin of [`solve_pimc_rollout_stats`] safe to call inside an outer Rayon loop.
pub fn solve_pimc_rollout_stats_serial(
    game: &crate::simulator::SuecaSimulatorGame,
    n_worlds: usize,
    seed: u64,
) -> Vec<PimcMoveStats> {
    solve_pimc_rollout_stats_serial_with_policy(
        game,
        n_worlds,
        seed,
        RolloutPolicy::HeuristicCurrent,
    )
}

/// Serial PIMC rollout statistics using the selected policy in sampled worlds.
pub fn solve_pimc_rollout_stats_serial_with_policy(
    game: &crate::simulator::SuecaSimulatorGame,
    n_worlds: usize,
    seed: u64,
    policy: RolloutPolicy,
) -> Vec<MoveRolloutStats> {
    if policy == RolloutPolicy::HeuristicCurrent {
        return rollout_stats_serial(game, n_worlds, seed, select_card_heuristic, false);
    }
    rollout_stats_serial(
        game,
        n_worlds,
        seed,
        |game, seat| select_card_with_policy(game, seat, policy),
        false,
    )
}

/// Historical serial rollout statistics using the backtracking and LCG sampler.
pub fn solve_pimc_rollout_stats_serial_legacy_with_policy(
    game: &crate::simulator::SuecaSimulatorGame,
    n_worlds: usize,
    seed: u64,
    policy: RolloutPolicy,
) -> Vec<MoveRolloutStats> {
    if policy == RolloutPolicy::HeuristicCurrent {
        return rollout_stats_serial(game, n_worlds, seed, select_card_heuristic, true);
    }
    rollout_stats_serial(
        game,
        n_worlds,
        seed,
        |game, seat| select_card_with_policy(game, seat, policy),
        true,
    )
}

fn rollout_stats_serial(
    game: &crate::simulator::SuecaSimulatorGame,
    n_worlds: usize,
    seed: u64,
    select_card: impl Fn(&crate::simulator::SuecaSimulatorGame, u8) -> u8,
    legacy: bool,
) -> Vec<PimcMoveStats> {
    let my_seat = game.state.current_player;
    let my_hand = game.state.hands[my_seat as usize];

    let legal_mask = game.state.legal_moves();
    let mut legal_moves = [0u8; 10];
    let mut legal_count = 0usize;
    let mut t = legal_mask;
    while t != 0 {
        legal_moves[legal_count] = t.trailing_zeros() as u8;
        legal_count += 1;
        t &= t - 1;
    }
    if legal_count == 0 {
        return Vec::new();
    }
    if legal_count == 1 {
        return vec![PimcMoveStats {
            card: legal_moves[0],
            worlds: 0,
            points_ev: 0.0,
            points_se: 0.0,
            strict_win_prob: 0.0,
            tie_prob: 0.0,
            match_points_ev: 0.0,
        }];
    }

    let all_hands =
        game.state.hands[0] | game.state.hands[1] | game.state.hands[2] | game.state.hands[3];
    let unknown_mask = all_hands & !my_hand;
    let mut unknown_cards = [0u8; 40];
    let mut num_unknowns = 0usize;
    let mut u = unknown_mask;
    while u != 0 {
        unknown_cards[num_unknowns] = u.trailing_zeros() as u8;
        num_unknowns += 1;
        u &= u - 1;
    }
    let unknown_slice = &unknown_cards[..num_unknowns];

    let target_sizes = game.state.hands.map(|hand| hand.count_ones() as u8);
    let voids = game.voids;
    let ego_team = my_seat % 2;
    let sampler = if legacy {
        None
    } else {
        let Some(sampler) = ExactWorldSampler::new(
            my_seat, my_hand, unknown_slice, voids, target_sizes.map(usize::from),
        ) else {
            return legal_moves[..legal_count]
                .iter()
                .map(|&card| RolloutWelford::default().to_move_stats(card))
                .collect();
        };
        Some(sampler)
    };

    let mut stats: [RolloutWelford; 40] = [RolloutWelford::default(); 40];
    for world_idx in 0..n_worlds {
        let mut local_seed = world_seed(seed, world_idx);
        let local_hands = if let Some(sampler) = &sampler {
            sampler.sample(&mut local_seed)
        } else {
            let mut hands = [0; 4];
            let sampled = (0..10).any(|_| {
                sample_world_legacy(
                    my_seat, my_hand, unknown_slice, voids, target_sizes, &mut hands, &mut local_seed,
                )
            });
            if !sampled {
                continue;
            }
            hands
        };

        for i in 0..legal_count {
            let m = legal_moves[i];
            let mut g = *game;
            g.state.hands = local_hands;
            g.play_card_rollout(m);
            while g.state.trick_number < 10 {
                let s = g.state.current_player;
                let c = select_card(&g, s);
                g.play_card_rollout(c);
            }
            let score = if ego_team == 0 {
                g.state.team_02_score
            } else {
                g.state.team_13_score
            };
            stats[m as usize].update_score(score);
        }
    }

    let mut out = Vec::with_capacity(legal_count);
    for i in 0..legal_count {
        let m = legal_moves[i];
        out.push(stats[m as usize].to_move_stats(m));
    }
    out
}

/// Flat Monte-Carlo PIMC with Elite (HeuristicBot) playouts.
/// Returns expected card points and SE per legal move.
pub fn solve_pimc_rollout(
    game: &crate::simulator::SuecaSimulatorGame,
    n_worlds: usize,
    seed: u64,
) -> Vec<PimcResult> {
    solve_pimc_rollout_stats(game, n_worlds, seed)
        .into_iter()
        .map(|s| PimcResult {
            card: s.card,
            ev: s.points_ev,
            std_error: s.points_se,
        })
        .collect()
}

/// Serial twin of [`solve_pimc_rollout`] safe to call inside an already-parallel rayon region.
pub fn solve_pimc_rollout_serial(
    game: &crate::simulator::SuecaSimulatorGame,
    n_worlds: usize,
    seed: u64,
) -> Vec<PimcResult> {
    solve_pimc_rollout_stats_serial(game, n_worlds, seed)
        .into_iter()
        .map(|s| PimcResult {
            card: s.card,
            ev: s.points_ev,
            std_error: s.points_se,
        })
        .collect()
}

/// Evaluates the Expected Value (EV) of each legal move using PIMC.
/// Returns per-move EV scores with standard errors from Welford variance tracking.
/// Thread-safe and parallelized using Rayon.
#[allow(clippy::too_many_arguments)]
pub fn solve_pimc(
    my_seat: u8,
    my_hand: u64,
    played_cards: u64,
    voids: [u8; 4],
    target_sizes: [u8; 4],
    trump: u8,
    led_suit: u8,
    current_trick_cards: &[u8], // cards played in the current trick
    current_player: u8,
    current_trick_winner: u8,
    current_trick_best_card: u8,
    team_scores: [u8; 2],
    trick_number: u8,
    n_worlds: usize,
    search_depth: u8,
    seed: u64,
    diff_mode: bool,
    fixed_worlds: Option<usize>,
) -> Vec<PimcResult> {
    let effective_worlds = fixed_worlds.unwrap_or(n_worlds);
    // 1. Determine legal moves for the player
    let mut legal_moves = [0u8; 10];
    let mut legal_count = 0;

    let suit_mask = 0x3FFu64 << (led_suit * 10);
    let suited = if led_suit < 4 { my_hand & suit_mask } else { 0 };
    let moves_mask = if suited != 0 { suited } else { my_hand };

    let mut temp = moves_mask;
    while temp != 0 {
        legal_moves[legal_count] = temp.trailing_zeros() as u8;
        legal_count += 1;
        temp &= temp - 1;
    }

    if legal_count == 0 {
        return Vec::new();
    }
    if legal_count == 1 {
        return vec![PimcResult {
            card: legal_moves[0],
            ev: 0.0,
            std_error: 0.0,
        }];
    }

    // Pre-calculate target hand sizes for the remaining players.
    // If a player has already played in the current trick, their target size
    // is already 1 less than their hand size before the trick.
    // We expect the caller (Python) to pass the correct target_sizes.

    // 2. Build the unknown card pool once (invariant across worlds)
    let known_mask = my_hand | played_cards;
    let mut unknown_cards = [0u8; 40];
    let mut num_unknowns = 0usize;
    for c in 0..40 {
        if (known_mask & (1u64 << c)) == 0 {
            unknown_cards[num_unknowns] = c;
            num_unknowns += 1;
        }
    }
    let unknown_slice = &unknown_cards[..num_unknowns];

    let Some(sampler) = ExactWorldSampler::new(
        my_seat, my_hand, unknown_slice, voids, target_sizes.map(usize::from),
    ) else {
        return Vec::new();
    };

    // 3. Batch-process worlds with paired-difference Welford tracking.
    //    After each batch: significance exit (paired SE confirms best move is better)
    //    AND futility exit (projected gap at full worlds is too small to matter).
    //
    //    Paired comparison: within each world, all legal moves are evaluated on the
    //    same sampled world, so between-world variance cancels out of move comparisons.
    //    Tracking the Welford on (best_ev - second_best_ev) per world gives tighter SE
    //    than sqrt(SE_best² + SE_second²) which assumes independence.
    const BATCH_SIZE: usize = 50;
    const MIN_WORLDS_FOR_EARLY_EXIT: usize = 50;
    const CONFIDENCE_Z: f64 = 2.0; // ~95% confidence
    const FUTILITY_Z: f64 = 2.0;
    const MIN_MEANINGFUL_GAP: f64 = 0.5; // Sueca points — below this, EV delta is noise

    // Per-move Welford statistics: online mean + M2 for variance estimation.
    // Parallel merge via Chan et al. formula — numerically stable across batches.
    #[derive(Clone, Copy, Default)]
    struct MoveWelford {
        count: u32,
        mean: f64,
        m2: f64, // sum of squared differences from the mean
    }

    impl MoveWelford {
        fn update(&mut self, value: f64) {
            self.count += 1;
            let delta = value - self.mean;
            self.mean += delta / self.count as f64;
            let delta2 = value - self.mean;
            self.m2 += delta * delta2;
        }

        fn merge_parallel(&mut self, other: &MoveWelford) {
            if other.count == 0 {
                return;
            }
            if self.count == 0 {
                *self = *other;
                return;
            }
            let total = self.count + other.count;
            let delta = other.mean - self.mean;
            self.mean = (self.count as f64 * self.mean + other.count as f64 * other.mean)
                / total as f64;
            self.m2 += other.m2
                + delta * delta * (self.count as f64 * other.count as f64) / total as f64;
            self.count = total;
        }

        fn variance(&self) -> f64 {
            if self.count < 2 {
                0.0
            } else {
                self.m2 / (self.count - 1) as f64
            }
        }

        fn std_error(&self) -> f64 {
            if self.count == 0 {
                f64::INFINITY
            } else {
                (self.variance() / self.count as f64).sqrt()
            }
        }

        /// Project what the SE would be at `target_samples` total worlds,
        /// assuming current variance is representative.
        fn projected_se_at(&self, target_samples: usize) -> f64 {
            if self.count < 2 {
                return f64::INFINITY;
            }
            (self.variance() / target_samples as f64).sqrt()
        }
    }

    // Per-world result: per-move Welford partials + raw (card, EV) pairs for paired-diff
    struct WorldResult {
        welfords: [MoveWelford; 40],
        card_evs: [(u8, f64); 10], // up to 10 legal moves per Sueca hand
        ev_count: u8,
    }

    // Running Welford statistics across all batches (indexed by card id 0..40)
    let mut running = [MoveWelford::default(); 40];
    // Paired-difference Welford: tracks (best_ev - second_best_ev) per world.
    // CRITICAL: reset whenever the best/second-best card pair changes, because
    // mixing samples of (A-B) with (C-A) describes no actual pair of moves.
    let mut paired_diff = MoveWelford::default();

    // Track best/second card identities for paired-diff validity.
    // When the pair changes, paired_diff is reset from the current batch.
    let mut prev_best_card: u8 = 40;
    let mut prev_second_card: u8 = 40;

    let mut batch_start = 0;
    while batch_start < n_worlds {
        let batch_end = (batch_start + BATCH_SIZE).min(effective_worlds);

        // Process this batch in parallel — each world returns per-move Welford + raw EVs
        let batch_results: Vec<WorldResult> = (batch_start..batch_end)
            .into_par_iter()
            .map(|world_idx| {
                let mut welfords = [MoveWelford::default(); 40];
                let mut card_evs = [(0u8, 0.0f64); 10];
                let mut ev_count = 0u8;

                let local_hands = sampler.sample(&mut world_seed(seed, world_idx));

                // Pre-compute invariants once per world (GameState is Copy)
                let mut base_trick_points = 0u8;
                for &c in current_trick_cards {
                    base_trick_points += crate::engine::CARD_POINTS[c as usize];
                }

                let mut base_game = GameState::new(local_hands, trump, current_player);
                base_game.set_led_suit(led_suit);
                base_game.current_trick_winner = current_trick_winner;
                base_game.current_trick_best_card = current_trick_best_card;
                base_game.cards_played_in_trick = current_trick_cards.len() as u8;
                base_game.team_02_score = team_scores[0];
                base_game.team_13_score = team_scores[1];
                base_game.trick_number = trick_number;

                THREAD_TT.with(|tt_cell| {
                    let mut tt = tt_cell.borrow_mut();
                    tt.next_generation();
                    // Stack-allocated killer tables (128 bytes total)
                    let mut killer_a = [40u8; 64];
                    let mut killer_b = [40u8; 64];

                    for i in 0..legal_count {
                        let m = legal_moves[i];
                        let mut sim_game = base_game;
                        let mut trick_points = base_trick_points;

                        sim_game.play_card_and_resolve(m, &mut trick_points);

                        let plies_left = if trick_number >= 6 {
                            40u8
                        } else {
                            search_depth * 4
                        };
                        let val = alpha_beta(
                            &mut sim_game,
                            -1000,
                            1000,
                            plies_left,
                            &mut tt,
                            &mut trick_points,
                            &mut killer_a,
                            &mut killer_b,
                        );
                        welfords[m as usize].update(val as f64);
                        if (ev_count as usize) < 10 {
                            card_evs[ev_count as usize] = (m, val as f64);
                            ev_count += 1;
                        }
                    }
                });

                WorldResult { welfords, card_evs, ev_count }
            })
            .collect();

        // Merge batch results into running per-move statistics
        for wr in &batch_results {
            for card in 0..40 {
                if wr.welfords[card].count > 0 {
                    running[card].merge_parallel(&wr.welfords[card]);
                }
            }
        }

        // Re-determine best and second-best cards from updated running means
        let (best_card, second_card) = {
            let mut best = legal_moves[0];
            let mut best_mean = running[best as usize].mean;
            for i in 1..legal_count {
                let m = legal_moves[i];
                let mean = running[m as usize].mean;
                if mean > best_mean {
                    best_mean = mean;
                    best = m;
                }
            }

            let mut second = best; // fallback if only 1 legal move
            let mut second_mean = f64::NEG_INFINITY;
            for i in 0..legal_count {
                let m = legal_moves[i];
                if m != best {
                    let mean = running[m as usize].mean;
                    if mean > second_mean {
                        second_mean = mean;
                        second = m;
                    }
                }
            }
            (best, second)
        };

        // ── Paired-difference Welford with leader-change detection ──
        // If the best/second pair changed since the last batch, reset the
        // paired accumulator. Mixing (A-B) with (C-A) produces a mean and
        // variance that describe no actual pair of moves.
        let leaders_changed = best_card != prev_best_card || second_card != prev_second_card;
        if leaders_changed {
            paired_diff = MoveWelford::default();
            prev_best_card = best_card;
            prev_second_card = second_card;
        }

        // Accumulate paired differences for this batch from per-world EVs
        if second_card != best_card {
            let mut batch_paired = MoveWelford::default();
            for wr in &batch_results {
                let mut world_best_ev = f64::NEG_INFINITY;
                let mut world_second_ev = f64::NEG_INFINITY;
                for i in 0..(wr.ev_count as usize) {
                    let (card, ev) = wr.card_evs[i];
                    if card == best_card {
                        world_best_ev = ev;
                    } else if card == second_card {
                        world_second_ev = ev;
                    }
                }
                if world_best_ev > f64::NEG_INFINITY && world_second_ev > f64::NEG_INFINITY {
                    batch_paired.update(world_best_ev - world_second_ev);
                }
            }
            paired_diff.merge_parallel(&batch_paired);
        }

        // ── Early termination checks (using paired SE) ──
        // In diff mode, skip early termination to eliminate stopping variance.
        if !diff_mode && batch_end >= MIN_WORLDS_FOR_EARLY_EXIT && paired_diff.count >= 2 {
            let paired_mean = paired_diff.mean;
            let paired_se = paired_diff.std_error();

            // Significance exit: best move is clearly better
            if paired_mean > CONFIDENCE_Z * paired_se {
                break;
            }

            // Futility exit: project paired SE to full world budget
            let projected_se = paired_diff.projected_se_at(effective_worlds);
            let projected_lower = (paired_mean - FUTILITY_Z * projected_se).max(0.0);
            if projected_lower < MIN_MEANINGFUL_GAP {
                return Vec::new();
            }
        }

        batch_start = batch_end;
    }

    // Build final results from running Welford statistics
    let mut results = Vec::with_capacity(legal_count);
    for i in 0..legal_count {
        let m = legal_moves[i];
        let stats = &running[m as usize];
        results.push(PimcResult {
            card: m,
            ev: if stats.count > 0 { stats.mean } else { 0.0 },
            std_error: stats.std_error(),
        });
    }

    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    const MULTIVOID_CARDS: [u8; 8] = [0, 1, 2, 10, 11, 12, 20, 21];
    const MULTIVOID_VOIDS: [u8; 4] = [0b0100, 0b0001, 0b0010, 0];
    const MULTIVOID_SIZES: [usize; 4] = [3, 2, 3, 0];

    fn chi_squared(counts: impl Iterator<Item = usize>, draws: usize, outcomes: usize) -> f64 {
        let expected = draws as f64 / outcomes as f64;
        counts
            .map(|count| (count as f64 - expected).powi(2) / expected)
            .sum()
    }

    fn assert_within_four_sigma(count: usize, draws: usize, probability: f64) {
        let expected = draws as f64 * probability;
        let sigma = (expected * (1.0 - probability)).sqrt();
        assert!(
            (count as f64 - expected).abs() <= 4.0 * sigma,
            "observed {count}, expected {expected} ± {}",
            4.0 * sigma,
        );
    }

    #[test]
    fn test_exact_sampler_opening_30_cards_count() {
        let unknown: Vec<_> = (0..30).collect();
        let my_hand = 0x3ff << 30;
        let sampler = ExactWorldSampler::new(3, my_hand, &unknown, [0; 4], [10; 4]).unwrap();
        assert_eq!(sampler.total_worlds(), 5_550_996_791_340);
    }

    #[test]
    fn test_exact_sampler_astra_6card_constrained_uniformity() {
        let unknown = [0, 1, 2, 3, 4, 10];
        let voids = [0, 0, 1 << 1, 0];
        let sizes = [2, 2, 2, 0];
        let sampler = ExactWorldSampler::new(3, 0, &unknown, voids, sizes).unwrap();
        assert_eq!(sampler.total_worlds(), 60);
        assert_eq!(sampler.exact_public_marginals()[10], [0.5, 0.5, 0.0, 0.0]);

        let mut legacy_counts = [0; 3];
        for mut seed in 0..1_000 {
            let mut hands = [0; 4];
            assert!(sample_world_legacy(
                3,
                0,
                &unknown,
                voids,
                sizes.map(|size| size as u8),
                &mut hands,
                &mut seed,
            ));
            let owner = hands
                .iter()
                .position(|&hand| hand & (1 << 10) != 0)
                .unwrap();
            legacy_counts[owner] += 1;
        }
        assert_eq!(legacy_counts, [1_000, 0, 0]);

        assert_six_card_uniformity(&sampler, unknown, 10, 60_000, [0.5, 0.5, 0.0], 100.0);
    }

    #[test]
    fn test_exact_sampler_6card_unrestricted_uniformity() {
        let unknown = [0, 1, 2, 3, 4, 5];
        let sampler = ExactWorldSampler::new(3, 0, &unknown, [0; 4], [2, 2, 2, 0]).unwrap();
        assert_eq!(sampler.total_worlds(), 90);
        let third = 1.0 / 3.0;
        assert_eq!(
            sampler.exact_public_marginals()[0],
            [third, third, third, 0.0]
        );
        assert_six_card_uniformity(&sampler, unknown, 0, 90_000, [third; 3], 140.0);
    }

    fn assert_six_card_uniformity(
        sampler: &ExactWorldSampler,
        unknown: [u8; 6],
        card: u8,
        draws: usize,
        probabilities: [f64; 3],
        chi_squared_limit: f64,
    ) {
        let mut frequencies = BTreeMap::new();
        let mut seat_counts = [0; 3];
        let unknown_mask = unknown.into_iter().fold(0, |mask, card| mask | (1 << card));
        for mut seed in 0..draws as u64 {
            let hands = sampler.sample(&mut seed);
            assert_eq!(hands.map(u64::count_ones), [2, 2, 2, 0]);
            assert_eq!(
                hands.into_iter().fold(0, |all, hand| all | hand),
                unknown_mask
            );
            *frequencies.entry(hands).or_insert(0) += 1;
            let owner = hands
                .iter()
                .position(|&hand| hand & (1 << card) != 0)
                .unwrap();
            seat_counts[owner] += 1;
        }
        assert_eq!(frequencies.len() as u64, sampler.total_worlds());
        let chi = chi_squared(frequencies.values().copied(), draws, frequencies.len());
        assert!(chi < chi_squared_limit, "chi-squared = {chi}");
        for (count, probability) in seat_counts.into_iter().zip(probabilities) {
            assert_within_four_sigma(count, draws, probability);
        }
    }

    #[test]
    fn test_exact_sampler_multivoid_matches_bruteforce() {
        let sampler =
            ExactWorldSampler::new(3, 0, &MULTIVOID_CARDS, MULTIVOID_VOIDS, MULTIVOID_SIZES)
                .unwrap();
        let mut frequencies = BTreeMap::new();
        let mut owner_counts = [[0; 4]; 40];
        for mut assignment in 0..3_usize.pow(MULTIVOID_CARDS.len() as u32) {
            let mut hands = [0u64; 4];
            let owners = MULTIVOID_CARDS.map(|_| {
                let seat = assignment % 3;
                assignment /= 3;
                seat
            });
            for (card, seat) in MULTIVOID_CARDS.into_iter().zip(owners) {
                hands[seat] |= 1 << card;
            }
            if hands.map(|hand| hand.count_ones() as usize) != MULTIVOID_SIZES
                || MULTIVOID_CARDS.into_iter().zip(owners).any(|(card, seat)| {
                    MULTIVOID_VOIDS[seat] & (1 << crate::engine::CARD_SUIT[card as usize]) != 0
                })
            {
                continue;
            }
            assert_eq!(frequencies.insert(hands, 0), None);
            for (card, seat) in MULTIVOID_CARDS.into_iter().zip(owners) {
                owner_counts[card as usize][seat] += 1;
            }
        }

        let legal_deals = frequencies.len();
        assert_eq!(legal_deals, 28);
        assert_eq!(sampler.total_worlds(), legal_deals as u64);
        let marginals = sampler.exact_public_marginals();
        for (row, counts) in marginals.into_iter().zip(owner_counts) {
            for (actual, count) in row.into_iter().zip(counts) {
                assert!((actual - count as f64 / legal_deals as f64).abs() <= 1e-12);
            }
        }
        let draws = 50_000;
        for mut seed in 0..draws as u64 {
            let hands = sampler.sample(&mut seed);
            *frequencies.get_mut(&hands).expect("sampled illegal world") += 1;
        }
        assert!(frequencies.values().all(|&count| count > 0));
        let chi = chi_squared(frequencies.values().copied(), draws, legal_deals);
        assert!(chi < 55.0, "chi-squared = {chi} (27 df)");
    }

    #[test]
    fn test_exact_sampler_seat_and_suit_permutation_invariance() {
        let original =
            ExactWorldSampler::new(3, 0, &MULTIVOID_CARDS, MULTIVOID_VOIDS, MULTIVOID_SIZES)
                .unwrap();
        let identity = [0, 1, 2, 3];
        for (seats, suits) in [([2, 3, 1, 0], identity), (identity, [2, 0, 3, 1])] {
            let permute_card = |card: u8| 10 * suits[usize::from(card / 10)] as u8 + card % 10;
            let permuted_cards = MULTIVOID_CARDS.map(permute_card);
            let mut voids = [0; 4];
            let mut sizes = [0; 4];
            for (old, new) in seats.into_iter().enumerate() {
                sizes[new] = MULTIVOID_SIZES[old];
                for (old_suit, new_suit) in suits.into_iter().enumerate() {
                    voids[new] |= ((MULTIVOID_VOIDS[old] >> old_suit) & 1) << new_suit;
                }
            }
            let permuted =
                ExactWorldSampler::new(seats[3] as u8, 0, &permuted_cards, voids, sizes).unwrap();
            assert_eq!(permuted.total_worlds(), original.total_worlds());
            let before = original.exact_public_marginals();
            let after = permuted.exact_public_marginals();
            for card in 0..40 {
                for (old, new) in seats.into_iter().enumerate() {
                    assert!(
                        (before[card as usize][old] - after[permute_card(card) as usize][new])
                            .abs()
                            <= 1e-12
                    );
                }
            }
        }
    }

    #[test]
    fn test_sample_world_simple() {
        // Player 0 hand: 10 hearts
        let mut my_hand = 0u64;
        for r in 0..10 {
            my_hand |= 1u64 << r /* Hearts (suit 0) */; // Hearts
        }

        let played_cards = 0u64;
        let voids = [0u8; 4];
        let target_sizes = [10, 10, 10, 10];

        // Build unknown card pool
        let known_mask = my_hand | played_cards;
        let mut unknown_cards = [0u8; 40];
        let mut n = 0;
        for c in 0..40 {
            if (known_mask & (1u64 << c)) == 0 {
                unknown_cards[n] = c;
                n += 1;
            }
        }

        let mut hands_out = [0u64; 4];
        let mut seed = 42u64;

        let ok = sample_world(
            0,
            my_hand,
            &unknown_cards[..n],
            voids,
            target_sizes,
            &mut hands_out,
            &mut seed,
        );

        assert!(ok);
        // Player 0 has my_hand
        assert_eq!(hands_out[0], my_hand);
        // All players have 10 cards
        for i in 0..4 {
            assert_eq!(hands_out[i].count_ones(), 10);
        }
        // Total cards is 40
        let total = hands_out[0] | hands_out[1] | hands_out[2] | hands_out[3];
        assert_eq!(total.count_ones(), 40);
        assert_eq!(total, 0xFFFFFFFFFFu64); // all 40 cards accounted for
    }

    #[test]
    fn test_sample_world_void_constraint() {
        // Player 0 hand: 10 hearts
        let mut my_hand = 0u64;
        for r in 0..10 {
            my_hand |= 1u64 << r /* Hearts (suit 0) */; // Hearts
        }

        let played_cards = 0u64;
        // Player 1 is void in Diamonds (suit 1)
        let mut voids = [0u8; 4];
        voids[1] = 1 << 1; // Diamonds void

        let target_sizes = [10, 10, 10, 10];

        // Build unknown card pool
        let known_mask = my_hand | played_cards;
        let mut unknown_cards = [0u8; 40];
        let mut n = 0;
        for c in 0..40 {
            if (known_mask & (1u64 << c)) == 0 {
                unknown_cards[n] = c;
                n += 1;
            }
        }

        let mut hands_out = [0u64; 4];
        let mut seed = 42u64;

        let ok = sample_world(
            0,
            my_hand,
            &unknown_cards[..n],
            voids,
            target_sizes,
            &mut hands_out,
            &mut seed,
        );
        assert!(ok);

        // Diamonds mask: 10..19 (bits 10 to 19)
        let diamonds_mask = 0x3FFu64 << 10;
        // Player 1 should not have any diamonds
        assert_eq!(hands_out[1] & diamonds_mask, 0);
    }

    #[test]
    fn test_solve_pimc_simple() {
        // Player 0 hand: Hearts Ace (9), Hearts 7 (8), 8 other cards (10..17)
        let mut my_hand = (1u64 << 9) | (1u64 << 8);
        for c in 10..18 {
            my_hand |= 1u64 << c;
        }

        let played_cards = 0u64;
        let voids = [0u8; 4];
        let target_sizes = [10, 10, 10, 10];

        let evs = solve_pimc(
            0, // my_seat
            my_hand,
            played_cards,
            voids,
            target_sizes,
            0,      // trump Hearts
            0,      // led Hearts
            &[],    // current trick cards
            0,      // current player
            0,      // current trick winner
            40,     // trick best card (none)
            [0, 0], // team scores
            0,      // trick number
            5,      // n_worlds
            1,      // search depth (tricks)
            123,    // seed
            false,
            None,
        );

        assert!(!evs.is_empty());
        // Since we had legal moves, we should have evs computed for all legal moves of led suit
        // Hearts Ace and 7 are legal moves because Hearts led
        let heart_moves: Vec<u8> = evs
            .iter()
            .map(|r| r.card)
            .filter(|&m| crate::engine::CARD_SUIT[m as usize] == 0)
            .collect();
        assert!(heart_moves.contains(&9));
        assert!(heart_moves.contains(&8));
    }

    /// Optimization #1: splitmix64 seed derivation must produce deterministic,
    /// reproducible worlds from a given base seed.
    #[test]
    fn test_splitmix64_seed_determinism() {
        let my_hand = (1u64 << 0)
            | (1u64 << 1)
            | (1u64 << 2)
            | (1u64 << 3)
            | (1u64 << 4)
            | (1u64 << 5)
            | (1u64 << 6)
            | (1u64 << 7)
            | (1u64 << 8)
            | (1u64 << 9);
        let voids = [0u8; 4];
        let target_sizes = [10, 10, 10, 10];

        // Run solve_pimc twice with the same seed — results must be identical
        let evs1 = solve_pimc(
            0,
            my_hand,
            0,
            voids,
            target_sizes,
            0,
            0,
            &[],
            0,
            0,
            40,
            [0, 0],
            0,
            10,
            1,
            42,
            false,
            None,
        );
        let evs2 = solve_pimc(
            0,
            my_hand,
            0,
            voids,
            target_sizes,
            0,
            0,
            &[],
            0,
            0,
            40,
            [0, 0],
            0,
            10,
            1,
            42,
            false,
            None,
        );

        assert_eq!(evs1.len(), evs2.len());
        for (r1, r2) in evs1.iter().zip(evs2.iter()) {
            assert_eq!(r1.card, r2.card, "Move mismatch at same seed");
            assert!(
                (r1.ev - r2.ev).abs() < 1e-9,
                "EV mismatch at same seed: {} vs {}",
                r1.ev,
                r2.ev
            );
        }
    }

    /// Optimization #1: different seeds must produce potentially different
    /// EV scores (seeds are not accidentally collapsed).
    #[test]
    fn test_splitmix64_seed_diversity() {
        let my_hand = (1u64 << 0)
            | (1u64 << 1)
            | (1u64 << 2)
            | (1u64 << 3)
            | (1u64 << 4)
            | (1u64 << 5)
            | (1u64 << 6)
            | (1u64 << 7)
            | (1u64 << 8)
            | (1u64 << 9);
        let voids = [0u8; 4];
        let target_sizes = [10, 10, 10, 10];

        // With enough worlds, different seeds should yield numerically distinct EVs
        let evs_a = solve_pimc(
            0,
            my_hand,
            0,
            voids,
            target_sizes,
            0,
            0,
            &[],
            0,
            0,
            40,
            [0, 0],
            0,
            50,
            1,
            100,
            false,
            None,
        );
        let evs_b = solve_pimc(
            0,
            my_hand,
            0,
            voids,
            target_sizes,
            0,
            0,
            &[],
            0,
            0,
            40,
            [0, 0],
            0,
            50,
            1,
            999,
            false,
            None,
        );

        assert!(!evs_a.is_empty());
        assert!(!evs_b.is_empty());
        // With 50 worlds and different seeds, EVs should differ for at least one move
        let mut any_different = false;
        for (r_a, r_b) in evs_a.iter().zip(evs_b.iter()) {
            if (r_a.ev - r_b.ev).abs() > 1e-9 {
                any_different = true;
                break;
            }
        }
        assert!(
            any_different,
            "Different seeds should produce different EV estimates"
        );
    }

    /// Optimization #2: invariant code motion — base GameState is copied per-move,
    /// so each move evaluation starts from the identical pre-move state.
    #[test]
    fn test_invariant_base_state_is_not_mutated() {
        // Set up a simple deal: player 0 has all hearts, others share remaining cards
        let mut my_hand = 0u64;
        for r in 0..10 {
            my_hand |= 1u64 << r /* Hearts (suit 0) */;
        }
        let voids = [0u8; 4];
        let target_sizes = [10, 10, 10, 10];

        let evs = solve_pimc(
            0,
            my_hand,
            0,
            voids,
            target_sizes,
            0,
            0,
            &[],
            0,
            0,
            40,
            [0, 0],
            0,
            10,
            1,
            42,
            false,
            None,
        );

        // Every legal move must appear exactly once in the output
        assert!(!evs.is_empty());
        let mut seen = std::collections::HashSet::new();
        for r in &evs {
            assert!(
                seen.insert(r.card),
                "Move {} appears multiple times — base state was mutated between iterations",
                r.card
            );
        }
        // All legal hearts cards should be present (player 0 has all 10 hearts)
        assert_eq!(evs.len(), 10, "Should have 10 legal moves (all hearts)");
    }

    /// Optimization #3: MRV heuristic — constrained cards (where a hidden player
    /// is void in that suit) must appear before unconstrained cards in the shuffled
    /// array, ensuring backtracking fails fast.
    #[test]
    fn test_mrv_constrained_cards_first() {
        // Player 0 hand: 5 hearts + 5 diamonds
        let mut my_hand = 0u64;
        for r in 0..5 {
            my_hand |= 1u64 << r /* Hearts (suit 0) */; // Hearts 0-4
            my_hand |= 1u64 << (1 * 10 + r); // Diamonds 0-4
        }

        // Player 1 is void in hearts, player 2 is void in diamonds
        let mut voids = [0u8; 4];
        voids[1] = 1; // Player 1 void in hearts (suit 0)
        voids[2] = 1 << 1; // Player 2 void in diamonds (suit 1)

        // target_sizes: how many cards each player must end up with (10 each)
        let target_sizes = [10, 10, 10, 10];

        // Build unknown card pool (cards not in my_hand)
        let known_mask = my_hand;
        let mut unknown_cards = [0u8; 40];
        let mut n = 0;
        for c in 0..40 {
            if (known_mask & (1u64 << c)) == 0 {
                unknown_cards[n] = c;
                n += 1;
            }
        }

        let mut hands_out = [0u64; 4];
        let mut seed = 42u64;

        // We can't directly inspect the shuffled array, but we can verify
        // that the constraint solver succeeds despite the voids, which
        // validates that constrained cards are prioritized correctly.
        let ok = sample_world(
            0,
            my_hand,
            &unknown_cards[..n],
            voids,
            target_sizes,
            &mut hands_out,
            &mut seed,
        );
        assert!(ok, "MRV partitioning must not break world sampling");

        // Player 1 must have zero hearts
        let hearts_mask = 0x3FFu64;
        assert_eq!(
            hands_out[1] & hearts_mask,
            0,
            "Player 1 must have no hearts (void constraint)"
        );
        // Player 2 must have zero diamonds
        let diamonds_mask = 0x3FFu64 << 10;
        assert_eq!(
            hands_out[2] & diamonds_mask,
            0,
            "Player 2 must have no diamonds (void constraint)"
        );

        // All players must have exactly 10 cards
        for s in 0..4 {
            assert_eq!(
                hands_out[s].count_ones(),
                10,
                "Player {} must have exactly 10 cards",
                s
            );
        }
    }

    /// Optimization #3: worlds with impossible void constraints must fail
    /// gracefully (not infinite-loop). The old shuffle might succeed by chance;
    /// MRV must still handle failure correctly.
    #[test]
    fn test_mrv_impossible_constraints_fail() {
        // Player 0 has 5 hearts + 5 diamonds. The remaining 5 hearts must go
        // to the 3 other players, but all 3 are void in hearts — impossible.
        let mut my_hand = 0u64;
        for r in 0..5 {
            my_hand |= 1u64 << r /* Hearts (suit 0) */; // 5 hearts
            my_hand |= 1u64 << (1 * 10 + r); // 5 diamonds
        }

        let mut voids = [0u8; 4];
        voids[1] = 1; // All 3 other players void in hearts
        voids[2] = 1;
        voids[3] = 1;

        // 20 unknown cards: remaining 5 hearts + 5 diamonds + 5 clubs + 5 spades
        // (player 0 already has 5 hearts + 5 diamonds = 10)
        let target_sizes = [10, 10, 10, 10];

        let known_mask = my_hand;
        let mut unknown_cards = [0u8; 40];
        let mut n = 0;
        for c in 0..40 {
            if (known_mask & (1u64 << c)) == 0 {
                unknown_cards[n] = c;
                n += 1;
            }
        }

        let mut hands_out = [0u64; 4];
        let mut seed = 42u64;

        // With MRV, this should fail quickly (constrained hearts can't be placed)
        // Try a few times — must never succeed
        let mut any_success = false;
        for _ in 0..20 {
            let mut local_seed = seed;
            seed = seed.wrapping_add(1);
            if sample_world(
                0,
                my_hand,
                &unknown_cards[..n],
                voids,
                target_sizes,
                &mut hands_out,
                &mut local_seed,
            ) {
                any_success = true;
                break;
            }
        }
        assert!(
            !any_success,
            "Impossible constraints (3 players void in same suit with cards remaining) must fail"
        );
    }

    // ───────────────────────── solve_pimc_rollout ─────────────────────────

    use crate::simulator::SuecaSimulatorGame;

    /// A valid 40-card deal: hands[i] = cards [10*i .. 10*i+10).
    fn deterministic_deal() -> [u64; 4] {
        let mut hands = [0u64; 4];
        for p in 0..4 {
            for r in 0..10 {
                hands[p] |= 1u64 << (p as u64 * 10 + r);
            }
        }
        hands
    }

    #[test]
    fn test_rollout_leading_scores_all_moves() {
        // Leading player (seat 0) has all 10 cards legal; each must get a bounded EV.
        let game = SuecaSimulatorGame::new(deterministic_deal(), /*trump*/ 0, /*first*/ 0);
        let res = solve_pimc_rollout(&game, /*n_worlds*/ 24, /*seed*/ 42);
        assert_eq!(res.len(), 10, "leading -> every hand card is a legal move");
        let mut seen = [false; 40];
        for r in &res {
            assert!(
                r.ev >= 0.0 && r.ev <= 120.0,
                "team score EV out of range: {}",
                r.ev
            );
            assert!(!seen[r.card as usize], "duplicate card {}", r.card);
            seen[r.card as usize] = true;
            // Returned card must be a card the leader actually holds.
            assert!(game.state.hands[0] & (1u64 << r.card) != 0);
        }
    }

    #[test]
    fn test_rollout_following_respects_legal_set() {
        // Seat 0 leads its lowest card; the next player (seat 3, counter-clockwise)
        // then chooses among ITS legal follow-suit moves only.
        let mut game = SuecaSimulatorGame::new(deterministic_deal(), 0, 0);
        let lead = game.state.legal_moves().trailing_zeros() as u8;
        game.play_card(lead);
        let follower = game.state.current_player;
        let legal = game.state.legal_moves();
        let res = solve_pimc_rollout(&game, 24, 7);
        assert_eq!(res.len(), legal.count_ones() as usize);
        for r in &res {
            assert!(
                legal & (1u64 << r.card) != 0,
                "card {} not in follower's legal set",
                r.card
            );
            assert!(game.state.hands[follower as usize] & (1u64 << r.card) != 0);
            assert!(r.ev >= 0.0 && r.ev <= 120.0);
        }
    }

    #[test]
    fn test_rollout_forced_single_move_in_endgame() {
        // Play the deal down with Elite until exactly one card remains per hand
        // (start of the last trick), then the leader has a single legal move.
        use crate::heuristic::select_card_heuristic;
        let mut game = SuecaSimulatorGame::new(deterministic_deal(), 0, 0);
        while !(game.state.trick_number == 9 && game.state.cards_played_in_trick == 0) {
            let s = game.state.current_player;
            let c = select_card_heuristic(&game, s);
            game.play_card(c);
        }
        assert_eq!(game.state.legal_moves().count_ones(), 1);
        let res = solve_pimc_rollout(&game, 8, 1);
        assert_eq!(res.len(), 1);
        assert_eq!(res[0].card, game.state.legal_moves().trailing_zeros() as u8);
    }

    #[test]
    fn test_net_match_points_tiers_and_symmetry() {
        assert_eq!(net_match_points(120), 4);
        assert_eq!(net_match_points(91), 2);
        assert_eq!(net_match_points(90), 1);
        assert_eq!(net_match_points(61), 1);
        assert_eq!(net_match_points(60), 0);
        assert_eq!(net_match_points(59), -1);
        assert_eq!(net_match_points(30), -1);
        assert_eq!(net_match_points(29), -2);
        assert_eq!(net_match_points(1), -2);
        assert_eq!(net_match_points(0), -4);
        for pts in 0..=120 {
            assert_eq!(net_match_points(pts) + net_match_points(120 - pts), 0);
        }
    }

    #[test]
    fn test_select_best_move_distinguishes_safe_win_vs_high_ev() {
        let safe = PimcMoveStats {
            card: 5,
            worlds: 100,
            points_ev: 61.0,
            points_se: 0.0,
            strict_win_prob: 1.0,
            tie_prob: 0.0,
            match_points_ev: 1.0,
        };
        let risky = PimcMoveStats {
            card: 9,
            worlds: 100,
            points_ev: 65.0,
            points_se: 2.5,
            strict_win_prob: 0.5,
            tie_prob: 0.0,
            match_points_ev: 0.5,
        };
        let capote_gamble = PimcMoveStats {
            card: 12,
            worlds: 100,
            points_ev: 66.0,
            points_se: 3.0,
            strict_win_prob: 0.7,
            tie_prob: 0.0,
            match_points_ev: 1.1,
        };
        let moves = [safe, risky, capote_gamble];
        assert_eq!(select_best_move(&moves, PimcObjective::CardPoints), Some(12));
        assert_eq!(select_best_move(&moves, PimcObjective::StrictWin), Some(5));
        assert_eq!(select_best_move(&moves, PimcObjective::NetMatchPoints), Some(12));
        assert_eq!(select_best_move(&[safe, risky], PimcObjective::CardPoints), Some(9));
        assert_eq!(select_best_move(&[safe, risky], PimcObjective::StrictWin), Some(5));
    }

    #[test]
    fn test_rollout_stats_parallel_matches_serial() {
        let game = SuecaSimulatorGame::new(deterministic_deal(), 0, 0);
        let par = solve_pimc_rollout_stats(&game, 32, 1337);
        let ser = solve_pimc_rollout_stats_serial(&game, 32, 1337);
        assert_eq!(par.len(), ser.len());
        for (a, b) in par.iter().zip(ser.iter()) {
            assert_eq!(a.card, b.card);
            assert_eq!(a.worlds, b.worlds);
            assert!((a.points_ev - b.points_ev).abs() < 1e-10);
            assert!((a.strict_win_prob - b.strict_win_prob).abs() < 1e-12);
            assert!((a.tie_prob - b.tie_prob).abs() < 1e-12);
            assert!((a.match_points_ev - b.match_points_ev).abs() < 1e-12);
        }
    }

    #[test]
    fn test_policy_aware_rollout_stats() {
        let mut rng = LcgRng::new(0x501CE);
        for seed in [42, 1337, 741852] {
            let state = crate::engine::tests::random_deal(&mut rng);
            let game = SuecaSimulatorGame::new(state.hands, state.trump, state.current_player);
            let legacy = solve_pimc_rollout_stats_serial(&game, 32, seed);
            let current = solve_pimc_rollout_stats_serial_with_policy(
                &game,
                32,
                seed,
                RolloutPolicy::HeuristicCurrent,
            );
            let parallel = solve_pimc_rollout_stats_with_policy(&game, 32, seed, RolloutPolicy::V2All);
            let serial =
                solve_pimc_rollout_stats_serial_with_policy(&game, 32, seed, RolloutPolicy::V2All);
            assert_eq!(legacy.len(), 10);
            assert_eq!(legacy.len(), current.len());
            assert_eq!(parallel.len(), serial.len());
            assert_eq!(serial.len(), legacy.len());
            let values = |stats: &PimcMoveStats| {
                [
                    stats.points_ev,
                    stats.points_se,
                    stats.strict_win_prob,
                    stats.tie_prob,
                    stats.match_points_ev,
                ]
            };
            for (a, b) in legacy.iter().zip(&current) {
                assert_eq!((a.card, a.worlds), (b.card, b.worlds));
                assert_eq!(values(a).map(f64::to_bits), values(b).map(f64::to_bits));
            }
            for (a, b) in parallel.iter().zip(&serial) {
                assert_eq!((a.card, a.worlds), (b.card, b.worlds));
                // The parallel Welford merge can round differently from serial updates.
                for (a, b) in values(a).into_iter().zip(values(b)) {
                    assert!((a - b).abs() < 1e-10, "{a} vs {b}");
                }
            }
        }
    }

    #[test]
    fn test_rollout_stats_with_voids_match_full_play() {
        use crate::engine::tests::random_deal;
        use crate::heuristic::select_card_heuristic;
        use crate::simulator::tests::assert_rollout_state_eq;

        const WORLDS: usize = 32;
        const TOLERANCE: f64 = 1e-10;
        let mut rng = LcgRng::new(0x501CE);

        for seed in [42u64, 1337] {
            let state = random_deal(&mut rng);
            let mut game = SuecaSimulatorGame::new(state.hands, state.trump, state.current_player);
            let mut mid_game = None;
            for ply in 0..32 {
                let seat = game.state.current_player;
                let hidden_void = game
                    .voids
                    .iter()
                    .enumerate()
                    .any(|(i, &voids)| i != seat as usize && voids != 0);
                if (17..24).contains(&ply)
                    && game.current_trick_len > 0
                    && hidden_void
                    && game.state.legal_moves().count_ones() > 1
                {
                    mid_game.get_or_insert(game);
                }
                game.play_card(select_card_heuristic(&game, seat));
            }

            for (stage, game) in [
                ("mid-game", mid_game.expect("mid-game fixture")),
                ("late-game", game),
            ] {
                let seat = game.state.current_player as usize;
                assert!(game
                    .voids
                    .iter()
                    .enumerate()
                    .any(|(i, &voids)| i != seat && voids != 0));
                let legal = game.state.legal_moves();
                assert!(legal.count_ones() > 1, "{stage}, seed {seed}");

                let parallel = solve_pimc_rollout_stats(&game, WORLDS, seed);
                let serial = solve_pimc_rollout_stats_serial(&game, WORLDS, seed);
                let target_sizes = game.state.hands.map(|hand| hand.count_ones() as u8);
                let my_hand = game.state.hands[seat];
                let unknown_mask =
                    game.state.hands.iter().fold(0, |all, hand| all | hand) & !my_hand;
                let unknown_cards: Vec<u8> = (0..40)
                    .filter(|&card| unknown_mask & (1u64 << card) != 0)
                    .collect();
                let legal_cards: Vec<u8> = (0..40)
                    .filter(|&card| legal & (1u64 << card) != 0)
                    .collect();
                let mut reference = vec![RolloutWelford::default(); legal_cards.len()];

                for world in 0..WORLDS {
                    let mut hands = [0; 4];
                    let mut world_seed =
                        seed.wrapping_add((world as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15));
                    assert!(
                        sample_world(
                            seat as u8,
                            my_hand,
                            &unknown_cards,
                            game.voids,
                            target_sizes,
                            &mut hands,
                            &mut world_seed
                        ),
                        "{stage}, seed {seed}, world {world}"
                    );

                    for (&opening_card, stats) in legal_cards.iter().zip(&mut reference) {
                        let mut full = game;
                        // Rebuild the full-play hash after replacing the hidden hands.
                        let mut sampled_state = GameState::new(hands, game.state.trump, seat as u8);
                        sampled_state.set_led_suit(game.state.led_suit);
                        full.state.hands = sampled_state.hands;
                        full.state.hash = sampled_state.hash;
                        let mut rollout = full;

                        full.play_card(opening_card);
                        rollout.play_card_rollout(opening_card);
                        let context =
                            format!("{stage}, seed {seed}, world {world}, card {opening_card}");
                        assert_rollout_state_eq(&full, &rollout, format_args!("{context}"));
                        while !full.state.is_terminal() {
                            let card = select_card_heuristic(&full, full.state.current_player);
                            let rollout_card =
                                select_card_heuristic(&rollout, rollout.state.current_player);
                            assert_eq!(card, rollout_card, "{context}");
                            full.play_card(card);
                            rollout.play_card_rollout(rollout_card);
                            assert_rollout_state_eq(&full, &rollout, format_args!("{context}"));
                        }
                        let scores = [full.state.team_02_score, full.state.team_13_score];
                        stats.update_score(scores[seat % 2]);
                    }
                }

                let reference: Vec<_> = reference
                    .iter()
                    .zip(legal_cards)
                    .map(|(stats, card)| stats.to_move_stats(card))
                    .collect();
                for actual in [&parallel, &serial] {
                    assert_eq!(actual.len(), reference.len(), "{stage}, seed {seed}");
                    for (a, b) in actual.iter().zip(&reference) {
                        assert_eq!(a.card, b.card, "{stage}, seed {seed}");
                        assert_eq!(a.worlds, WORLDS as u32, "{stage}, seed {seed}");
                        assert!(
                            (a.points_ev - b.points_ev).abs() < TOLERANCE
                                && (a.points_se - b.points_se).abs() < TOLERANCE,
                            "{stage}, seed {seed}: {a:?} vs {b:?}"
                        );
                        assert_eq!(a.strict_win_prob, b.strict_win_prob, "{stage}, seed {seed}");
                        assert_eq!(a.tie_prob, b.tie_prob, "{stage}, seed {seed}");
                        assert_eq!(a.match_points_ev, b.match_points_ev, "{stage}, seed {seed}");
                    }
                    for objective in [
                        PimcObjective::CardPoints,
                        PimcObjective::StrictWin,
                        PimcObjective::WinWithHalfTie,
                        PimcObjective::NetMatchPoints,
                    ] {
                        assert_eq!(
                            select_best_move(actual, objective),
                            select_best_move(&reference, objective),
                            "{stage}, seed {seed}, objective {objective:?}"
                        );
                    }
                }
            }
        }
    }
}
