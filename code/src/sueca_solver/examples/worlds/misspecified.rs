use rand::{Rng, SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use sueca_solver::pimc::solve_pimc_rollout_serial;
use sueca_solver::simulator::SuecaSimulatorGame;

use super::{
    CURRENT_POLICY, ChoiceComparison, Position, TIE_POINTS, eligible_moves, learned, play_legal,
    policy_card, random_deal, team_points,
};

const EPSILONS: [f64; 3] = [0.05, 0.15, 0.30];
const NOISE_RATE: f64 = 0.15;
const PIMC_WORLDS: usize = 16;
const FLOAT_TOL: f64 = 1e-12;

#[derive(Clone, Copy)]
enum TablePolicy {
    AllOld,
    Mixed([bool; 4]),
    NoisyCurrent,
    PimcRollout,
}

impl TablePolicy {
    fn select_card(self, game: &SuecaSimulatorGame, rng: &mut StdRng) -> u8 {
        match self {
            Self::AllOld => policy_card(game, [true; 4]),
            Self::Mixed(old) => policy_card(game, old),
            Self::NoisyCurrent => {
                let base = policy_card(game, CURRENT_POLICY);
                let legal = game.state.legal_moves();
                let count = legal.count_ones() as usize;
                if count <= 1 || rng.random::<f64>() >= NOISE_RATE {
                    return base;
                }
                let pick = rng.random_range(0..(count - 1));
                let mut seen = 0;
                let mut remaining = legal & !(1u64 << base);
                while remaining != 0 {
                    let card = remaining.trailing_zeros() as u8;
                    if seen == pick {
                        return card;
                    }
                    seen += 1;
                    remaining &= remaining - 1;
                }
                unreachable!("non-base legal card must exist when count > 1")
            }
            Self::PimcRollout => {
                let seed = rng.random::<u64>();
                let results = solve_pimc_rollout_serial(game, PIMC_WORLDS, seed);
                results
                    .into_iter()
                    .max_by(|a, b| a.ev.total_cmp(&b.ev).then_with(|| b.card.cmp(&a.card)))
                    .expect("non-terminal state has at least one legal move")
                    .card
            }
        }
    }
}

fn first_position_with_table(
    mut game: SuecaSimulatorGame,
    table: TablePolicy,
    rng: &mut StdRng,
) -> Option<Position> {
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
        let card = table.select_card(&game, rng);
        history.push((seat, card));
        played[usize::from(seat)] |= 1 << card;
        play_legal(&mut game, card);
    }
    None
}

fn finish_with_table(
    mut game: SuecaSimulatorGame,
    card: u8,
    table: TablePolicy,
    rng: &mut StdRng,
) -> u8 {
    let seat = game.state.current_player;
    play_legal(&mut game, card);
    while !game.state.is_terminal() {
        let next = table.select_card(&game, rng);
        play_legal(&mut game, next);
    }
    team_points(&game.state, seat)
}

fn rollout_current(mut game: SuecaSimulatorGame, card: u8) -> u8 {
    let seat = game.state.current_player;
    play_legal(&mut game, card);
    while !game.state.is_terminal() {
        let next = policy_card(&game, CURRENT_POLICY);
        play_legal(&mut game, next);
    }
    team_points(&game.state, seat)
}

#[derive(Clone, Copy)]
struct WorldEval {
    mismatches: usize,
    log_lik: [f64; EPSILONS.len()],
    points_diff: f64,
    win_diff: f64,
}

fn evaluate_world_model(position: &Position, remaining: [u64; 4]) -> WorldEval {
    let mut mismatches = 0usize;
    let mut log_lik = [0.0f64; EPSILONS.len()];
    let world = position
        .replay_public(remaining, |game, observed| {
            let legal_count = game.state.legal_moves().count_ones() as usize;
            if legal_count <= 1 {
                return;
            }
            let predicted = policy_card(game, CURRENT_POLICY);
            let matched = predicted == observed;
            if !matched {
                mismatches += 1;
            }
            for (slot, eps) in log_lik.iter_mut().zip(EPSILONS) {
                let prob = if matched {
                    1.0 - eps
                } else {
                    eps / (legal_count as f64 - 1.0)
                };
                *slot += prob.ln();
            }
        })
        .expect("void-compatible allocation failed public replay");

    let trump_pts = rollout_current(world, position.trump);
    let discard_pts = rollout_current(world, position.discard);
    WorldEval {
        mismatches,
        log_lik,
        points_diff: f64::from(trump_pts) - f64::from(discard_pts),
        win_diff: f64::from(trump_pts > TIE_POINTS) - f64::from(discard_pts > TIE_POINTS),
    }
}

fn choose_weighted(worlds: &[WorldEval], weight_fn: impl Fn(&WorldEval) -> f64) -> Option<bool> {
    let mut total_w = 0.0;
    let mut win_sum = 0.0;
    let mut pts_sum = 0.0;
    for w in worlds {
        let weight = weight_fn(w);
        if weight > 0.0 {
            total_w += weight;
            win_sum += weight * w.win_diff;
            pts_sum += weight * w.points_diff;
        }
    }
    if total_w <= 0.0 {
        return None;
    }
    let win_avg = win_sum / total_w;
    let pts_avg = pts_sum / total_w;
    if win_avg > FLOAT_TOL {
        Some(true)
    } else if win_avg < -FLOAT_TOL {
        Some(false)
    } else {
        Some(pts_avg >= -FLOAT_TOL)
    }
}

fn choose_log_weighted(worlds: &[WorldEval], eps_idx: usize) -> bool {
    let max_ll = worlds
        .iter()
        .map(|w| w.log_lik[eps_idx])
        .fold(f64::NEG_INFINITY, f64::max);
    choose_weighted(worlds, |w| (w.log_lik[eps_idx] - max_ll).exp())
        .expect("at least one legal world must have positive soft weight")
}

struct PositionOutcome {
    order: usize,
    actual_scores: [u8; 2],
    legal_worlds: usize,
    hard_compatible_worlds: usize,
    hard_collapsed: bool,
    min_mismatch: usize,
    legal_choice: bool,
    hard_choice: bool,
    min_mismatch_choice: bool,
    soft_choices: [bool; EPSILONS.len()],
    learned_choice: bool,
}

fn evaluate_position(
    position: &Position,
    table: TablePolicy,
    continuation_seed: u64,
) -> PositionOutcome {
    let mut worlds = Vec::new();
    position.worlds(|remaining| {
        worlds.push(evaluate_world_model(position, remaining));
    });
    assert!(!worlds.is_empty(), "position must admit at least one world");

    let legal_choice = choose_weighted(&worlds, |_| 1.0).unwrap();
    let hard_compatible_worlds = worlds.iter().filter(|w| w.mismatches == 0).count();
    let hard_collapsed = hard_compatible_worlds == 0;
    let hard_choice = if hard_collapsed {
        legal_choice
    } else {
        choose_weighted(&worlds, |w| if w.mismatches == 0 { 1.0 } else { 0.0 }).unwrap()
    };

    let min_mismatch = worlds.iter().map(|w| w.mismatches).min().unwrap();
    let min_mismatch_choice = choose_weighted(&worlds, |w| {
        if w.mismatches == min_mismatch {
            1.0
        } else {
            0.0
        }
    })
    .unwrap();
    let soft_choices = std::array::from_fn(|i| choose_log_weighted(&worlds, i));
    let learned_choice =
        learned::choose(&position.game, position.trump, position.discard) == position.trump;

    let mut trump_rng = StdRng::seed_from_u64(continuation_seed);
    let mut discard_rng = StdRng::seed_from_u64(continuation_seed);
    let actual_scores = [
        finish_with_table(position.game, position.trump, table, &mut trump_rng),
        finish_with_table(position.game, position.discard, table, &mut discard_rng),
    ];

    PositionOutcome {
        order: position.game.current_trick_len - 1,
        actual_scores,
        legal_worlds: worlds.len(),
        hard_compatible_worlds,
        hard_collapsed,
        min_mismatch,
        legal_choice,
        hard_choice,
        min_mismatch_choice,
        soft_choices,
        learned_choice,
    }
}

#[derive(Default)]
struct RegimeSummary {
    n: usize,
    legal_worlds: usize,
    hard_compatible_worlds: usize,
    hard_collapses: usize,
    min_mismatch_sum: usize,
    legal_vs_trump: ChoiceComparison,
    hard_vs_trump: ChoiceComparison,
    min_mismatch_vs_trump: ChoiceComparison,
    soft_vs_trump: [ChoiceComparison; EPSILONS.len()],
    learned_vs_trump: ChoiceComparison,
    hard_vs_legal: ChoiceComparison,
    min_mismatch_vs_legal: ChoiceComparison,
    soft_vs_legal: [ChoiceComparison; EPSILONS.len()],
}

impl RegimeSummary {
    fn add(&mut self, outcome: &PositionOutcome) {
        self.n += 1;
        self.legal_worlds += outcome.legal_worlds;
        self.hard_compatible_worlds += outcome.hard_compatible_worlds;
        self.hard_collapses += usize::from(outcome.hard_collapsed);
        self.min_mismatch_sum += outcome.min_mismatch;

        let s = outcome.actual_scores;
        self.legal_vs_trump.add(s, outcome.legal_choice, true);
        self.hard_vs_trump.add(s, outcome.hard_choice, true);
        self.min_mismatch_vs_trump
            .add(s, outcome.min_mismatch_choice, true);
        self.learned_vs_trump.add(s, outcome.learned_choice, true);
        self.hard_vs_legal
            .add(s, outcome.hard_choice, outcome.legal_choice);
        self.min_mismatch_vs_legal
            .add(s, outcome.min_mismatch_choice, outcome.legal_choice);
        for i in 0..EPSILONS.len() {
            self.soft_vs_trump[i].add(s, outcome.soft_choices[i], true);
            self.soft_vs_legal[i].add(s, outcome.soft_choices[i], outcome.legal_choice);
        }
    }

    fn print(&self, label: &str) {
        let n = self.n;
        println!("{label} positions={n}");
        if n == 0 {
            return;
        }
        let nf = n as f64;
        println!(
            "  Legal worlds/pos {:.2}, hard-compatible worlds/pos {:.2}, hard-filter collapse {} ({:.2}%), mean min mismatches {:.2}",
            self.legal_worlds as f64 / nf,
            self.hard_compatible_worlds as f64 / nf,
            self.hard_collapses,
            100.0 * self.hard_collapses as f64 / nf,
            self.min_mismatch_sum as f64 / nf,
        );
        self.legal_vs_trump
            .print("Legal worlds (current rollouts) vs always trump", n);
        self.hard_vs_trump
            .print("Hard filter (fallback legal) vs always trump", n);
        self.min_mismatch_vs_trump
            .print("Min-mismatch worlds vs always trump", n);
        for (i, eps) in EPSILONS.iter().enumerate() {
            self.soft_vs_trump[i].print(&format!("Soft posterior (eps={eps:.2}) vs always trump"), n);
        }
        self.learned_vs_trump
            .print("Frozen learned rule vs always trump", n);
        self.hard_vs_legal
            .print("Hard filter (fallback legal) vs legal worlds", n);
        self.min_mismatch_vs_legal
            .print("Min-mismatch worlds vs legal worlds", n);
        for (i, eps) in EPSILONS.iter().enumerate() {
            self.soft_vs_legal[i].print(&format!("Soft posterior (eps={eps:.2}) vs legal worlds"), n);
        }
    }
}

struct RegimeSpec {
    name: &'static str,
    target_positions: usize,
    seed_offset: u64,
    kind: RegimeKind,
}

#[derive(Clone, Copy)]
enum RegimeKind {
    AllOld,
    Mixed,
    NoisyCurrent,
    PimcRollout,
}

fn collect_positions(
    kind: RegimeKind,
    target_positions: usize,
    seed: u64,
) -> (usize, Vec<(Position, TablePolicy, u64)>) {
    // Generate candidate deals deterministically in batches and sample eligible positions in parallel.
    let mut collected = Vec::with_capacity(target_positions);
    let mut deals_scanned = 0usize;
    let batch_size = (target_positions / 2).max(256);
    while collected.len() < target_positions {
        let start = deals_scanned;
        let batch: Vec<_> = (0..batch_size)
            .into_par_iter()
            .filter_map(|offset| {
                let deal_idx = (start + offset) as u64;
                let deal_seed = seed.wrapping_add(deal_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let mut rng = StdRng::seed_from_u64(deal_seed);
                let game = random_deal(&mut rng);
                let table = match kind {
                    RegimeKind::AllOld => TablePolicy::AllOld,
                    RegimeKind::Mixed => {
                        TablePolicy::Mixed(std::array::from_fn(|_| rng.random::<bool>()))
                    }
                    RegimeKind::NoisyCurrent => TablePolicy::NoisyCurrent,
                    RegimeKind::PimcRollout => TablePolicy::PimcRollout,
                };
                let position = first_position_with_table(game, table, &mut rng)?;
                let cont_seed = rng.random::<u64>();
                Some((offset, position, table, cont_seed))
            })
            .collect();

        let mut ordered = batch;
        ordered.sort_by_key(|(offset, _, _, _)| *offset);
        let mut used_deals = batch_size;
        for (offset, position, table, cont_seed) in ordered {
            collected.push((position, table, cont_seed));
            if collected.len() == target_positions {
                used_deals = offset + 1;
                break;
            }
        }
        deals_scanned += used_deals;
    }
    (deals_scanned, collected)
}

pub(super) fn run(mut args: impl Iterator<Item = String>) {
    let fast_positions = args.next().map_or(5_000, |value| {
        value
            .parse::<usize>()
            .expect("fast regime position count must be an integer")
    });
    let pimc_positions = args.next().map_or(1_000, |value| {
        value
            .parse::<usize>()
            .expect("pimc regime position count must be an integer")
    });
    let seed = args.next().map_or(824_193, |value| {
        value
            .parse::<u64>()
            .expect("seed must be an unsigned integer")
    });
    assert!(
        fast_positions > 0 && pimc_positions > 0 && args.next().is_none(),
        "usage: endgame_worlds misspecified [fast_positions] [pimc_positions] [seed]"
    );

    println!(
        "Misspecified-policy hidden-world inference, seed={seed}, fast_positions={fast_positions}, pimc_positions={pimc_positions}"
    );
    println!(
        "Inferrer always assumes all four seats play select_card_heuristic (current) for both history likelihoods and rollouts."
    );
    println!(
        "Soft posterior multiplies (1 - eps) on matched non-forced plays and eps / (|legal| - 1) on mismatches."
    );
    println!(
        "Evaluation runs on the actual deal with the table's true policy for continuations (paired seeds)."
    );
    println!("Differences show challenger minus reference with paired 95% normal intervals.");

    let specs = [
        RegimeSpec {
            name: "Regime 1: All-old table (modeled as current)",
            target_positions: fast_positions,
            seed_offset: 1,
            kind: RegimeKind::AllOld,
        },
        RegimeSpec {
            name: "Regime 2: Mixed old/current table (modeled as current only)",
            target_positions: fast_positions,
            seed_offset: 2,
            kind: RegimeKind::Mixed,
        },
        RegimeSpec {
            name: "Regime 3: Noisy-current table (15% random deviations, modeled as current)",
            target_positions: fast_positions,
            seed_offset: 3,
            kind: RegimeKind::NoisyCurrent,
        },
        RegimeSpec {
            name: "Regime 4: PIMC-16 table (modeled as current)",
            target_positions: pimc_positions,
            seed_offset: 4,
            kind: RegimeKind::PimcRollout,
        },
    ];

    for spec in specs {
        let regime_seed = seed.wrapping_add(spec.seed_offset.wrapping_mul(0x517C_C1B7_2722_0A95));
        let (deals, positions) = collect_positions(spec.kind, spec.target_positions, regime_seed);
        let outcomes: Vec<PositionOutcome> = positions
            .par_iter()
            .map(|(position, table, cont_seed)| evaluate_position(position, *table, *cont_seed))
            .collect();

        let mut overall = RegimeSummary::default();
        let mut by_position: [RegimeSummary; 3] = Default::default();
        for outcome in &outcomes {
            overall.add(outcome);
            by_position[outcome.order].add(outcome);
        }

        println!("\n{} (deals={deals})", spec.name);
        overall.print("Overall");
        for (summary, label) in
            by_position
                .iter()
                .zip(["Second to play", "Third to play", "Fourth to play"])
        {
            summary.print(label);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soft_weighting_prefers_lower_mismatch_world_and_never_collapses() {
        let worlds = [
            WorldEval {
                mismatches: 1,
                log_lik: [0.05f64.ln(), 0.15f64.ln(), 0.30f64.ln()],
                points_diff: -5.0,
                win_diff: -1.0,
            },
            WorldEval {
                mismatches: 3,
                log_lik: [3.0 * 0.05f64.ln(), 3.0 * 0.15f64.ln(), 3.0 * 0.30f64.ln()],
                points_diff: 4.0,
                win_diff: 1.0,
            },
        ];
        // Hard filter (mismatches == 0) returns None and must fall back cleanly.
        assert_eq!(
            choose_weighted(&worlds, |w| if w.mismatches == 0 { 1.0 } else { 0.0 }),
            None
        );
        // Uniform legal choice breaks the tie on wins (0) using points (-0.5 -> discard).
        assert_eq!(choose_weighted(&worlds, |_| 1.0), Some(false));
        // Soft posterior puts most mass on the 1-mismatch world (discard).
        for eps_idx in 0..EPSILONS.len() {
            assert!(!choose_log_weighted(&worlds, eps_idx));
        }
    }

    #[test]
    fn all_old_regime_triggers_hard_filter_collapses_and_recovers() {
        let (_, positions) = collect_positions(RegimeKind::AllOld, 30, 12_345);
        assert_eq!(positions.len(), 30);
        let outcomes: Vec<_> = positions
            .iter()
            .map(|(p, t, s)| evaluate_position(p, *t, *s))
            .collect();
        assert!(outcomes.iter().any(|o| o.hard_collapsed));
        assert!(outcomes.iter().all(|o| o.legal_worlds > 0));
    }

    #[test]
    fn deterministic_position_collection_matches_across_runs() {
        let (deals_a, pos_a) = collect_positions(RegimeKind::NoisyCurrent, 10, 999);
        let (deals_b, pos_b) = collect_positions(RegimeKind::NoisyCurrent, 10, 999);
        assert_eq!(deals_a, deals_b);
        for ((pa, _, sa), (pb, _, sb)) in pos_a.iter().zip(pos_b.iter()) {
            assert_eq!(pa.game.state, pb.game.state);
            assert_eq!(sa, sb);
        }
    }
}
