# Hidden-world inference under misspecified policies

The [unknown-policy experiment](unknown-policies.md) kept nearly all of the known-policy inference gain (+3.950 pp versus +3.990 pp over always trump), but its 16-profile hypothesis set contained the exact deterministic policies that generated the games. This experiment tests what survives when the inferrer's behavioral model is wrong.

## Method

Fix the inferrer's model to `select_card_heuristic` (current) on all four seats for both history replay and endgame rollouts. Test that single inferrer against four table regimes that deviate from `current`:

1. **All-old table.** Every seat plays `select_card_heuristic_old` (5,000 positions, 9,659 deals).
2. **Mixed old/current table.** Each seat draws `old` or `current` independently at deal start, while the inferrer models only `current` (5,000 positions, 9,511 deals).
3. **Noisy-current table.** Each seat plays `current` with probability 0.85 and a uniform random alternative legal card with probability 0.15 whenever more than one card is legal (5,000 positions, 9,669 deals).
4. **PIMC-16 table.** Every seat plays 16-world rollout PIMC (`solve_pimc_rollout_serial`) optimizing expected card points (4,000 positions, 9,409 deals).

At each first eligible endgame position, enumerate all void-compatible worlds and compare four inference rules, all evaluated on the actual deal using the table's true policy with paired continuation seeds:

- **Legal worlds.** Uniform weight over all void-compatible worlds.
- **Hard filter (fallback legal).** Keep only worlds with zero mismatches against `current`. If zero worlds survive, fall back to uniform legal worlds.
- **Min-mismatch worlds.** Keep only worlds achieving the minimum observed mismatch count on non-forced plays.
- **Soft posterior ($\epsilon \in \{0.05, 0.15, 0.30\}$).** Weight each world by the likelihood of the observed non-forced history: multiply by $1 - \epsilon$ when `current` matches the played card and by $\epsilon / (|A_t| - 1)$ when it mismatches, where $|A_t|$ is the number of legal cards at step $t$.

```bash
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example endgame_worlds -- misspecified 5000 4000 824193
```

[Raw misspecified-policy results](results/misspecified-policies.txt) report position breakdowns and all three $\epsilon$ values.

## Results

Differences show strict-win percentage points on the actual deal under the table's true policy, with paired normal 95% confidence intervals in brackets.

| Table regime | Hard-filter collapse | Mean min mismatches | Legal worlds vs always trump (pp) | Soft ($\epsilon=0.15$) vs legal (pp) | Soft ($\epsilon=0.30$) vs legal (pp) | Min-mismatch vs legal (pp) | Frozen tree vs always trump (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All-old (5,000) | 100.00% | 5.90 | +2.580 [+2.018, +3.142] | +0.620 [+0.259, +0.981] | +0.640 [+0.299, +0.981] | +0.300 [−0.090, +0.690] | +0.980 [+0.425, +1.535] |
| Mixed old/current (5,000) | 86.00% | 2.72 | +2.780 [+2.208, +3.352] | +0.540 [+0.210, +0.870] | +0.560 [+0.247, +0.873] | +0.620 [+0.259, +0.981] | +0.580 [+0.077, +1.083] |
| Noisy-current 15% (5,000) | 97.34% | 3.39 | +1.780 [+1.246, +2.314] | +0.580 [+0.241, +0.919] | +0.480 [+0.152, +0.808] | +0.300 [−0.098, +0.698] | +0.380 [−0.072, +0.832] |
| PIMC-16 (4,000) | 100.00% | 11.76 | +2.175 [+1.538, +2.812] | −0.150 [−0.460, +0.160] | −0.025 [−0.307, +0.257] | −0.650 [−1.082, −0.218] | −0.025 [−0.643, +0.593] |

## Interpretation

Four findings change how we should build the next stage.

- **Exact deterministic filtering fails immediately under misspecification.** Hard filtering collapsed to zero compatible worlds in 86% to 100% of positions across all four regimes, reducing it to uniform legal worlds.
- **Soft likelihood weighting recovers roughly half of the behavioral-inference signal across related heuristic tables.** On all-old, mixed, and noisy-current tables, the soft posterior ($\epsilon = 0.15$ or $0.30$) gained +0.48 to +0.64 pp over uniform legal worlds, compared with +1.35 pp when the exact policy family was known.
- **Overcommitting to a wrong behavioral model hurts against a stronger player.** Against the PIMC-16 table, `current` mismatched 11.76 non-forced plays per hand even in the closest world. Picking only min-mismatch worlds lost 0.650 pp [−1.082, −0.218] relative to uniform legal worlds. Calibrated soft weighting ($\epsilon = 0.30$) avoided that loss (−0.025 pp [−0.307, +0.257]) but extracted no behavioral signal from a weaker model.
- **The heuristic-trained frozen tree did not transfer to a PIMC-16 table.** Its advantage over always trump dropped from +0.58 to +0.98 pp on heuristic tables to −0.025 pp [−0.643, +0.593] on PIMC-16, while uniform legal-world rollouts still gained +2.175 pp [+1.538, +2.812]. Discovering durable rules requires a stronger teacher and explicit win-probability objectives.
