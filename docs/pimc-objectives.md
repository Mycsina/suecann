# Multi-objective PIMC and measurement benchmarks

Section 7 of the research plan raised two measurement issues: `pimc.rs` maximized only expected card points, and `benchmark.rs` reported a paired-deal victory rate (whether the two-game seat-swapped average exceeded 60 points) rather than individual-hand win probability and Sueca match points. This experiment adds multi-objective rollout PIMC and compares objectives head-to-head on all four metrics.

## Method

Extend `sueca_solver::pimc` with `solve_pimc_rollout_stats` and `PimcObjective` so a single pass over `n_worlds` paired determinized worlds computes four statistics per legal card:

- **Card points (`CardPoints`).** Expected team card points in 0..=120.
- **Strict win (`StrictWin`).** Probability of finishing strictly above 60 points (ties at 60 count as 0), breaking ties by card points.
- **Net match points (`NetMatchPoints`).** Expected Portuguese Sueca rubber-point differential: +4 for 120 (bandeira), +2 for 91..=119 (capote), +1 for 61..=90, 0 for 60, −1 for 30..=59, −2 for 1..=29, and −4 for 0.
- **Phase-hybrid (`LateStrictWin`, `LateMatchPts`).** Maximize `CardPoints` on tricks 1 through 5 and switch to `StrictWin` or `NetMatchPoints` on tricks 6 through 10.

Evaluate every matchup on identical deals played in both seat orientations (challenger at seats 0 and 2, then swapped to seats 1 and 3). Report individual-hand win, loss, and tie rates, individual-hand win margin (challenger wins minus opponent wins), mean card points, net match points, and legacy paired-deal win rate (mean points across the two orientations strictly above 60), all with deal-clustered normal 95% confidence intervals.

```bash
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example pimc_objectives -- 2000 32 515023
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example pimc_objectives -- 1000 128 918273
```

Raw outputs live in [pimc-objectives-w32.txt](results/pimc-objectives-w32.txt) and [pimc-objectives-w128.txt](results/pimc-objectives-w128.txt).

## Results against Heuristic(current)

| Challenger | Worlds | Hands | Individual win% | Win margin (pp) | Mean points | Net match points | Paired-deal win% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PIMC-Points | 32 | 4,000 | 58.52% | +18.775 [+16.701, +20.849] | 65.441 | +0.271 [+0.248, +0.294] | 76.25% |
| PIMC-StrictWin | 32 | 4,000 | 59.08% | +19.425 [+17.420, +21.430] | 64.406 | +0.256 [+0.233, +0.278] | 70.35% |
| PIMC-MatchPts | 32 | 4,000 | 59.15% | +19.650 [+17.612, +21.688] | 64.598 | +0.278 [+0.255, +0.301] | 72.15% |
| PIMC-LateStrictWin | 32 | 4,000 | 59.10% | +19.450 [+17.387, +21.513] | 65.071 | +0.271 [+0.248, +0.294] | 74.00% |
| PIMC-Points | 128 | 2,000 | 60.80% | +23.100 [+20.138, +26.062] | 66.400 | +0.326 [+0.293, +0.358] | 80.00% |
| PIMC-StrictWin | 128 | 2,000 | 59.95% | +21.350 [+18.407, +24.293] | 65.079 | +0.287 [+0.255, +0.320] | 72.80% |
| PIMC-MatchPts | 128 | 2,000 | 60.50% | +22.450 [+19.487, +25.413] | 65.464 | +0.314 [+0.282, +0.345] | 76.70% |
| PIMC-LateStrictWin | 128 | 2,000 | 61.05% | +23.300 [+20.296, +26.304] | 66.002 | +0.322 [+0.289, +0.354] | 78.70% |

## Head-to-head objective matchups

| Matchup | Worlds | Hands | Individual win margin (pp) | Card-point excess over 60 | Net match points | Paired-deal win margin (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| StrictWin vs Points | 32 | 4,000 | −0.900 [−2.745, +0.945] | −0.777 [−1.100, −0.455] | −0.024 [−0.045, −0.002] | −9.650 [−13.919, −5.381] |
| MatchPts vs Points | 32 | 4,000 | −1.775 [−3.591, +0.041] | −0.908 [−1.218, −0.598] | −0.025 [−0.046, −0.004] | −11.000 [−15.252, −6.748] |
| LateStrictWin vs Points | 32 | 4,000 | +1.425 [−0.374, +3.224] | −0.085 [−0.393, +0.223] | +0.018 [−0.003, +0.039] | −0.900 [−5.173, +3.373] |
| LateMatchPts vs Points | 32 | 4,000 | +1.150 [−0.673, +2.973] | −0.239 [−0.552, +0.073] | +0.019 [−0.002, +0.041] | −2.750 [−7.018, +1.518] |
| StrictWin vs Points | 128 | 2,000 | −2.400 [−4.964, +0.164] | −0.982 [−1.401, −0.563] | −0.042 [−0.071, −0.013] | −12.400 [−18.376, −6.424] |
| MatchPts vs Points | 128 | 2,000 | −0.250 [−2.778, +2.278] | −0.530 [−0.945, −0.115] | −0.006 [−0.035, +0.023] | −8.600 [−14.543, −2.657] |
| LateStrictWin vs Points | 128 | 2,000 | −0.050 [−2.620, +2.520] | −0.458 [−0.881, −0.035] | −0.010 [−0.040, +0.020] | −5.100 [−11.043, +0.843] |
| LateMatchPts vs Points | 128 | 2,000 | −0.200 [−2.783, +2.383] | −0.463 [−0.882, −0.044] | +0.002 [−0.028, +0.032] | −4.600 [−10.554, +1.354] |

## Disagreement rate across game phases

On 400 deals (11,680 non-forced decisions) using identical 128-world rollouts, `CardPoints` and `StrictWin` disagreed on 14.12% of moves overall: 20.96% in tricks 1 through 3, 16.57% in tricks 4 through 6, and 4.62% in tricks 7 through 10. `CardPoints` and `NetMatchPoints` disagreed on 13.89% of moves overall, including 5.36% of moves after one team had already clinched >60 points (capote pursuit or defense).

## Interpretation

- **The legacy paired-deal metric distorts objective comparisons.** At `n_worlds = 32` against `Heuristic(current)`, `PIMC-StrictWin` won more individual hands than `PIMC-Points` (59.08% versus 58.52%), yet scored 5.90 pp lower on the paired-deal victory rate (70.35% versus 76.25%) because averaging two hands rewards extra points on already-won hands. Reporting individual-hand wins, net match points, and paired-deal margins together prevents this distortion.
- **Full-hand `StrictWin` under heuristic rollouts underperforms `CardPoints` against a stronger opponent.** Even at 128 worlds, early-trick disagreement stayed at 20.96%, and `PIMC-StrictWin(128)` lost −2.400 pp in individual wins and −0.042 net match points against `PIMC-Points(128)`. Optimizing a hard 60-point threshold from trick 1 under biased heuristic rollouts gives away card-point cushion that a stronger opponent exploits.
- **Switching to `StrictWin` only in tricks 6 through 10 removes the early-game penalty.** `PIMC-LateStrictWin` achieved the highest individual-hand win rate against `Heuristic(current)` at 128 worlds (61.05%, +23.300 pp) and stayed level with `PIMC-Points` head-to-head (+1.425 pp at 32 worlds, −0.050 pp at 128 worlds).
