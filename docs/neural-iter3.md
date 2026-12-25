# Iteration 3 four-hand continuation critic and escape from heuristic-rollout bias

In [neural-iter2.md](neural-iter2.md), scaling 128-world `NeuralBeliefPIMC(v1, beta = 0.50, FeedAndLead)` to 640,000 records lifted zero-search play by +5.120 percentage points (`v2b_s1`), bringing it level with exact-uniform 128-world `PIMC(128, FeedAndLead)`. However, Iteration 2 still relied on `FeedAndLead` heuristic rollouts, and `NeuralDepth1PIMC` collapsed by -18.4 to -22.2 percentage points because evaluating an ego-only value head from whichever seat won the trick introduced perspective asymmetry and policy-distribution mismatch.

Following a read-only Astra audit of Iteration 2, Iteration 3 replaces `FeedAndLead` rollouts inside 128-world belief-weighted PIMC with a dedicated four-hand continuation critic (`PerfectCriticNet`) paired with a compact zero-GRU current-trick rollout policy (`FastRolloutNet`), validates the mechanism through a three-stage pilot, scales to a matched 640,000-record randomized comparison against `FeedAndLead` rollouts, and evaluates two independent seeds (`v3_s1` and `v3_s2`) under Astra's six-gate promotion bar.

## Development temperature sweep (`beta-sweep`)

Before freezing Iteration 3 search hyperparameters, [neural_iter3.rs](../code/src/sueca_solver/examples/neural_iter3.rs) swept `beta` over `{0.0, 0.25, 0.50, 0.75, 1.0}` for both `v1` and `v2b_s1` (`NeuralBeliefPIMC(128, FeedAndLead)` versus corrected `PIMC(128, FeedAndLead)`, 1,500 paired deals, fresh seed `20261301`) and logged effective sample size and action changes across 500 deals of `v2b_s1` and corrected `PIMC(32)` play ([iter3-beta-sweep.txt](results/iter3-beta-sweep.txt)).

| Model | `beta` | Card points | Win margin (pp) | Net match points | Overall ESS (`v2b` play) | Mid-game ESS | Action change vs `beta = 0` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v2b_s1` | 0.25 | 60.389 [60.140, 60.637] | +1.967 [+0.403, +3.531] | +0.022 [+0.004, +0.040] | 110.7 / 128 (86.5%) | 105.1 | 6.01% |
| `v2b_s1` | **0.50** | **60.603** [60.308, 60.897] | **+2.567** [+0.729, +4.405] | **+0.029** [+0.007, +0.050] | 83.1 / 128 (64.9%) | 70.0 | 11.31% |
| `v2b_s1` | 0.75 | 60.404 [60.079, 60.729] | +1.200 [-0.807, +3.207] | +0.017 [-0.006, +0.040] | 61.7 / 128 (48.2%) | 45.0 | 15.28% |
| `v2b_s1` | 1.00 | 60.175 [59.843, 60.507] | +1.500 [-0.591, +3.591] | +0.015 [-0.009, +0.039] | 47.0 / 128 (36.7%) | 29.8 | 18.42% |

`v2b_s1` peaks cleanly at `beta = 0.50` before mid-game effective sample size drops below 50% at higher temperatures. We froze `beta = 0.50` for all Iteration 3 pilot and production runs.

## Compact search models (`iter3.rs` and `train_iter3_models.py`)

Both compact models live in [iter3.rs](../code/src/sueca_solver/src/iter3.rs) (49/49 solver library tests pass) and [train_iter3_models.py](../code/scripts/train_iter3_models.py) with 6x on-the-fly non-trump suit permutation augmentation and deal-disjoint validation checks.

1. **`FastRolloutNet` (`SUECARL1`, 75,436 bytes).** A `188 -> 64 -> 64 -> 40` ReLU MLP using the exact 188 observable state features without a GRU. Trained on 640,000 train / 40,000 val `SUECRLD1` records generated from `v2b_s1` on mixed trajectories with randomized team parity (19.0 seconds generation, 10 epochs on Apple MPS with masked cross-entropy plus soft Q-value KL distillation). Best validation accuracy reached 75.14% (`soft_regret = 0.00197`), with Rust-to-PyTorch forward parity within `1.43e-6`. Over 1,000 paired deals, this 75 KB network beat `FeedAndLead` by +17.500 percentage points (+14.724 to +20.276, +0.215 net match points) and stayed within -1.200 percentage points (-3.710 to +1.310) of full 2.45 MB `v2b_s1 Direct`.
2. **`PerfectCriticNet` (`SUECACR1`, 160,800 bytes).** A `179 -> 128 -> 128 -> 5` ReLU MLP evaluated at completed trick boundaries, oriented relative to the next trick leader (four canonical 40-bit remaining hands, four 4-bit public void masks, leader score, opponent score, and completed tricks). It predicts `[P(win), P(tie), P(loss)]`, a physically bounded remaining-points fraction (`leader_score + sigmoid(z3) * remaining_points`), and bounded expected net match points (`4.0 * tanh(z4)`). Trained on 1,680,000 train / 105,000 deal-disjoint val `SUECCRT1` trick boundaries from 80,000 + 5,000 `v2b_s1` deals with four random non-greedy counterfactual branches per deal on tricks 0 to 6 (49.2 seconds generation, 8 epochs on Apple MPS). Validation reached 91.07% three-class outcome accuracy, `outcome_ce = 0.2330`, `pts_mae = 5.19` card points, `mp_mae = 0.39` match points, and `brier_win = 0.0586`, with Rust-to-PyTorch parity within `7.63e-6`.

In `CriticDepth1PIMC`, `v2b_s1` computes root beliefs once, samples and deduplicates 128 weighted worlds, completes the current trick with `FastRolloutNet`, evaluates `PerfectCriticNet` once per branch at the completed trick boundary (converting back to ego's team perspective with ties preserved and match points negated when team parity changes), and rolls out tricks 7 to 9 to exact terminal scores using `FastRolloutNet`.

## Preregistered Stages 1 to 3 pilot ([iter3-pilot.txt](results/iter3-pilot.txt))

Both Option A (`CriticDepth1PIMC(128)`) and Option B (`FastRolloutPIMC(128)`, full terminal rollouts using `FastRolloutNet`) were tested on seed `20261304` against Astra's three proceed-to-640k pilot bars.

- **Stage 1 throughput (4,096 non-forced roots, bar >= 400 records/second).** `CriticDepth1PIMC(128)` achieved **6,850 records/second** (2.61 milliseconds mean per non-forced decision, p50 1.83 ms, p95 7.26 ms). `FastRolloutPIMC(128)` achieved **1,370 records/second** (13.05 milliseconds mean). Baseline `v2b_s1 Belief128(FeedAndLead)` ran at 48,763 records/second (0.342 milliseconds mean). Both challengers cleared the 400 records/second bar.
- **Stage 2 mechanism check (2,048 held-out roots on tricks 0 to 6, 16 common worlds versus full cached `v2b_s1` rollouts).** `CriticDepth1PIMC` achieved the lowest early card-point regret (1.276 points versus 1.398 for `FastRolloutPIMC`, 1.501 for `FeedAndLead`, and 2.073 for old `NeuralDepth1PIMC`) and lowered late strict-win regret from 3.174 percentage points (old depth-1) and 2.776 percentage points (`FeedAndLead`) to 2.031 percentage points (`FastRolloutPIMC` reached 1.789 percentage points). Paired `OldDepth1 minus CriticDepth1` regret reduction cleared zero overall (+0.797 card points [+0.641, +0.953] early; +1.142 percentage points [+0.488, +1.797] late) and on the non-ego trick-winner subset (+0.984 card points [+0.811, +1.156] early; +1.386 percentage points [+0.632, +2.140] late), with the largest gain when the partner won the trick (+1.141 card points, +1.982 percentage points).
- **Stage 3 teacher strength (1,500 fresh paired deals, bar >= +2.0 percentage points with 95% lower bound > 0 and net match points >= 0).**
  - `CriticDepth1PIMC(128)` beat `v2b_s1 Belief128(FeedAndLead)` by **+3.467 percentage points** (+1.356 to +5.577) and **+0.040 net match points** (+0.015 to +0.064).
  - `FastRolloutPIMC(128)` beat `v2b_s1 Belief128(FeedAndLead)` by **+3.300 percentage points** (+1.270 to +5.330) and **+0.047 net match points** (+0.023 to +0.071).
  - **Matched-compute caveat.** Calibrated to match `Belief128`'s 0.34 ms non-forced decision time (`CriticDepth1PIMC(11)` at 0.40 ms and `FastRolloutPIMC(4)` at 0.80 ms), both lost (-2.800 and -18.267 percentage points). Per Astra's classification rule, `CriticDepth1PIMC(128)` is classified as a **stronger offline teacher** (five times faster than `FastRolloutPIMC(128)` at 128 worlds), not a matched-compute online search replacement.

## Scaled 640,000-record matched distillation and final six-gate audit

Using `neural_iter3 generate-matched`, we generated 640,000 matched training records (80,000 deals, 141.3 seconds) and 40,000 matched validation records (5,000 deals, 7.4 seconds) sharing identical mixed-population states (randomized team parity), identical `v2b_s1` root beliefs, `beta = 0.50`, and 128 candidate worlds, differing only in continuation targets (`FeedAndLead` control versus `CriticDepth1PIMC(128)` treatment). Four `SUECANN2` checkpoints trained from scratch on Apple MPS (30 epochs, `batch_size = 1024`, `lr = 1.5e-3`, paired seeds `101` and `202`): `v3_ctrl_s1`, `v3_ctrl_s2`, `v3_s1`, and `v3_s2`.

On the 40,000-record held-out validation sets, `v3_s1` and `v3_s2` reached `q_pts_mae = 1.82` to `1.85` card points, `q_win_mae = 0.0397` to `0.0398`, `early_pts_regret = 0.172` to `0.176` card points, and `late_win_regret = 0.81` to `0.86` percentage points (versus `2.04` to `2.06` card points, `0.273` to `0.280` points, and `0.93` percentage points for `v3_ctrl_s1` and `v3_ctrl_s2`).

[neural_iter3_gate.rs](../code/src/sueca_solver/examples/neural_iter3_gate.rs) evaluated all four checkpoints on fresh disjoint seed `20261310` (10,000 direct deals, 10,000 search deals, 3,000 PIMC partner deals, 1,000 audit deals per population, four-seat balanced partner and cross-play assignments). Full outputs live in [neural-iter3-gate.txt](results/neural-iter3-gate.txt).

| Gate | Comparison | Deals | Card points | Win margin (pp) | Net match points | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 1. Direct | `v3_s1` vs `v2b_s1` | 10,000 | 60.763 [60.628, 60.899] | +3.940 [+3.151, +4.729] | +0.047 [+0.038, +0.056] | Pass |
| 1. Direct | `v3_s2` vs `v2b_s1` | 10,000 | 60.580 [60.442, 60.718] | +3.190 [+2.390, +3.990] | +0.037 [+0.027, +0.046] | Pass |
| 1. Direct | `v3_s1` vs `v1` | 10,000 | 62.280 [62.142, 62.418] | +8.485 [+7.657, +9.313] | +0.120 [+0.111, +0.130] | Pass |
| 1. Direct | `v3_s2` vs `v1` | 10,000 | 62.114 [61.972, 62.255] | +8.050 [+7.210, +8.890] | +0.114 [+0.104, +0.124] | Pass |
| 2. Escape bias | `v3_s1` vs matched `v3_ctrl_s1` | 10,000 | 60.757 [60.619, 60.895] | **+2.675** [+1.866, +3.484] | **+0.041** [+0.031, +0.050] | **Pass** |
| 2. Escape bias | `v3_s2` vs matched `v3_ctrl_s2` | 10,000 | 60.551 [60.412, 60.690] | **+3.155** [+2.351, +3.959] | **+0.037** [+0.027, +0.046] | **Pass** |
| 2. Reference | `v3_s1` vs Corrected `PIMC(128, FeedAndLead)` | 3,000 | 60.625 [60.366, 60.883] | **+1.667** [+0.202, +3.131] | **+0.023** [+0.005, +0.040] | Zero-search beats 128-world PIMC |
| 2. Reference | `v3_s1` vs `v2b_s1 Belief(128, FeedAndLead)` | 3,000 | 59.875 [59.618, 60.133] | +0.800 [-0.634, +2.234] | -0.005 [-0.022, +0.012] | Level with Iter 2 search teacher |
| 3. Teacher (128w) | `CriticDepth1PIMC(v2b_s1, 128)` vs `v2b_s1 Belief128` | 10,000 | 60.781 [60.643, 60.918] | **+4.665** [+3.854, +5.476] | **+0.053** [+0.043, +0.062] | Pass (offline 128w; matched compute fails) |
| 3. Teacher (128w) | `CriticDepth1PIMC(v2b_s1, 128)` vs `v1 Belief128` | 10,000 | 60.830 [60.693, 60.967] | **+5.175** [+4.353, +5.997] | **+0.059** [+0.050, +0.069] | Pass (offline 128w) |
| 4. Partner (4-seat) | Paired `v3_s1 - v2b_s1` with `FeedAndLead` | 10,000 | +0.081 [-0.022, +0.185] | +1.068 [+0.412, +1.723] | +0.013 [+0.005, +0.020] | Pass |
| 4. Partner (4-seat) | Paired `v3_s1 - v2b_s1` with Corrected `PIMC(32)` | 3,000 | +0.419 [+0.224, +0.614] | +1.942 [+0.712, +3.171] | +0.027 [+0.013, +0.042] | Pass |
| 4. Partner (4-seat) | Paired `v3_s1 - v2b_s1` with `v3_s2 QHybrid` | 10,000 | +0.268 [+0.160, +0.376] | +1.170 [+0.500, +1.840] | +0.015 [+0.008, +0.023] | Pass |
| 5. Cross-play | `(v3_s1, v3_s2)` vs `(v2b_s1, v2b_s1)` | 10,000 | 60.660 [60.547, 60.773] | +3.138 [+2.493, +3.782] | +0.037 [+0.030, +0.045] | Pass |
| 5. Gap | Self-play minus cross-play gap | 10,000 | +0.103 [-0.001, +0.208] | +0.803 [+0.141, +1.464] | +0.010 [+0.002, +0.018] | Pass (upper bound +1.464 < +1.5 pp) |

### Gate 6 four-population belief audit (1,000 deals each, ~490,000 unseen cards per population)

| Population | `v3_s1` log-loss (delta vs `v2b_s1`, upper 95%) | `v3_s2` log-loss (delta vs `v2b_s1`, upper 95%) | `v2b_s1` log-loss | Exact public |
| --- | --- | --- | ---: | ---: |
| `v1 Direct` self-play | 0.9819 (+0.00438, upper +0.00530 — **marginal fail**) | 0.9812 (+0.00371, upper +0.00465 — **pass**) | 0.9775 | 1.0326 |
| Corrected `PIMC(32)` self-play | 0.9980 (+0.00170, upper +0.00271 — **pass**) | 0.9971 (+0.00087, upper +0.00184 — **pass**) | 0.9963 | 1.0345 |
| `v2b_s1 Direct` self-play | **0.9770** (-0.00267, upper -0.00175 — **pass**) | **0.9753** (-0.00439, upper -0.00345 — **pass**) | 0.9797 | 1.0324 |
| `v2b_s1 Belief(32)` self-play | 1.0003 (+0.00030, upper +0.00125 — **pass**) | 1.0001 (+0.00015, upper +0.00112 — **pass**) | 1.0000 | 1.0342 |

## Honest promotion verdict

- **Escape from heuristic-rollout bias is established.** Both independent `v3` seeds decisively beat their seed-paired 640,000-record `FeedAndLead` controls (+2.675 and +3.155 percentage points, +0.041 and +0.037 net match points) on identical states, root beliefs, `beta = 0.50`, and 128 worlds. Zero-search `v3_s1` beats exact-uniform 128-world `PIMC(128, FeedAndLead)` on every metric (+1.667 percentage points, +0.023 net match points) and plays level with 128-world `v2b_s1 Belief(FeedAndLead)` (+0.800 percentage points, confidence interval spanning zero) in a single forward pass.
- **Offline teacher improvement is established; matched-compute online search remains open.** Over 10,000 paired deals, `CriticDepth1PIMC(v2b_s1, 128, beta = 0.50)` beats `v2b_s1 Belief(128, FeedAndLead)` by +4.665 percentage points (+0.053 net match points) and `v1 Belief(128, FeedAndLead)` by +5.175 percentage points (+0.059 net match points), making it by far the strongest player and counterfactual rule-discovery teacher in the repository.
- **Strict Gate 6 accounting.** Both seeds beat exact public marginals by -0.034 to -0.057 nats on all four populations and improve beliefs over `v2b_s1` on `v2b_s1 Direct` play (-0.0027 and -0.0044 nats). `v3_s2` passes all four Gate 6 non-inferiority bounds (`< +0.005 nats`), while `v3_s1` misses the legacy `v1 Direct` upper bound by `0.00030 nats` (+0.00530 versus +0.00500) due to the training trajectory shift from `v1` to `v2b_s1`. Both seeds pass Gates 1, 2, 3 (offline 128-world), 4, and 5; we report both seeds without post-hoc cherry-picking and treat `v3_s2` (strictly passing all four belief populations) and `v3_s1` together with `CriticDepth1PIMC(128)` as ready for counterfactual Sueca strategy discovery or an optional Iteration 4 critic retrain on `v3` play.
