# Iteration 2 neural teacher, search ablations, and promotion gates

In [exact-sampler-and-reference.md](exact-sampler-and-reference.md), fixing the hidden-world sampling bias raised `PIMC(128, FeedAndLead)` by +6.300 percentage points, revealing that `NeuralDirect(QHybrid)` v1 trailed corrected `PIMC(128, FeedAndLead)` by -4.600 percentage points and `NeuralBeliefPIMC(128, beta = 0.50, FeedAndLead)` by -6.233 percentage points. This milestone builds the Iteration 2 architecture (`SUECANN2`), tests neural-rollout and depth-1 neural search teachers, runs a matched 100,000-record ablation separating neural rollouts from heuristic rollouts, scales the strongest fast teacher to 640,000 records, and evaluates every checkpoint against six preregistered promotion gates.

## Architecture and infrastructure

`SuecaMultiTaskNet` v2 (`SUECANN2`, 2,447,580 bytes) keeps the v1 canonical observation layout, 128-unit GRU history encoder, and 3-block 256-unit residual trunk in [neural.rs](../code/src/sueca_solver/src/neural.rs) and [train_neural_teacher.py](../code/scripts/train_neural_teacher.py). It makes three targeted upgrades.

1. **Tie-safe three-outcome value head.** The v1 binary `final_win` target grouped 60-point ties with losses. `SUECANN2` replaces the two-output value head with a four-output head predicting `[P(win), P(tie), P(loss), E[points] / 120]` trained with three-class cross-entropy plus SmoothL1 point regression on realized game outcomes.
2. **Cached four-seat GRU rollouts.** `NeuralRolloutState` maintains one 128-unit GRU hidden vector per seat and advances all four seats in `O(1)` time per ply using live-void `SuecaSimulatorGame::play_card`. Unit tests in [neural.rs](../code/src/sueca_solver/src/neural.rs) verify bit-for-bit equality against full history replay over 20 deals for both `SUECANN1` and `SUECANN2`.
3. **Separate early and late validation regret.** [train_neural_teacher.py](../code/scripts/train_neural_teacher.py) reports early card-point regret (tricks 0 to 4) separately from late strict-win regret (tricks 5 to 8) and keeps full backward compatibility with `SUECANN1`.

Eight-record Rust-to-PyTorch forward parity passed across all five heads (`belief0`, `q_pts0_4`, `q_win0_4`, `policy0_4`, and `value4`) with maximum absolute difference `1.24e-6` on random v2 weights and `2.15e-6` on the trained `v2b_s1` checkpoint.

## Neural search benchmark (`compare-search`)

Before generating training data, we benchmarked 32-world belief-weighted full neural rollouts (`NeuralRolloutPIMC`) and 32-world depth-1 value-head search (`NeuralDepth1PIMC`, expanding to the end of the current trick on tricks 0 to 6 and rolling out on tricks 7 to 9) against 128-world `NeuralBeliefPIMC(beta = 0.50, FeedAndLead)` and zero-search `NeuralDirect(QHybrid)`. Results are archived in [iter2-compare-search.txt](results/iter2-compare-search.txt) (500 paired deals using `v1`) and [iter2b-compare-search.txt](results/iter2b-compare-search.txt) (300 paired deals using `v2b_s1`).

| Base model | Challenger (32 worlds) | Opponent | Paired deals | Card points | Win margin (pp) | Net match points | Wall clock (18 threads) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `v1` | `NeuralRolloutPIMC` | `NeuralBeliefPIMC(128)` | 500 | 59.328 [58.708, 59.948] | +0.100 [-3.586, +3.786] | -0.023 [-0.067, +0.021] | 177.2 s |
| `v1` | `NeuralDepth1PIMC` | `NeuralBeliefPIMC(128)` | 500 | 52.711 [52.014, 53.408] | -18.400 [-22.335, -14.465] | -0.335 [-0.382, -0.288] | 26.3 s |
| `v1` | `NeuralRolloutPIMC` | `NeuralDirect(QHybrid)` | 500 | 61.103 [60.447, 61.759] | +4.500 [+0.581, +8.419] | +0.091 [+0.046, +0.136] | 397.1 s |
| `v1` | `NeuralDepth1PIMC` | `NeuralDirect(QHybrid)` | 500 | 55.990 [55.276, 56.704] | -11.400 [-15.430, -7.370] | -0.181 [-0.228, -0.134] | 66.4 s |
| `v2b_s1` | `NeuralRolloutPIMC` | `NeuralBeliefPIMC(128)` | 300 | 59.902 [59.031, 60.773] | -1.333 [-5.745, +3.078] | +0.007 [-0.048, +0.061] | 258.3 s |
| `v2b_s1` | `NeuralDepth1PIMC` | `NeuralBeliefPIMC(128)` | 300 | 53.680 [52.809, 54.551] | -22.167 [-27.236, -17.097] | -0.343 [-0.405, -0.282] | 38.7 s |
| `v2b_s1` | `NeuralRolloutPIMC` | `NeuralDirect(QHybrid)` | 300 | 60.912 [60.145, 61.679] | +6.333 [+1.669, +10.998] | +0.088 [+0.033, +0.144] | 256.5 s |
| `v2b_s1` | `NeuralDepth1PIMC` | `NeuralDirect(QHybrid)` | 300 | 55.472 [54.553, 56.390] | -11.667 [-16.647, -6.686] | -0.197 [-0.257, -0.136] | 39.2 s |

Two clear conclusions follow from these benchmarks.

- **Depth-1 partial-information value search suffers from information-perspective asymmetry.** `NeuralDepth1PIMC` lost by -18.4 to -22.2 percentage points against `NeuralBeliefPIMC(128)` on both `v1` and tie-safe `v2b_s1`. When a candidate move wins the trick, the leaf evaluates the value head from the acting player's true hand. When a candidate move loses the trick, the leaf switches to the trick-winning opponent's sampled hand and drops the acting player's private hand information. That asymmetry creates a strong bias whenever the acting hand is above or below average. Future depth-limited search requires a four-hand critic trained specifically for perfect-information sampled worlds.
- **Full neural rollouts match 128-world heuristic-rollout belief search using four times fewer worlds, but cost roughly 15 times more CPU time.** `NeuralRolloutPIMC(32)` beat zero-search play by +4.50 percentage points on `v1` and +6.33 percentage points on `v2b_s1`, and stayed statistically tied with `NeuralBeliefPIMC(128, FeedAndLead)` on both models. However, pure-Rust scalar inference makes 32-world neural rollouts too slow to match 128-world `FeedAndLead` rollouts at 640,000-record dataset scale without batched or BLAS-accelerated inference.

## Matched 100,000-record rollout ablation (`v2_s1` and `v2_control`)

To test whether replacing `FeedAndLead` rollouts with `v1` neural rollouts improves distilled direct play on identical states, [neural_iter2.rs](../code/src/sueca_solver/examples/neural_iter2.rs) generated 100,000 matched training records (12,500 deals, eight non-forced decisions per deal) and 12,000 matched validation records (1,500 deals) across a fixed mixed trajectory population (40% `v1` self-play, 20% `v1` versus corrected `PIMC(32)`, 20% corrected `PIMC(32)` self-play, and 20% `v1` versus `FeedAndLead`). Both arms shared identical deals, observations, hidden owners, and realized outcomes, differing only in counterfactual Q-targets and `best_card`.

- **Control arm (`v2_control`).** 64-world `NeuralBeliefPIMC(v1, beta = 0.50, FeedAndLead)`.
- **Treatment arm (`v2_s1` seed 101, `v2_s2` seed 202).** 16-world `NeuralRolloutPIMC(v1, beta = 0.50, QHybrid)`.

All three checkpoints trained from scratch on Apple M5 Pro MPS (`--arch-version 2 --epochs 40 --batch-size 1024 --lr 1.5e-3`) with 6x non-trump suit permutation augmentation and best-validation-loss checkpointing (best epochs 25, 24, and 28). Full gate results are archived in [neural-iter2-gate.txt](results/neural-iter2-gate.txt).

- **Rejected across all six gates.** `v2_s1` lost to `v1` by -5.365 percentage points (95% confidence interval -6.202 to -4.528), and `v2_control` lost to `v1` by -4.780 percentage points (-5.576 to -3.984). Both 100k models also trailed `v1` on the belief audit by 0.012 to 0.028 nats. Because `v2_control` used a much stronger teacher than `v1`'s biased sampler yet still lost by nearly 5 percentage points, the loss versus `v1` came from the 6.4x reduction in training deals (12,500 versus 80,000 deals).
- **16-world neural rollouts did not beat 64-world belief-weighted heuristic rollouts on matched states.** Head-to-head over 10,000 paired deals, `v2_s1` scored 59.757 card points, -0.235 percentage points win margin (-1.073 to +0.603), and -0.0125 net match points (-0.0221 to -0.0029) against `v2_control`. Cutting the world budget by four increased per-state Monte Carlo label noise (`q_pts_mae` 4.26 versus 2.97 card points, `policy_match` 49.4% versus 65.5%) and offset the rollout-policy upgrade.

## Scaled 640,000-record belief-PIMC iteration (`v2b_s1` and `v2b_s2`)

To remove the data-scale deficit and isolate the exact uniform sampler, `v1` belief weighting, mixed-population trajectories, and `SUECANN2` upgrades at `v1`'s exact data budget, we generated 640,000 training records (80,000 deals, 71.6 seconds) and 40,000 validation records (5,000 deals, 4.5 seconds) with 128-world `NeuralBeliefPIMC(v1, beta = 0.50, FeedAndLead)`. Two independent seeds (`v2b_s1` seed 101, `v2b_s2` seed 202) trained from scratch for 30 epochs on Apple M5 Pro MPS (`--arch-version 2 --batch-size 1024 --lr 1.5e-3`).

On the 40,000-record held-out validation set, `v2b_s1` (epoch 30) reached `belief_ce = 0.9886`, `belief_acc = 45.46%`, `q_pts_mae = 1.92` card points (half of `v1`'s 3.84 card points), `q_win_mae = 0.0451`, `policy_match = 72.87%`, `early_pts_regret = 0.245` card points, and `late_win_regret = 0.89` percentage points. Seed `v2b_s2` (epoch 29) matched closely (`belief_ce = 0.9863`, `belief_acc = 45.60%`, `q_pts_mae = 1.93` card points, `policy_match = 72.78%`).

### Six-gate promotion audit (`v2b_s1` and `v2b_s2`)

Full raw results live in [neural-iter2b-gate.txt](results/neural-iter2b-gate.txt) (10,000 paired direct deals, 3,000 paired 128-world search deals, and 500-deal belief audits, seed `20261227`).

| Gate | Comparison | Paired deals | Card points | Win margin (pp) | Net match points | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 1. Direct | `v2b_s1 QHybrid` vs `v1 QHybrid` | 10,000 | 61.550 [61.424, 61.676] | +5.120 [+4.344, +5.896] | +0.080 [+0.071, +0.089] | Pass |
| 1. Direct | `v2b_s2 QHybrid` vs `v1 QHybrid` | 10,000 | 61.645 [61.519, 61.772] | +4.800 [+4.024, +5.576] | +0.080 [+0.071, +0.088] | Pass |
| 2. Reference | `v2b_s1 QHybrid` vs Corrected `PIMC(128, FeedAndLead)` | 3,000 | 59.814 [59.583, 60.045] | -0.683 [-2.118, +0.751] | -0.023 [-0.039, -0.006] | Partial (closed +3.92 pp; still `FeedAndLead` rollouts) |
| 3. Teacher | `v2b_s1 NeuralBeliefPIMC(128)` vs `v1 NeuralBeliefPIMC(128)` | 3,000 | 59.985 [59.799, 60.170] | +0.133 [-1.036, +1.303] | +0.001 [-0.013, +0.015] | Tie (inconclusive) |
| 3. Teacher | `v2b_s1 QHybrid` vs `v1 NeuralBeliefPIMC(128)` | 3,000 | 59.594 [59.361, 59.827] | -3.317 [-4.707, -1.927] | -0.050 [-0.066, -0.033] | Closed +2.92 pp vs `v1` (-6.23 pp) |
| 4. Partner | Paired `v2b_s1 - v1` with `FeedAndLead` partner | 10,000 | +0.922 [+0.792, +1.052] | +3.185 [+2.318, +4.052] | +0.045 [+0.036, +0.055] | Pass |
| 4. Partner | Paired `v2b_s1 - v1` with Corrected `PIMC(32)` partner | 3,000 | +0.880 [+0.633, +1.128] | +3.150 [+1.583, +4.717] | +0.043 [+0.025, +0.061] | Pass |
| 4. Partner | Paired `v2b_s1 - v1` with `v2b_s2 QHybrid` partner | 10,000 | +0.793 [+0.658, +0.928] | +2.455 [+1.599, +3.311] | +0.043 [+0.033, +0.052] | Pass |
| 5. Cross-play | `(v2b_s1, v2b_s2)` vs `(v1, v1)` | 10,000 | 61.566 [61.440, 61.693] | +4.870 [+4.092, +5.648] | +0.081 [+0.072, +0.090] | Pass |
| 5. Gap | Paired self-play minus cross-play gap | 10,000 | -0.016 [-0.143, +0.111] | +0.250 [-0.565, +1.065] | -0.001 [-0.010, +0.009] | Pass (zero convention gap) |

### Gate 6 belief audit (500 deals per population, non-forced tricks 0 to 8)

| Population | Model | Log-loss (nats) | Model minus exact public (nats) | Accuracy (%) | Accuracy minus exact public (pp) |
| --- | --- | ---: | ---: | ---: | ---: |
| `NeuralDirect(v1)` self-play (245,903 cards) | Exact public | 1.0331 [1.0291, 1.0371] | 0.0000 | 39.30 [39.02, 39.58] | 0.00 |
| `NeuralDirect(v1)` self-play | `v1` | 1.0055 [1.0007, 1.0103] | -0.0276 [-0.0309, -0.0244] | 44.02 [43.59, 44.45] | +4.72 [+4.33, +5.11] |
| `NeuralDirect(v1)` self-play | `v2_control` (100k) | 1.0203 [1.0161, 1.0245] | -0.0128 [-0.0152, -0.0103] | 42.73 [42.34, 43.11] | +3.42 [+3.09, +3.76] |
| `NeuralDirect(v1)` self-play | `v2b_s1` (640k) | **0.9806** [0.9755, 0.9856] | **-0.0525** [-0.0561, -0.0489] | **46.35** [45.90, 46.79] | **+7.04** [+6.64, +7.44] |
| Corrected `PIMC(32)` self-play (245,290 cards) | Exact public | 1.0347 [1.0307, 1.0387] | 0.0000 | 39.14 [38.86, 39.42] | 0.00 |
| Corrected `PIMC(32)` self-play | `v1` | 1.0022 [0.9973, 1.0071] | -0.0325 [-0.0354, -0.0296] | 43.87 [43.41, 44.33] | +4.73 [+4.34, +5.11] |
| Corrected `PIMC(32)` self-play | `v2_control` (100k) | 1.0301 [1.0256, 1.0345] | -0.0046 [-0.0071, -0.0021] | 41.64 [41.22, 42.05] | +2.50 [+2.14, +2.85] |
| Corrected `PIMC(32)` self-play | `v2b_s1` (640k) | **0.9979** [0.9925, 1.0033] | **-0.0368** [-0.0404, -0.0331] | **44.76** [44.27, 45.25] | **+5.61** [+5.20, +6.02] |

## Honest promotion verdict and next bottleneck

- **Promote `v2b_s1` as the new zero-search neural baseline (`+5.120` percentage points over `v1`).** `v2b_s1` passes Gate 1 (both independent seeds around +5 percentage points), Gate 4 (positive single-seat gains of +2.46 to +3.19 percentage points across all three partner types), Gate 5 (no fragile self-play convention gap), and Gate 6 (sharper hidden-card beliefs on both held-out populations, reaching -0.0525 nats below exact public marginals on neural play). Zero-search `v2b_s1` now plays nearly level with exact-uniform 128-world `PIMC(128, FeedAndLead)` (-0.683 percentage points, confidence interval spanning zero) in a single forward pass.
- **Do not claim escape from heuristic-rollout bias yet.** Gate 3 (`v2b_s1 NeuralBeliefPIMC(128, FeedAndLead)` versus `v1 NeuralBeliefPIMC(128, FeedAndLead)`) finished in a tie (+0.133 percentage points, -1.036 to +1.303) because both search teachers still roll out with `FeedAndLead`. Breaking past `FeedAndLead` rollouts in Iteration 3 requires either a four-hand perfect-information critic head for unbiased depth-1 PIMC leaf evaluation (fast enough to scale to 640,000+ records) or batched / BLAS-accelerated neural rollouts at 64+ worlds.

## Reproducing the runs

```bash
# 1. Benchmark neural search modes on v1 and v2b_s1
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example neural_iter2 -- \
  compare-search code/checkpoints/neural/neural_teacher_v1.bin 500 32 128 20261226
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example neural_iter2 -- \
  compare-search code/checkpoints/neural/neural_teacher_v2b_s1.bin 300 32 128 20261232

# 2. Generate 100k matched control vs neural-rollout datasets and train v2_control, v2_s1, v2_s2
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example neural_iter2 -- \
  generate-matched code/checkpoints/neural/neural_teacher_v1.bin /tmp/iter2_val_c.bin /tmp/iter2_val_n.bin 1500 8 64 16 rollout 20261229
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example neural_iter2 -- \
  generate-matched code/checkpoints/neural/neural_teacher_v1.bin /tmp/iter2_train_c.bin /tmp/iter2_train_n.bin 12500 8 64 16 rollout 20261228

# 3. Generate 640k belief-PIMC datasets and train v2b_s1 and v2b_s2
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example neural_iter2 -- \
  generate-belief code/checkpoints/neural/neural_teacher_v1.bin /tmp/iter2b_val.bin 5000 8 128 20261231
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example neural_iter2 -- \
  generate-belief code/checkpoints/neural/neural_teacher_v1.bin /tmp/iter2b_train.bin 80000 8 128 20261230
uv run --with torch --with numpy python3 code/scripts/train_neural_teacher.py \
  --arch-version 2 --train /tmp/iter2b_train.bin --val /tmp/iter2b_val.bin \
  --out code/checkpoints/neural/neural_teacher_v2b_s1.bin --epochs 30 --batch-size 1024 --lr 1.5e-3 --seed 101
uv run --with torch --with numpy python3 code/scripts/train_neural_teacher.py \
  --arch-version 2 --train /tmp/iter2b_train.bin --val /tmp/iter2b_val.bin \
  --out code/checkpoints/neural/neural_teacher_v2b_s2.bin --epochs 30 --batch-size 1024 --lr 1.5e-3 --seed 202

# 4. Run six-gate promotion tournament
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example neural_iter2 -- \
  gate code/checkpoints/neural/neural_teacher_v1.bin \
  code/checkpoints/neural/neural_teacher_v2_control.bin \
  code/checkpoints/neural/neural_teacher_v2b_s1.bin \
  code/checkpoints/neural/neural_teacher_v2b_s2.bin 10000 3000 128 20261227
```
