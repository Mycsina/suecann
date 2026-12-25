# Multi-task neural Sueca teacher and belief-weighted PIMC

Upgrading PIMC's internal heuristic rollout policy by +7.04 pp yielded only +1.24 to +1.54 pp head-to-head against legacy `PIMC(32)` ([pimc-rollout-upgrade.md](pimc-rollout-upgrade.md)). Section 3 of the research plan calls for a conventional neural network with trainable weights and explicit game history that learns hidden-card ownership, legal-card Q-values, and hand-win probability jointly.

This milestone builds the end-to-end Rust and PyTorch multi-task neural teacher (`SuecaMultiTaskNet` v1), verifies numerical parity between PyTorch and pure-Rust inference, and benchmarks both zero-search neural play and neural belief-weighted PIMC against `Heuristic(current)`, `FeedAndLead`, `PIMC(32)`, and `PIMC(128)`.

## Architecture and data pipeline

Observations are canonicalized before encoding so suit 0 is always trump and seats are relative to the acting player along Sueca's turn order (`0 = self`, `1 = next opponent`, `2 = partner`, `3 = previous opponent`). All features are strictly observable, verified by a 100-deal hidden-hand permutation invariance test in [neural.rs](../code/src/sueca_solver/src/neural.rs).

- **History encoder.** Learned card (`32`), relative-seat (`8`), and trick-position (`8`) embeddings fed into a 1-layer `GRU(48 -> 128)` over all previously played cards (`0..=39` plies). Empty histories output an exact zero hidden vector.
- **State trunk.** Concatenate the 128-dim GRU state with 188 observable state features (canonical ego hand, played mask, legal mask, current trick cards/length/winner, publicly known voids for the three unseen players, trick number, trick points, team scores, and trump counts), project to `256` with LayerNorm and tanh-GELU, and pass through 3 residual blocks (`2.45 MB` total in `SUECANN1` float32 binary format).
- **Multi-task heads.**
  1. Hidden-card ownership (`40 x 3` logits over `{LHO, partner, RHO}`, trained with masked cross-entropy on unseen cards).
  2. Legal-card expected points (`40` scalars, SmoothL1 loss against teacher `points_ev / 120`).
  3. Legal-card strict-win probability (`40` logits, BCE loss against teacher `strict_win_prob`).
  4. Policy imitation (`40` legal-masked logits, cross-entropy against teacher `LateStrictWin` choice).
  5. State value (`2` outputs: final hand win logit and final card points).

### Dataset and training

[neural_dataset.rs](../code/src/sueca_solver/examples/neural_dataset.rs) generated 640,000 training records (80,000 deals, 8 sampled non-forced decisions per deal) and 40,000 held-out validation records (5,000 deals, disjoint seed) in 6.9 seconds using a mixed population (70% `PIMC(16, FeedAndLead)` self-play, 15% vs `PIMC(16, HeuristicCurrent)`, 15% vs `FeedAndLead`) with `PIMC-LateStrictWin(64, FeedAndLead)` counterfactual Q-targets and exact hidden-card ownership labels.

[train_neural_teacher.py](../code/scripts/train_neural_teacher.py) trained for 25 epochs on Apple M5 Pro MPS (`batch_size = 1024`, `AdamW`, `lr = 1.5e-3`, cosine schedule) with on-the-fly 6x non-trump suit permutation augmentation (`3.84M` effective training states). Eight-record Rust-to-PyTorch forward-pass parity passed with maximum absolute error `2.15e-6`.

```bash
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example neural_dataset -- /tmp/sueca_train_80k.bin 80000 8 64 812345
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example neural_dataset -- /tmp/sueca_val_5k.bin 5000 8 64 991234
uv run --with torch --with numpy python3 code/scripts/train_neural_teacher.py --train /tmp/sueca_train_80k.bin --val /tmp/sueca_val_5k.bin --out code/checkpoints/neural/neural_teacher_v1.bin --epochs 25 --batch-size 1024 --lr 1.5e-3 --seed 42
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example neural_eval -- code/checkpoints/neural/neural_teacher_v1.bin 2000 32 941203
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example neural_eval -- code/checkpoints/neural/neural_teacher_v1.bin 2000 128 941203
```

Raw evaluation outputs live in [neural-teacher-v1-eval.txt](results/neural-teacher-v1-eval.txt) (32 worlds) and [neural-teacher-v1-eval-w128.txt](results/neural-teacher-v1-eval-w128.txt) (128 worlds).

## Validation and hidden-card belief accuracy

At epoch 25 on the 40,000-record held-out set, `SuecaMultiTaskNet` v1 reached `belief_ce = 1.0047` (vs uniform `ln(3) = 1.0986`), `belief_acc = 43.71%`, `q_pts_mae = 3.84` card points, `q_win_mae = 0.0799`, `policy_match = 69.30%`, and `q_regret = 0.505` card points.

Evaluated in Rust across 500 fresh held-out `FeedAndLead` self-play deals (300,000 unseen card predictions):

| Phase (0-indexed tricks) | Unseen card predictions | Raw accuracy | Raw log-loss | Void-masked accuracy | Void-masked log-loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform 3-seat baseline | 300,000 | 33.33% | 1.0986 | 33.33% | 1.0986 |
| Early (tricks 0–2) | 153,000 | 37.80% | 1.0656 | 37.80% | 1.0654 |
| Mid (tricks 3–4) | 72,000 | 46.04% | 0.9827 | 46.04% | 0.9818 |
| Late (tricks 5–9) | 75,000 | 56.49% | 0.8359 | 56.49% | 0.8338 |
| All tricks (0–9) | 300,000 | 44.45% | 0.9883 | 44.45% | 0.9874 |

Raw accuracy equals void-masked accuracy in every phase, showing that the GRU history encoder tracks public voids from the play sequence without relying on hard post-masking.

## Playing strength (2,000 paired deals, 4,000 hands per matchup)

All matchups play both seat orientations per deal with deal-clustered 95% confidence intervals.

| Challenger | Opponent | Card points | Strict wins (challenger vs opp) | Win margin (pp) | Net match points | Wall clock (18t) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `NeuralDirect(QHybrid)` | `Heuristic(current)` | 65.987 [+65.666, +66.307] | 61.35% vs 37.08% | +24.275 [+22.197, +26.353] | +0.315 [+0.292, +0.337] | 0.56 s |
| `NeuralDirect(QHybrid)` | `FeedAndLead` | 63.782 [+63.476, +64.088] | 58.33% vs 40.58% | +17.750 [+15.760, +19.740] | +0.221 [+0.199, +0.243] | 0.57 s |
| `NeuralDirect(Policy)` | `FeedAndLead` | 64.398 [+64.093, +64.704] | 57.03% vs 41.33% | +15.700 [+13.757, +17.643] | +0.215 [+0.194, +0.237] | 0.60 s |
| `NeuralDirect(QHybrid)` | `PIMC(32, HeuristicCurrent)` | 60.817 [+60.495, +61.138] | 51.58% vs 47.13% | +4.450 [+2.532, +6.368] | +0.043 [+0.021, +0.065] | 0.68 s |
| `NeuralDirect(QHybrid)` | `PIMC(32, FeedAndLead)` | 60.709 [+60.401, +61.016] | 51.30% vs 47.38% | +3.925 [+2.052, +5.798] | +0.033 [+0.011, +0.054] | 0.69 s |
| `NeuralDirect(QHybrid)` | `PIMC(128, HeuristicCurrent)` | 60.190 [+59.889, +60.490] | 50.05% vs 48.45% | +1.600 [−0.286, +3.486] | +0.004 [−0.018, +0.025] | 0.93 s |
| `NeuralDirect(QHybrid)` | `PIMC(128, FeedAndLead)` | 59.970 [+59.666, +60.274] | 50.35% vs 48.65% | +1.700 [−0.192, +3.592] | −0.003 [−0.025, +0.018] | 1.06 s |
| `NeuralBeliefPIMC(128, β=0.25, os=1)` | `PIMC(128, FeedAndLead)` | 60.301 [+60.103, +60.500] | 50.33% vs 48.83% | +1.500 [+0.212, +2.788] | +0.018 [+0.004, +0.033] | 1.62 s |
| `NeuralBeliefPIMC(128, β=0.50, os=1)` | `PIMC(128, FeedAndLead)` | 60.242 [+59.997, +60.488] | 50.30% vs 48.45% | +1.850 [+0.302, +3.398] | +0.023 [+0.005, +0.040] | 1.66 s |
| `NeuralBeliefPIMC(128, β=0.50, os=4)` | `PIMC(128, FeedAndLead)` | 60.504 [+60.198, +60.810] | 49.60% vs 49.00% | +0.600 [−1.251, +2.451] | +0.019 [−0.002, +0.040] | 1.89 s |

## Interpretation

- **Zero-search neural play outperforms 32-world PIMC and matches 128-world PIMC.** `NeuralDirect(QHybrid)` runs a single forward pass with zero Monte Carlo rollouts, plays 4,000 hands in 0.56 seconds, beats `Heuristic(current)` by +24.275 pp (61.35% strict wins versus 55.2% for the archived June WANN champion), beats `PIMC(32, FeedAndLead)` by +3.925 pp, and finishes level with or slightly ahead of `PIMC(128, FeedAndLead)` (+1.700 pp [−0.192, +3.592]). Learning conditional expectations directly from observable history avoids per-decision sampling variance and reduces strategy-fusion noise.
- **Soft belief importance weighting beats uniform 128-world PIMC.** Adding a single root forward pass of neural belief weights (`beta = 0.50`, `oversample = 1`) lifts `PIMC(128, FeedAndLead)` by +1.850 pp [+0.302, +3.398] and +0.023 net match points [+0.005, +0.040]. Hard top-K truncation (`oversample = 4`) narrows world diversity and underperforms soft weighting on strict wins (+0.600 pp vs +1.850 pp).
- **Ready for self-play Iteration 2.** Because `NeuralDirect` runs fast in pure Rust and already exceeds `PIMC(32)` without search, the next teacher leap is replacing `FeedAndLead` heuristic rollouts inside `NeuralBeliefPIMC` with `NeuralDirect` rollouts (or depth-limited neural value lookahead) to train `SuecaMultiTaskNet` v2 beyond heuristic-rollout bias.
