# Upgrading PIMC rollout policies with validated rules

Our discovered partner-feeding (`FeedD3b`), leading (`L1+L2`), and early trump-conservation (`PimcTrumpAll`) rules substantially beat `Heuristic(current)`. Because `PIMC-LateStrictWin` evaluates candidate moves by finishing sampled worlds with `select_card_heuristic`, this experiment tests whether upgrading PIMC's internal rollout policy strengthens PIMC itself head-to-head.

## Method

Keep `select_card_heuristic` unchanged as the historical baseline and add `RolloutPolicy` (`HeuristicCurrent`, `FeedD3b`, `FeedAndLead`, `V2All`) to [heuristic.rs](../code/src/sueca_solver/src/heuristic.rs) and policy-aware solvers to [pimc.rs](../code/src/sueca_solver/src/pimc.rs). Every rollout policy uses strictly bitboard state without reading `voids`, `current_trick_seats`, or `state.hash`, verified across 300 full differential deals per policy against full simulator play.

Evaluate all policies in [pimc_rollout_upgrade.rs](../code/src/sueca_solver/examples/pimc_rollout_upgrade.rs) across both seat orientations on identical paired deals with deal-clustered 95% confidence intervals.

```bash
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example pimc_rollout_upgrade -- 50000 5000 32 741852
```

Raw outputs live in [pimc-rollout-upgrade.txt](results/pimc-rollout-upgrade.txt).

## Results

### Standalone rollout policies vs `Heuristic(current)` (50,000 paired deals, 100,000 hands)

| Policy | Card points | Individual strict wins | Win margin (pp) | Net match points |
| --- | ---: | ---: | ---: | ---: |
| `FeedD3b` | 61.665 [+61.630, +61.699] | 52.23% | +6.138 [+5.866, +6.410] | +0.086 [+0.083, +0.088] |
| `FeedAndLead` (`FeedD3b + L1 + L2`) | 61.995 [+61.950, +62.040] | 52.69% | +7.039 [+6.729, +7.349] | +0.102 [+0.099, +0.106] |
| `V2All` (`FeedAndLead + PimcTrumpAll`) | 61.572 [+61.520, +61.624] | 52.12% | +5.899 [+5.563, +6.235] | +0.082 [+0.078, +0.086] |

### `PIMC-LateStrictWin(32)` head-to-head and vs `Heuristic(current)` (5,000 paired deals, 10,000 hands)

| Matchup | Card points | Win margin (pp) | Net match points | Wall clock (18t) |
| --- | ---: | ---: | ---: | ---: |
| `PIMC(HeuristicCurrent)` vs `Heuristic(current)` | 65.165 [+64.956, +65.374] | +20.460 [+19.173, +21.747] | +0.281 [+0.266, +0.295] | 0.254 s |
| `PIMC(FeedD3b)` vs `Heuristic(current)` | 65.145 [+64.933, +65.357] | +19.810 [+18.527, +21.093] | +0.278 [+0.264, +0.292] | 0.302 s |
| `PIMC(FeedAndLead)` vs `Heuristic(current)` | 65.114 [+64.903, +65.325] | +20.040 [+18.739, +21.341] | +0.279 [+0.265, +0.293] | 0.327 s |
| `PIMC(V2All)` vs `Heuristic(current)` | 64.802 [+64.591, +65.012] | +18.450 [+17.154, +19.746] | +0.260 [+0.245, +0.274] | 0.349 s |
| `PIMC(FeedD3b)` vs `PIMC(HeuristicCurrent)` | 60.410 [+60.211, +60.609] | +1.120 [−0.028, +2.268] | +0.020 [+0.006, +0.033] | 0.577 s |
| `PIMC(FeedAndLead)` vs `PIMC(HeuristicCurrent)` | 60.338 [+60.142, +60.535] | +1.240 [+0.062, +2.418] | +0.017 [+0.004, +0.031] | 0.602 s |
| `PIMC(V2All)` vs `PIMC(HeuristicCurrent)` | 60.311 [+60.112, +60.511] | +1.540 [+0.367, +2.713] | +0.020 [+0.006, +0.034] | 0.621 s |
| `PIMC(V2All)` vs `PIMC(FeedAndLead)` | 60.032 [+59.838, +60.226] | +0.050 [−1.084, +1.184] | −0.002 [−0.016, +0.011] | 0.695 s |
| `PIMC(FeedAndLead)` vs `PIMC(FeedD3b)` | 60.049 [+59.853, +60.245] | +0.110 [−1.037, +1.257] | −0.004 [−0.017, +0.010] | 0.635 s |

## Interpretation

- **Better rollout policies beat old PIMC head-to-head.** Both `PIMC(FeedAndLead)` (+1.240 pp, +0.338 points) and `PIMC(V2All)` (+1.540 pp, +0.311 points) beat `PIMC(HeuristicCurrent)` across 10,000 hands on all three metrics.
- **Exact opponent modeling still favors matching the opponent.** Against unmodified `Heuristic(current)`, `PIMC(HeuristicCurrent)` retains the highest win margin (+20.460 pp versus +20.040 pp for `FeedAndLead` and +18.450 pp for `V2All`) because its rollouts exactly predict how `Heuristic(current)` plays.
- **Diminishing returns from heuristic rollouts motivate a neural teacher.** A +7.04 pp stronger standalone heuristic lifts PIMC-32 head-to-head by only +1.24 to +1.54 pp. Pushing much further requires learned hidden-card beliefs (non-uniform world weighting from play history) and learned card-value functions.
