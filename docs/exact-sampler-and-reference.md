# Exact uniform hidden-world sampling and reference tournament

An audit of [pimc.rs](../code/src/sueca_solver/src/pimc.rs) and [rng.rs](../code/src/sueca_solver/src/rng.rs) found two hidden-world sampling defects in the legacy sampler: deterministic ascending-seat backtracking accepted the first feasible assignment (assigning a card forbidden to seat 2 at 100% / 0% / 0% instead of 50% / 50% / 0%), and Fisher-Yates used low linear-congruential bits modulo the remaining count (producing 24.4% / 42.2% / 33.3% on six unconstrained cards).

This milestone replaces the default sampler with an exact four-suit integer DP sampler (`ExactWorldSampler`), preserves the legacy sampler (`sample_world_legacy`, `solve_pimc_rollout_stats_serial_legacy_with_policy`) for historical comparison, evaluates hidden-card beliefs against exact public-information marginals across four trajectory populations, and runs a fresh 3,000-deal 128-world reference tournament.

## Exact sampler and verification

Because cards within the same suit share identical void constraints, exact uniform sampling over all feasible hidden assignments decomposes into two steps in [pimc.rs](../code/src/sueca_solver/src/pimc.rs):

1. Compute an exact suffix DP over the four suits and remaining capacities of the first two hidden seats in `u64` (maximum opening count is `30! / (10! 10! 10!) = 5,550,996,791,340`, well below `u64::MAX`).
2. Sample suit-count allocations `(k0, k1, k2)` proportionally to `multinomial(n_s; k0, k1, k2) * suffix_dp` using SplitMix64 rejection sampling, then unbiasedly shuffle the unseen cards within each suit.

The same DP computes exact public-information marginals `P_public(owner(card) = seat | voids, hand_sizes)` via forward-backward counts. Five unit tests in [pimc.rs](../code/src/sueca_solver/src/pimc.rs) verify the exact opening count, reproduce the legacy sampler's 1,000/1,000 seat-0 bias on the six-card counterexample, pass chi-squared uniformity checks on constrained (60 deals) and unconstrained (90 deals) six-card states, match exhaustive brute-force counts and marginals to `< 1e-12` on an eight-card multi-void state, and confirm seat- and suit-permutation invariance.

```bash
cargo test --locked --release --manifest-path code/Cargo.toml --workspace --all-targets
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example reference_tournament -- code/checkpoints/neural/neural_teacher_v1.bin 500 3000 128 20261225
```

Raw outputs live in [reference-tournament-w128.txt](results/reference-tournament-w128.txt).

## Multi-population belief audit

Evaluated on 500 fresh deals per population (`non-forced decisions, tricks 0 through 8`), comparing frozen `SuecaMultiTaskNet` v1 against exact public-information marginals and a zero-history ablation (`seq_len = 0`) that retains explicit `voids_rel` inputs. Deal-clustered 95% confidence intervals are in nats.

| Trajectory population | Exact public loss / acc | Neural full loss / acc | Neural no-history loss / acc | Gain over exact public (nats) | GRU history gain (nats) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `FeedAndLead` self-play | 1.0276 / 39.63% | 0.9925 / 44.44% | 1.0337 / 39.57% | +0.0351 [+0.0322, +0.0381] | +0.0413 [+0.0385, +0.0440] |
| Corrected `PIMC(32)` self-play | 1.0334 / 39.26% | 0.9987 / 44.27% | 1.0382 / 39.52% | +0.0347 [+0.0317, +0.0377] | +0.0395 [+0.0366, +0.0423] |
| Frozen `NeuralDirect` self-play | 1.0317 / 39.47% | 1.0025 / 44.32% | 1.0368 / 39.66% | +0.0292 [+0.0261, +0.0323] | +0.0343 [+0.0315, +0.0372] |
| Mixed (`Neural` vs `PIMC(32)`) | 1.0326 / 39.40% | 1.0022 / 44.10% | 1.0383 / 39.47% | +0.0304 [+0.0272, +0.0336] | +0.0361 [+0.0330, +0.0392] |

Removing the GRU history drops accuracy back to the exact public-information baseline (39.5% to 39.7%) despite explicit `voids_rel` features. The recurrent history encoder accounts for the full +0.034 to +0.041 nat (+4.7 to +5.0 pp) behavioral inference gain across every tested population.

## Corrected 128-world reference tournament (3,000 fresh deals, 6,000 hands)

All matchups play both seat orientations per deal with deal-clustered 95% confidence intervals.

| Challenger | Opponent | Card points | Win margin (pp) | Net match points | Mean ESS / unique worlds |
| --- | --- | ---: | ---: | ---: | ---: |
| `Corrected PIMC(128, FeedAndLead)` | `Legacy PIMC(128, FeedAndLead)` | 61.305 | +6.300 [+4.815, +7.785] | +0.078 [+0.061, +0.096] | — |
| `Corrected PIMC(128, HeuristicCurrent)` | `Legacy PIMC(128, HeuristicCurrent)` | 61.778 | +7.517 [+6.013, +9.021] | +0.103 [+0.085, +0.120] | — |
| `NeuralDirect(QHybrid)` v1 | `Corrected PIMC(128, FeedAndLead)` | 58.549 | −4.600 [−6.033, −3.167] | −0.083 [−0.100, −0.067] | — |
| `NeuralDirect(QHybrid)` v1 | `Legacy PIMC(128, FeedAndLead)` | 59.954 | +1.383 [−0.031, +2.798] | −0.004 [−0.021, +0.012] | — |
| `NeuralDirect(QHybrid)` v1 | `NeuralBeliefPIMC(128, β=0.50)` | 58.175 | −6.233 [−7.673, −4.794] | −0.106 [−0.123, −0.089] | 93.8 / 107.1 |
| `NeuralBeliefPIMC(128, β=0.10)` | `Corrected PIMC(128, FeedAndLead)` | 60.125 | +1.183 [+0.347, +2.020] | +0.010 [+0.001, +0.020] | 125.8 / 107.0 |
| `NeuralBeliefPIMC(128, β=0.25)` | `Corrected PIMC(128, FeedAndLead)` | 60.274 | +2.600 [+1.543, +3.657] | +0.027 [+0.015, +0.039] | 116.3 / 107.0 |
| `NeuralBeliefPIMC(128, β=0.50)` | `Corrected PIMC(128, FeedAndLead)` | 60.282 | +2.683 [+1.446, +3.921] | +0.030 [+0.016, +0.044] | 94.1 / 107.1 |

## Interpretation

- **Fixing the sampler produced a +6.30 to +7.52 pp jump in PIMC strength.** Removing ascending-seat backtracking bias and modulo shuffle bias accounts for why `NeuralDirect` v1 edged legacy `PIMC(128)` (+1.38 pp) while losing to corrected `PIMC(128)` (−4.60 pp).
- **Neural belief weighting beats corrected uniform `PIMC(128)` on fresh locked deals.** All three soft weights (`beta = 0.10, 0.25, 0.50` with `oversample = 1`) clear zero on card points, strict-win margin, and net match points, peaking at +2.683 pp [+1.446, +3.921] and +0.030 net match points with mean effective sample size 94.1 out of 128 worlds.
- **Current strongest reference teacher.** `NeuralBeliefPIMC(128, beta=0.50, oversample=1, FeedAndLead)` beats `NeuralDirect(QHybrid)` v1 by +6.233 pp [+4.794, +7.673] and corrected uniform `PIMC(128, FeedAndLead)` by +2.683 pp [+1.446, +3.921].
