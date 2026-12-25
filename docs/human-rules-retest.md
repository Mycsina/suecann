# Revalidating human rules against frozen neural v1 and corrected PIMC

Earlier human-rule experiments evaluated partner feeding, leading, and trump-or-discard rules against legacy PIMC opponents before fixing the hidden-world sampler ([exact-sampler-and-reference.md](exact-sampler-and-reference.md)). This experiment re-tests the frozen rules and their direct incremental contrasts against two stronger independent reference populations: frozen `NeuralDirect(QHybrid)` v1 and corrected uniform `PIMC(32, FeedAndLead)`.

## Method

Run [human_rules_retest.rs](../code/src/sueca_solver/examples/human_rules_retest.rs) across four environments on 3,000 fresh paired deals (6,000 hands) per environment under seed `31415926`:

- **Env 1:** 2-seat adoption versus frozen `NeuralDirect(QHybrid)` v1 opponents.
- **Env 2:** 1-seat adoption with a frozen `NeuralDirect(QHybrid)` v1 partner and frozen v1 opponents.
- **Env 3:** 2-seat adoption versus corrected `PIMC(32, FeedAndLead)` opponents.
- **Env 4:** 1-seat adoption with a corrected `PIMC(32, FeedAndLead)` partner and corrected `PIMC(32)` opponents.

Every environment evaluates unmodified `Heuristic(current)` alongside nine frozen arms (`Depth2`, `Depth3b`, `L1`, `LateTree`, `Depth2+L1`, `Depth2+L1+LateTree`, `Depth2+L1+L2`, `Depth2+L1+PimcTrumpAll`, and `Depth2+L1+L3`), plus six direct paired incremental contrasts with deal-clustered 95% confidence intervals.

```bash
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example human_rules_retest -- code/checkpoints/neural/neural_teacher_v1.bin 3000 32 31415926
```

Raw outputs live in [human-rules-retest.txt](results/human-rules-retest.txt).

## Cumulative bundle results versus `Heuristic(current)`

Values show arm minus `Heuristic(current)` on card points and individual win margin (percentage points, deal-clustered 95% intervals).

| Arm | Env 1: 2-seat vs Neural v1 | Env 2: 1-seat at Neural v1 table | Env 3: 2-seat vs Corrected PIMC-32 | Env 4: 1-seat at Corrected PIMC-32 table |
| --- | ---: | ---: | ---: | ---: |
| `Depth2` | +1.454 / +3.833 [+2.517, +5.149] | +0.597 / +1.250 [+0.421, +2.079] | +1.393 / +4.050 [+2.781, +5.319] | +0.424 / +2.083 [+1.240, +2.926] |
| `Depth3b` | +1.394 / +3.717 [+2.435, +4.998] | +0.647 / +1.617 [+0.829, +2.405] | +1.383 / +4.067 [+2.836, +5.297] | +0.442 / +1.967 [+1.154, +2.780] |
| `L1` | +0.446 / +1.767 [+0.910, +2.624] | +0.117 / +0.317 [−0.201, +0.834] | +0.427 / +1.683 [+0.811, +2.556] | +0.085 / +0.550 [−0.016, +1.116] |
| `Depth2+L1` | +1.838 / +5.450 [+3.951, +6.949] | +0.713 / +1.367 [+0.398, +2.336] | +1.789 / +5.633 [+4.146, +7.121] | +0.516 / +2.683 [+1.669, +3.698] |
| `Depth2+L1+LateTree` | +1.859 / +5.583 [+4.078, +7.089] | +0.764 / +1.417 [+0.403, +2.430] | +1.900 / +6.500 [+4.990, +8.010] | +0.525 / +2.917 [+1.878, +3.955] |
| `Depth2+L1+L2` | +2.075 / +6.533 [+5.001, +8.066] | +0.781 / +1.717 [+0.713, +2.720] | +1.943 / +6.167 [+4.655, +7.678] | +0.626 / +3.067 [+2.024, +4.109] |

## Direct incremental contrasts

| Incremental contrast | Env 1 (2-seat Neural) pts / win margin | Env 2 (1-seat Neural) pts / win margin | Env 3 (2-seat PIMC-32) pts / win margin | Env 4 (1-seat PIMC-32) pts / win margin |
| --- | ---: | ---: | ---: | ---: |
| `Depth3b - Depth2` | −0.061 [−0.104, −0.017] / −0.117 pp | +0.050 [+0.010, +0.090] / +0.367 [+0.082, +0.651] pp | −0.010 / +0.017 pp | +0.018 / −0.117 pp |
| `(Depth2+L1) - Depth2` | +0.383 / +1.617 [+0.780, +2.453] pp | +0.117 [+0.036, +0.197] / +0.117 pp | +0.396 / +1.583 [+0.741, +2.425] pp | +0.092 / +0.600 [+0.025, +1.175] pp |
| `+ LateTree` over `Depth2+L1` | +0.022 / +0.133 pp | +0.051 [+0.018, +0.085] / +0.050 pp | +0.111 / +0.867 [+0.401, +1.332] pp | +0.009 / +0.233 pp |
| `+ L2` over `Depth2+L1` | +0.237 / +1.083 [+0.673, +1.493] pp | +0.068 / +0.350 [+0.099, +0.601] pp | +0.154 / +0.533 [+0.158, +0.908] pp | +0.110 / +0.383 [+0.129, +0.638] pp |
| `+ PimcTrumpAll` over `Depth2+L1` | +0.048 / +0.683 [−0.354, +1.721] pp | +0.063 / +0.233 [−0.507, +0.974] pp | +0.085 / +0.267 [−0.815, +1.348] pp | +0.136 [+0.033, +0.239] / +0.183 pp |
| `+ L3` over `Depth2+L1` | −0.045 / +0.200 pp | −0.142 / −0.700 pp | −0.077 / +0.150 pp | +0.044 / −1.033 pp |

## Interpretation

- **Keep `Depth2` as the default partner-feeding rule.** Direct paired differences between `Depth3b` and `Depth2` are near zero and split in sign across environments (−0.061 points in Env 1, +0.050 points in Env 2, −0.010 and +0.018 points in Envs 3 and 4). The extra off-suit Ace exception does not earn its complexity over `Depth2`.
- **`Depth2 + L1 + L2` is the strongest compact human rule set.** Adding `L1` and `L2` incrementally clears zero on card points in all four environments, and `L2` clears zero on card points, strict-win margin, and net match points in every single environment (+0.35 to +1.08 pp win margin), bringing total gains to +6.53 pp (2-seat Neural), +1.72 pp (1-seat Neural), +6.17 pp (2-seat corrected PIMC-32), and +3.07 pp (1-seat corrected PIMC-32).
- **Retire `L3` and treat `PimcTrumpAll` as unconfirmed in combined play.** Once `Depth2+L1` is active, `PimcTrumpAll` shows no statistically clear strict-win lift in any environment (every win-margin interval crosses zero), while `L3` is neutral to negative (−0.70 and −1.03 pp in single-seat play). `LateTree` stays non-negative everywhere and adds +0.87 pp against corrected `PIMC-32` in 2-seat play.
