# Partner-feeding robustness and rule interactions

[Partner-feeding rule discovery](partner-feeding.md) found that a compact rule for feeding a winning partner lifted repeated full-hand strict wins by +3.103 percentage points against `Heuristic(current)`. That test held opponent and partner policies fixed at `Heuristic(current)` and evaluated feeding in isolation.

This experiment tests two follow-on questions on fresh deals using frozen rules from prior runs.

1. Does the partner-feeding gain survive repeated use for one seat and for both teammates against stronger `PIMC-LateStrictWin` opponents and heterogeneous partners?
2. How do partner-feeding rules interact with trump-or-discard rules when both run together on identical deals?

## Method

All frozen rules run inside [feeding_robustness.rs](../code/src/sueca_solver/examples/feeding_robustness.rs) as overlays on `Heuristic(current)` while leaving `heuristic.rs` unchanged.

- **Frozen partner-feeding rules** (tricks 1 through 9, third or fourth to play, partner currently winning, at least two legal non-trump cards with different point values):
  - `AlwaysFeedMax`: play the highest-point legal non-trump card (folk rule).
  - `Depth2`: play `feed_max` when following the led suit or when partner is secure against the remaining opponent (accounting for publicly known voids), else play `play_low`.
  - `Depth3`: same as `Depth2`, except play `play_low` instead of discarding an off-suit Ace.
  - `Depth3b`: same as `Depth2`, except play `feed_non_master` instead of discarding an off-suit Ace.
- **Frozen trump-or-discard rules** (unable to follow a non-trump lead, opponent winning, holding both a winning trump and a non-trump discard):
  - `LateTree`: frozen depth-3 heuristic tree on tricks 7 through 9 from [strategy-discovery.md](strategy-discovery.md).
  - `PimcTrumpLate`: discard when `trick_points <= 2` and the discard is not a suit master, restricted to tricks 7 through 9.
  - `PimcTrumpAll`: the same two-condition PIMC rule applied across tricks 1 through 9.

Feeding eligibility requires partner to be winning and trump eligibility requires an opponent to be winning, so the two rule families never fire on the same decision. Every deal runs in both seat orientations (focal seat 0 and focal seat 1). `PIMC-LateStrictWin` seats use deterministic seeds keyed only by `(base_seed, deal_idx, orientation, trick_number, cards_played_in_trick, current_player)` so paired arms draw identical sampled worlds at matching states. All 95% confidence intervals cluster paired differences at the deal level.

```bash
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example feeding_robustness -- part-a 20000 2500 16 719203
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example feeding_robustness -- pimc32 2500 829301
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example feeding_robustness -- part-b 50000 3000 16 913457
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example feeding_robustness -- part-b 1 3000 16 123457
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example feeding_robustness -- part-b 1 2000 32 913457
```

Raw outputs are archived in [part-a](results/feeding-robustness-part-a.txt), [pimc32](results/feeding-robustness-pimc32.txt), [part-b](results/feeding-robustness-part-b.txt), [part-b PIMC-16 replication](results/feeding-robustness-part-b-pimc16-seed2.txt), and [part-b PIMC-32](results/feeding-robustness-part-b-pimc32.txt).

## Partner-feeding robustness across table strengths

Every row reports the rule minus unmodified `Heuristic(current)` with deal-clustered 95% intervals.

| Environment | Adoption | Deals (hands) | Rule | Changed actions | Card points | Strict wins (pp) | Net match points |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| All `Heuristic(current)` | 1-seat | 20,000 (40k) | `AlwaysFeedMax` | 25,581 | +0.756 [+0.704, +0.809] | +1.282 [+1.081, +1.484] | +0.037 [+0.033, +0.041] |
| All `Heuristic(current)` | 1-seat | 20,000 (40k) | `Depth2` | 18,932 | +0.820 [+0.777, +0.864] | +1.422 [+1.244, +1.601] | +0.040 [+0.036, +0.044] |
| All `Heuristic(current)` | 1-seat | 20,000 (40k) | `Depth3b` | 17,896 | +0.801 [+0.759, +0.843] | +1.413 [+1.240, +1.585] | +0.039 [+0.036, +0.043] |
| All `Heuristic(current)` | 2-seat | 20,000 (40k) | `AlwaysFeedMax` | 48,940 | +1.565 [+1.497, +1.633] | +2.695 [+2.435, +2.955] | +0.077 [+0.071, +0.082] |
| All `Heuristic(current)` | 2-seat | 20,000 (40k) | `Depth2` | 37,153 | +1.730 [+1.673, +1.786] | +3.035 [+2.802, +3.268] | +0.086 [+0.081, +0.091] |
| All `Heuristic(current)` | 2-seat | 20,000 (40k) | `Depth3b` | 35,232 | +1.690 [+1.635, +1.745] | +2.980 [+2.754, +3.206] | +0.084 [+0.080, +0.089] |
| `Heuristic(old)` opps | 2-seat | 20,000 (40k) | `Depth2` | 36,470 | +1.713 [+1.656, +1.771] | +3.235 [+2.996, +3.474] | +0.088 [+0.083, +0.093] |
| `Heuristic(old)` opps | 2-seat | 20,000 (40k) | `Depth3b` | 35,058 | +1.729 [+1.674, +1.784] | +3.255 [+3.024, +3.486] | +0.089 [+0.084, +0.094] |
| `Heuristic(old)` partner | 1-seat | 20,000 (40k) | `Depth2` | 16,456 | +0.671 [+0.632, +0.711] | +1.172 [+1.004, +1.341] | +0.034 [+0.031, +0.038] |
| `Heuristic(old)` partner | 1-seat | 20,000 (40k) | `Depth3b` | 15,585 | +0.693 [+0.656, +0.731] | +1.250 [+1.087, +1.413] | +0.036 [+0.032, +0.039] |
| `PIMC-16` opps | 1-seat | 2,500 (5k) | `AlwaysFeedMax` | 3,718 | +0.595 [+0.407, +0.784] | +1.440 [+0.752, +2.128] | +0.034 [+0.020, +0.049] |
| `PIMC-16` opps | 1-seat | 2,500 (5k) | `Depth2` | 2,462 | +0.752 [+0.596, +0.908] | +1.560 [+0.990, +2.130] | +0.041 [+0.028, +0.053] |
| `PIMC-16` opps | 1-seat | 2,500 (5k) | `Depth3b` | 2,379 | +0.759 [+0.606, +0.912] | +1.580 [+1.014, +2.146] | +0.041 [+0.029, +0.053] |
| `PIMC-16` opps | 2-seat | 2,500 (5k) | `AlwaysFeedMax` | 7,079 | +1.132 [+0.876, +1.388] | +2.260 [+1.352, +3.168] | +0.066 [+0.047, +0.086] |
| `PIMC-16` opps | 2-seat | 2,500 (5k) | `Depth2` | 4,720 | +1.464 [+1.252, +1.676] | +2.900 [+2.129, +3.671] | +0.080 [+0.064, +0.097] |
| `PIMC-16` opps | 2-seat | 2,500 (5k) | `Depth3b` | 4,565 | +1.474 [+1.266, +1.681] | +3.100 [+2.330, +3.870] | +0.083 [+0.066, +0.099] |
| `PIMC-16` partner & opps | 1-seat | 2,500 (5k) | `AlwaysFeedMax` | 2,521 | +0.286 [+0.125, +0.446] | +0.340 [−0.245, +0.925] | +0.010 [−0.002, +0.023] |
| `PIMC-16` partner & opps | 1-seat | 2,500 (5k) | `Depth2` | 1,726 | +0.506 [+0.374, +0.638] | +0.800 [+0.308, +1.292] | +0.023 [+0.013, +0.034] |
| `PIMC-16` partner & opps | 1-seat | 2,500 (5k) | `Depth3b` | 1,599 | +0.530 [+0.404, +0.656] | +0.900 [+0.426, +1.374] | +0.026 [+0.016, +0.037] |
| `PIMC-32` opps | 2-seat | 2,500 (5k) | `AlwaysFeedMax` | 7,159 | +1.175 [+0.929, +1.422] | +1.720 [+0.858, +2.582] | +0.055 [+0.037, +0.074] |
| `PIMC-32` opps | 2-seat | 2,500 (5k) | `Depth2` | 4,853 | +1.374 [+1.170, +1.577] | +2.000 [+1.262, +2.738] | +0.067 [+0.051, +0.083] |
| `PIMC-32` opps | 2-seat | 2,500 (5k) | `Depth3b` | 4,684 | +1.375 [+1.174, +1.575] | +2.060 [+1.338, +2.782] | +0.070 [+0.054, +0.085] |

Key findings from Part A:

- **The feeding gain survives every tested environment.** `Depth2` and `Depth3b` lift strict hand wins by +2.90 to +3.10 pp against `PIMC-16` opponents and +2.00 to +2.06 pp against `PIMC-32` opponents when both teammates adopt the rule.
- **Unconditional feeding degrades at a strong table.** When one `Heuristic(current)` seat sits with a `PIMC-16` partner against `PIMC-16` opponents, `AlwaysFeedMax` drops to +0.340 pp [−0.245, +0.925] in strict wins and +0.010 [−0.002, +0.023] in net match points. `Depth2` (+0.800 pp) and `Depth3b` (+0.900 pp) remain positive while changing 32% to 37% fewer actions.
- **Single-seat adoption works without partner coordination.** One player applying `Depth2` or `Depth3b` gains +1.17 to +1.25 pp with a `Heuristic(old)` partner, +1.56 to +1.58 pp against `PIMC-16` opponents, and +0.80 to +0.90 pp with a `PIMC-16` partner.
- **`Depth3b` edges `Depth2` at stronger and heterogeneous tables, within overlapping intervals.** Point estimates favor `Depth3b` over `Depth2` in every non-homogeneous environment, while `Depth2` is simpler by one condition.

Note on measurement: the raw logs also print legacy paired-deal wins (`mean_pts > 60`). On symmetric `All-Heuristic(current)` baselines, every baseline deal averages exactly 60.000 points across seat swaps (0% strict paired wins), so even a losing rule produces a large positive legacy paired-deal delta (+26.08 pp for `PimcTrumpAll` despite losing −0.161 card points). Use individual-hand strict wins, win margin, card points, and net match points instead.

## 2×2 factorial interactions between feeding and trump rules

Both teammates adopt the focal rules on identical deals. Interaction is `I = both - feeding - trump + baseline`.

### Against `Heuristic(current)` opponents (50,000 deals, 100,000 hands, seed 913457)

| Pair | Feeding alone (pts / strict wins) | Trump alone (pts / strict wins) | Both together (pts / strict wins) | Interaction `I` (pts / strict wins) |
| --- | ---: | ---: | ---: | ---: |
| `Depth2 × LateTree` | +1.702 / +3.100 pp | +0.063 / +0.201 pp | +1.738 / +3.263 pp | −0.027 [−0.038, −0.017] / −0.038 [−0.092, +0.016] pp |
| `Depth2 × PimcTrumpLate` | +1.702 / +3.100 pp | +0.038 / +0.101 pp | +1.714 / +3.154 pp | −0.027 [−0.038, −0.016] / −0.047 [−0.100, +0.006] pp |
| `Depth2 × PimcTrumpAll` | +1.702 / +3.100 pp | −0.161 / −0.178 pp | +1.285 / +2.512 pp | −0.256 [−0.286, −0.226] / −0.410 [−0.541, −0.279] pp |
| `Depth3b × LateTree` | +1.660 / +3.015 pp | +0.063 / +0.201 pp | +1.699 / +3.179 pp | −0.024 [−0.034, −0.014] / −0.037 [−0.089, +0.015] pp |
| `Depth3b × PimcTrumpAll` | +1.660 / +3.015 pp | −0.161 / −0.178 pp | +1.253 / +2.471 pp | −0.245 [−0.274, −0.217] / −0.366 [−0.492, −0.240] pp |

### Against `PIMC-LateStrictWin` opponents

| Opponents (deals, seed) | Pair | Feeding alone (pts / strict wins) | Trump alone (pts / strict wins) | Both together (pts / strict wins) | Interaction `I` (pts / strict wins) |
| --- | --- | ---: | ---: | ---: | ---: |
| `PIMC-16` (3,000, 913457) | `Depth2 × LateTree` | +1.417 / +2.350 pp | +0.087 / +0.183 pp | +1.472 / +2.683 pp | −0.032 [−0.076, +0.013] / +0.150 [−0.043, +0.343] pp |
| `PIMC-16` (3,000, 913457) | `Depth3b × LateTree` | +1.446 / +2.433 pp | +0.087 / +0.183 pp | +1.502 / +2.800 pp | −0.031 [−0.076, +0.014] / +0.183 [−0.010, +0.377] pp |
| `PIMC-16` (3,000, 913457) | `Depth2 × PimcTrumpAll` | +1.417 / +2.350 pp | +0.251 / +0.650 pp | +1.580 / +3.083 pp | −0.087 [−0.213, +0.038] / +0.083 [−0.418, +0.584] pp |
| `PIMC-16` (3,000, 913457) | `Depth3b × PimcTrumpAll` | +1.446 / +2.433 pp | +0.251 / +0.650 pp | +1.608 / +3.200 pp | −0.088 [−0.211, +0.034] / +0.117 [−0.382, +0.615] pp |
| `PIMC-16` (3,000, 123457) | `Depth3b × PimcTrumpAll` | +1.578 / +2.917 pp | +0.261 / +0.867 pp | +1.667 / +3.333 pp | −0.171 [−0.297, −0.045] / −0.450 [−0.940, +0.040] pp |
| `PIMC-32` (2,000, 913457) | `Depth2 × PimcTrumpAll` | +1.413 / +2.325 pp | +0.266 / +1.050 pp | +1.486 / +2.700 pp | −0.193 [−0.345, −0.040] / −0.675 [−1.326, −0.024] pp |
| `PIMC-32` (2,000, 913457) | `Depth3b × PimcTrumpAll` | +1.382 / +2.300 pp | +0.266 / +1.050 pp | +1.468 / +2.775 pp | −0.180 [−0.329, −0.031] / −0.575 [−1.215, +0.065] pp |

## Interpretation

- **Early trump conservation flips sign with opponent strength.** `PimcTrumpAll` loses −0.178 pp [−0.315, −0.041] against `Heuristic(current)` opponents, but gains +0.650 pp [+0.127, +1.173] and +0.867 pp [+0.294, +1.439] on two independent `PIMC-16` seeds, and gains +1.050 pp [+0.369, +1.731] against `PIMC-32` opponents. Strong opponents conserve trumps and punish premature ruffs on cheap tricks, whereas `Heuristic(current)` opponents burn trumps early regardless.
- **Feeding and full-game trump conservation are sub-additive.** Across all four datasets, `Depth2`/`Depth3b × PimcTrumpAll` shows a negative card-point interaction (−0.09 to −0.26 points) and fewer combined action overrides than the sum of separate overrides. Against `Heuristic(current)`, that negative interaction compounds `PimcTrumpAll`'s negative main effect and lowers combined strict wins from +3.100 pp to +2.512 pp. Against `PIMC-16` and `PIMC-32`, the positive main effect of `PimcTrumpAll` outweighs the overlap, lifting combined strict wins to +3.200 pp (seed 913457), +3.333 pp (seed 123457), and +2.775 pp (`PIMC-32`).
- **Late-game trump rules compose cleanly across every environment.** `LateTree` adds +0.06 to +0.09 points and +0.18 to +0.20 pp with negligible interaction (−0.024 to −0.032 points), making `Depth2` or `Depth3b` plus `LateTree` safe against both heuristic and PIMC opponents.
