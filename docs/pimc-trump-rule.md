# Trump-or-discard discovery under a PIMC teacher

The [misspecified-policy experiment](misspecified-policies.md) showed that the late-game tree trained on heuristic rollouts dropped to −0.025 pp against a PIMC-16 table. This experiment replaces the heuristic teacher with `PIMC-LateStrictWin(16)` across all tricks 1 through 9, compares Pareto-optimal trees fitted under three objectives (`CardPoints`, `StrictWin`, `NetMatchPoints`), and checks repeated full-game transfer back to `Heuristic(current)`.

## Method

Play 8,000 training deals and 8,000 held-out test deals with `PIMC-LateStrictWin(16)` on all four seats (`CardPoints` on tricks 1 through 5, `StrictWin` on tricks 6 through 10). On each deal that reaches at least one eligible trump-or-discard decision across tricks 1 through 9 (`6,988` training decisions, `7,023` held-out test decisions), sample one eligible decision uniformly at random.

At that decision, evaluate both candidate actions (lowest winning trump versus lowest-ranked non-trump discard) under paired continuation seeds with `PIMC-LateStrictWin(16)`, and also finish both branches with `Heuristic(current)` as a cross-policy check. Fit greedy decision trees of depth 1, 2, and 3 (`min_leaf = 279`) using 15 strictly observable features for each objective, then evaluate all rules on the held-out test set.

```bash
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example pimc_trump_rule -- 8000 8000 16 641209
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example pimc_trump_rule -- validate 50000 731909
```

[Raw PIMC trump-rule results](results/pimc-trump-rule.txt) include every trick stratum, fitted tree, and expected regret $E[R(I, \pi(I))]$.

## Phase reversal between PIMC and heuristic continuations

Values show trump minus discard on the held-out test set (`n = 7,023`), with paired normal 95% confidence intervals.

| Stratum | n | PIMC chose trump | PIMC points | PIMC strict wins (pp) | Heuristic points | Heuristic strict wins (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall (tricks 1–9) | 7,023 | 67.7% | +3.684 [+3.416, +3.952] | +6.066 [+5.140, +6.992] | +3.966 [+3.720, +4.212] | +6.351 [+5.450, +7.251] |
| Tricks 1–6, trick points = 0 | 1,162 | 36.2% | −2.008 [−2.698, −1.317] | −3.873 [−6.157, −1.588] | +0.103 [−0.524, +0.730] | −0.861 [−2.968, +1.246] |
| Tricks 7–9, trick points = 0 | 949 | 49.5% | +0.349 [−0.147, +0.844] | +0.421 [−1.539, +2.382] | −0.377 [−0.892, +0.137] | −1.791 [−3.781, +0.198] |
| Trick points 1–9 | 2,593 | 63.4% | +2.003 [+1.608, +2.399] | +3.201 [+1.790, +4.612] | +1.907 [+1.542, +2.272] | +3.047 [+1.635, +4.458] |
| Trick points >= 10 | 2,319 | 95.6% | +9.781 [+9.332, +10.230] | +16.559 [+14.793, +18.325] | +9.980 [+9.589, +10.371] | +16.990 [+15.293, +18.687] |

Under strong (`PIMC-16`) play, the phase pattern flips relative to `Heuristic(current)`. Wasting a trump early on a zero-point trick (tricks 1 through 6) costs 2.008 points and 3.873 pp in strict wins under PIMC, whereas late zero-point tricks (tricks 7 through 9) are near neutral (+0.349 points, +0.421 pp).

## Pareto frontier of human-readable rules

On the held-out PIMC-16 test set (`n = 7,023`), fitting on continuous `CardPoints` outperformed fitting on noisy binary `StrictWin` even when evaluated on strict wins and net match points.

| Rule (complexity) | Trump rate | PIMC points vs always-trump | PIMC strict wins vs always-trump (pp) | PIMC net match points | PIMC $E[R_{\text{win}}]$ (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Always trump (0 splits) | 100.0% | +0.000 | +0.000 | +0.000 | 4.984 |
| Frozen heuristic tree (tricks 7–9) | 94.0% | −0.024 [−0.066, +0.017] | +0.043 [−0.153, +0.238] | +0.001 | 4.941 |
| PIMC CardPoints depth-1 (1 split: `trick_points <= 2`) | 60.3% | +0.237 [+0.082, +0.392] | +0.641 [+0.114, +1.168] | +0.013 | 4.343 |
| PIMC StrictWin depth-2 (2 splits: `trick_points == 0 && discard_points <= 2`) | 73.9% | +0.390 [+0.263, +0.516] | +0.683 [+0.250, +1.117] | +0.017 | 4.300 |
| PIMC CardPoints depth-2 (2 splits: `trick_points <= 2 && !discard_is_master`) | 66.3% | +0.393 [+0.245, +0.541] | +0.954 [+0.461, +1.447] | +0.020 | 4.030 |
| PIMC-16 own choice (trump vs non-trump) | 67.7% | +0.458 [+0.314, +0.602] | +1.039 [+0.542, +1.537] | +0.023 | 3.944 |

The two-condition rule discovered under `CardPoints`:

> **Discard your lowest non-trump** when the current trick holds at most 2 points and that discard is not the highest remaining card in its suit (`discard_is_master == 0`). **Otherwise play your lowest winning trump.**

On the held-out PIMC-16 states, this two-condition rule captures 92% of the full PIMC-16 player's strict-win gain over always-trump (+0.954 pp versus +1.039 pp), and also beats always-trump by +0.598 pp [+0.116, +1.080] when those same states are finished with `Heuristic(current)`. Depth-3 splits overfit the training sample (+0.740 pp versus +0.954 pp for depth-2).

## Repeated full-game transfer check against Heuristic(current)

Testing the two-condition rule repeatedly on both teammates across 50,000 paired deals (100,000 hands) inside an all-`Heuristic(current)` game shows an important boundary:

- Applied across **tricks 1 through 9** inside `Heuristic(current)` (58,776 changed actions): points **−0.189 [−0.229, −0.149]**, strict wins **−0.201 [−0.339, −0.063] pp**, net match points −0.009.
- Applied only on **tricks 7 through 9** inside `Heuristic(current)` (7,513 changed actions): points **+0.024 [+0.012, +0.037]**, strict wins **+0.070 [+0.020, +0.120] pp**, net match points +0.002.

Saving trumps on early cheap tricks pays off strongly when subsequent play can exploit the extra trump (+3.873 pp under PIMC-16), but hurts when dropped into a heuristic bot that does not exploit saved trumps early. On 28.92% of held-out eligible decisions, PIMC-16 chose a card outside the binary `{lowest winning trump, lowest discard}` pair (such as a higher trump or a point-bearing discard), pointing to richer card-choice rules beyond this binary split.
