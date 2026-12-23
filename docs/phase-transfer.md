# Transfer to earlier tricks

This experiment tests whether the simple late-game rule transfers to tricks 1 through 9. The rule plays the lowest-ranked nontrump discard on an eligible zero-point trick and keeps the incumbent policy otherwise. Eligibility matches the pilot except that it removes the trick 8 or 9 restriction: a nontrump suit was led, the acting player is void in that suit, an opponent is winning the trick, and the player holds both a winning trump and a nontrump discard.

## Method

Generate 100,000 deals with seed 188921 and assign one focal seat uniformly at random per deal. Reuse the same deals and focal seats across four seat-policy backgrounds: all current, all old, current focal team against old opponents, and current focal and opponents with an old partner.

Measure two outcomes on each background.

- **One-shot cohorts by trick.** Follow the uninterrupted incumbent path. At the first eligible decision in each trick from 1 to 9, fork a branch that discards whenever the current trick has zero points and finish with the same background policies. Report both all eligible decisions in that trick and the zero-point subset where the rule changes the card.
- **Repeated play.** Apply the zero-point discard rule on every eligible turn of the focal seat across tricks 1 through 9. Measure unconditional differences across all 100,000 deals.

```bash
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example phase_transfer -- 100000 188921
```

[Raw phase-transfer results](results/phase-transfer.txt) include incumbent and simple-rule means, ties, and both cohorts for every trick and scenario.

## Zero-point one-shot results by trick

Values show simple rule minus incumbent on eligible zero-point decisions, with paired normal 95% confidence intervals in brackets. Positive numbers favor discarding. Negative numbers favor trumping.

| Trick | All current, points | All current, strict wins (pp) | All old, points | All old, strict wins (pp) | Current vs old opp, strict wins (pp) | Old partner vs current opp, strict wins (pp) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | −0.054 [−0.456, +0.347] | +0.654 [−0.601, +1.908] | +2.315 [+0.696, +3.935] | +5.447 [+0.196, +10.699] | +3.817 [+2.070, +5.564] | +1.742 [+0.306, +3.179] |
| 2 | −1.120 [−1.436, −0.804] | −1.993 [−3.022, −0.965] | +0.215 [−0.379, +0.810] | +1.682 [−0.321, +3.686] | −0.022 [−1.245, +1.200] | +0.719 [−0.361, +1.800] |
| 3 | −0.995 [−1.275, −0.715] | −1.310 [−2.231, −0.390] | +0.209 [−0.189, +0.606] | −0.162 [−1.515, +1.190] | −0.153 [−1.190, +0.885] | −0.291 [−1.263, +0.681] |
| 4 | −0.982 [−1.225, −0.739] | −1.865 [−2.690, −1.039] | +0.181 [−0.093, +0.455] | +0.653 [−0.320, +1.626] | −0.576 [−1.425, +0.272] | +0.094 [−0.739, +0.927] |
| 5 | −0.567 [−0.778, −0.355] | −0.749 [−1.480, −0.018] | +0.485 [+0.299, +0.671] | +1.294 [+0.616, +1.972] | +0.807 [+0.108, +1.507] | −0.311 [−1.011, +0.390] |
| 6 | −0.170 [−0.353, +0.014] | −0.174 [−0.839, +0.491] | +0.620 [+0.485, +0.755] | +1.360 [+0.834, +1.885] | +0.509 [−0.075, +1.094] | −0.058 [−0.675, +0.558] |
| 7 | +0.307 [+0.149, +0.465] | +0.454 [−0.146, +1.054] | +0.572 [+0.468, +0.675] | +1.473 [+1.062, +1.884] | +1.288 [+0.787, +1.789] | +1.026 [+0.484, +1.569] |
| 8 | +0.745 [+0.599, +0.891] | +1.323 [+0.732, +1.914] | +0.614 [+0.522, +0.705] | +1.150 [+0.763, +1.537] | +1.109 [+0.627, +1.591] | +1.349 [+0.822, +1.876] |
| 9 | +0.754 [+0.583, +0.925] | +1.792 [+1.087, +2.496] | +0.533 [+0.418, +0.648] | +0.803 [+0.295, +1.312] | +1.390 [+0.807, +1.974] | +1.724 [+1.098, +2.350] |

## Repeated full-game results (tricks 1 through 9)

| Background | Changed actions | Changed focal hands | Points delta | Strict-win delta (pp) |
| --- | ---: | ---: | ---: | ---: |
| All current | 24,064 | 21,437 (21.44%) | −0.091 [−0.123, −0.060] | −0.113 [−0.222, −0.004] |
| All old | 31,296 | 26,593 (26.59%) | +0.139 [+0.111, +0.167] | +0.309 [+0.199, +0.419] |
| Current focal and partner, old opponents | 27,724 | 23,892 (23.89%) | +0.073 [+0.043, +0.104] | +0.122 [+0.013, +0.231] |
| Current focal and opponents, old partner | 27,727 | 24,135 (24.14%) | +0.056 [+0.024, +0.088] | +0.126 [+0.014, +0.238] |

## Interpretation

The late-game rule does not transfer unchanged to earlier tricks.

- Under `all current`, discarding on zero-point tricks loses points and strict wins on tricks 2 through 5. The sign crosses zero on trick 6 and turns positive on tricks 7 through 9. Applying the rule across tricks 1 through 9 costs 0.113 percentage points in strict wins compared with keeping the incumbent.
- Under `all old`, discarding never hurts on any trick and gains 0.309 percentage points in repeated play.
- Across all four backgrounds, tricks 7, 8, and 9 are the only consistent region where discarding on zero-point tricks improves card points. Trick 7 strict wins are positive in all four backgrounds, with an interval that includes zero only under `all current`.

Phase is a real boundary for this rule. Keep the simple zero-point discard rule restricted to late tricks rather than applying it throughout the hand.
