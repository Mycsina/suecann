# Sueca strategy discovery

The goal is to find readable rules that improve decisions using the information available to a Sueca player. Begin by measuring the local effect of a specific choice under a fixed continuation policy, then test whether the effect persists when the continuation and the population of decisions change.

## 1. Paired trump-or-discard pilot

Generate 100,000 shuffled deals with seed 42. Sample the trump suit and starting player independently and uniformly. Use `select_card_heuristic` for all seats to reach the first eligible decision in each deal. A decision is eligible when all the following hold.

- The game is in one of tricks 8–10, counting from one, and a nontrump suit was led.
- The acting player is void in the led suit and an opponent is currently winning the trick.
- The player has both a legal trump that beats the current winning card and a legal nontrump discard.

Trick 10 cannot qualify because the acting player has only one card left.

Copy the decision state, including the actual deal. In one copy play the lowest-ranked trump that beats the current winner. In the other play the lowest-ranked nontrump discard, using the lower card ID for equal ranks. Continue both copies with `select_card_heuristic` for every seat until the game ends.

Measure final card points and strict win rate from the acting team's perspective. A strict win requires more than 60 card points and a tie is exactly 60. The report prints the eligible deal count, arm means, strict wins and ties, and trump-minus-discard differences in points and strict win rate. It gives normal-approximation 95% confidence intervals from the deal-level paired differences, overall and by order within the trick (second, third, or fourth to play). The comparison applies to the eligible positions reached by this policy and depends on its continuations.

Run the command in the [README](../README.md) from the repository root. Replace the final argument with `314159` to repeat the measurement on a fresh set of 100,000 deals.

### Pilot results

Each seed generated 100,000 deals. Differences are trump minus discard, with paired 95% confidence intervals in brackets.

| Seed | Order in trick | Eligible deals | Card-point difference | Strict-win difference (percentage points) | Trump ties | Discard ties |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 42 | Overall | 53,173 | +1.816 [1.740, 1.891] | +3.428 [3.133, 3.724] | 940 | 953 |
| 42 | Second | 33,260 | −0.245 [−0.333, −0.156] | −0.222 [−0.575, 0.130] | 589 | 586 |
| 42 | Third | 9,561 | +4.310 [4.140, 4.481] | +7.844 [7.143, 8.545] | 166 | 187 |
| 42 | Fourth | 10,352 | +6.131 [5.958, 6.303] | +11.080 [10.335, 11.825] | 185 | 180 |
| 314159 | Overall | 53,382 | +1.721 [1.645, 1.796] | +3.134 [2.841, 3.427] | 966 | 970 |
| 314159 | Second | 33,532 | −0.301 [−0.390, −0.212] | −0.337 [−0.684, 0.010] | 581 | 612 |
| 314159 | Third | 9,461 | +4.097 [3.924, 4.269] | +6.849 [6.138, 7.560] | 169 | 173 |
| 314159 | Fourth | 10,389 | +6.082 [5.913, 6.252] | +10.954 [10.217, 11.691] | 216 | 185 |

With heuristic continuations, playing the lowest winning trump improved both outcomes in third and fourth position in both runs. In second position it reduced mean card points, and the intervals for the change in strict-win rate included zero. Order within the trick is a candidate condition for a strategy rule and will be tested against other continuation policies and on fresh deals.

## 2. Enumerate hidden deals in the endgame

We generated 19,118 deals with seed 60719 to obtain 10,000 first eligible positions under the current heuristic. For each position we reconstructed the unseen cards from public play and the acting hand. We assigned them to the other three players subject to the known hand sizes and voids, replayed the observed history to check legality, and verified that the actual deal appeared exactly once. We weighted worlds equally within each position and positions equally in the summary.

The 10,000 positions admitted 1,810,063 legal allocations. Of these, 192,479 reproduced all observed choices when replayed under the **known deterministic current heuristic**. Another filter retained 190,927 worlds that also reproduced the absence of an earlier eligible decision. That last filter checks the sampling design and uses information about earlier opportunities that a player would not generally observe.

We forced each action and compared current-heuristic rollouts with exact minimax on the remaining cards. Minimax gives both sides full information and optimizes final team card points. The resulting scores also give strict-win indicators. This is a diagnostic for how action rankings depend on information and continuation.

| Worlds | Heuristic overall points | Perfect-information overall points | Heuristic second-to-play points | Perfect-information second-to-play points |
| --- | ---: | ---: | ---: | ---: |
| Actual deal | +1.806 [1.633, 1.979] | +2.345 [2.196, 2.494] | −0.199 [−0.402, 0.004] | +0.784 [0.621, 0.946] |
| Legal | +2.151 [2.046, 2.255] | +2.797 [2.691, 2.902] | +0.327 [0.227, 0.427] | +1.210 [1.113, 1.306] |
| Policy-compatible | +1.778 [1.640, 1.915] | +2.408 [2.281, 2.536] | −0.245 [−0.395, −0.095] | +0.858 [0.728, 0.987] |
| Policy-compatible, adjusted for eligibility | +1.779 [1.642, 1.917] | +2.395 [2.268, 2.523] | −0.245 [−0.395, −0.095] | +0.858 [0.728, 0.987] |

Differences are trump minus discard with paired normal 95% intervals. For second to play, weighting all legal worlds made trumping look favorable under heuristic continuations, while conditioning on the known policy restored the negative point estimate observed on the actual deals. Switching from heuristic continuation to perfect-information search then reversed the sign. Within a position, some legal worlds strictly favored each action in 84.46% of positions under heuristic continuation and 77.15% under perfect information. Those shares fell to 42.98% and 31.18% among policy-compatible worlds.

### Choosing from inferred worlds

We also chose between the two actions using heuristic outcomes averaged over legal or policy-compatible worlds. The chooser maximizes expected strict wins, then expected points, and defaults to trump if both are tied. We scored each chosen action on the actual allocation under heuristic continuation, paired with the alternative on the same position. Brackets give paired normal 95% intervals.

| Comparison | Different choices | Card-point difference | Strict-win difference (pp) |
| --- | ---: | ---: | ---: |
| Legal-world chooser vs always trump | 3,587 | +0.756 [0.660, 0.852] | +2.340 [1.964, 2.716] |
| Policy-compatible chooser vs always trump | 3,633 | +1.531 [1.435, 1.627] | +3.710 [3.317, 4.103] |
| Frozen tree vs always trump | 2,404 | +0.173 [0.098, 0.249] | +0.280 [−0.019, 0.579] |
| Policy-compatible chooser vs legal-world chooser | 2,434 | +0.775 [0.703, 0.847] | +1.370 [1.118, 1.622] |

The policy-compatible chooser gains 1.800 pp [1.444, 2.155] over the legal-world chooser in second position. This experiment evaluates a single action with the data-generating policy known exactly. Its applicability to unfamiliar policies or repeated play remains open.

```bash
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example endgame_worlds -- 10000 60719
```

[Raw hidden-deal results](results/sueca-worlds.txt) include strict wins, ties, and rankings by position.

## 3. Expand coverage with self-play

On 300,000 fresh deals with seed 48721, we independently assigned the old or current heuristic to each seat with equal probability. We kept each assignment throughout the simulated hand, including both continuations after the first eligible decision. The two forced actions started from the identical deal and public history. The sampled deals yielded 158,311 eligible decisions (52.770%). All 16 seat assignments contributed, ranging from 9,670 to 10,090 eligible decisions per assignment.

We fit a decision tree of depth at most three with at least 1,000 training decisions per leaf. At each split we maximized the gain in paired strict wins, using the better action on each side of the split. Candidate conditions included position, trick points, team points from completed tricks, the lowest winning trump’s rank, the discard’s point value, own trump count, trumps outstanding outside the acting hand, publicly known voids, tricks remaining, and whether a trump currently wins the trick. Outstanding trumps are computable from the deck, public play, and the acting hand. The fit chose 107,589 trumps and scored 72,769 strict wins and 3,089 ties in training. The incumbent and always-trump arms each scored 71,818 wins and 3,057 ties. Always discard scored 67,813 wins and 3,083 ties.

```bash
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example learn_rule -- train 300000 48721
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example learn_rule -- check
```

The check regenerates the data and compares the refitted tree with the frozen one.

## 4. Extract and validate rules

### Frozen decision rule

Apply the rule only at the eligible decisions defined in the pilot. At every other decision, keep the incumbent's play. At an eligible decision, play the lowest winning trump in any of these cases.

- The trick contains zero points, your team has at least 55 points from completed tricks, and the lowest winning trump ranks at least as high as a 4.
- The trick contains points, at most one player still to act is known to be void in the led suit, and at most six trumps remain unplayed outside your hand.
- The trick contains points, both players still to act are known to be void in the led suit, and you hold exactly one trump.

Otherwise discard the lowest-ranked nontrump, breaking equal ranks by the lower card ID. The engine's rank order from lowest to highest is **2, 3, 4, 5, 6, Q, J, K, 7, A**. The simpler rule plays the lowest winning trump whenever the current trick already contains points. It discards at eligible zero-point tricks and keeps the incumbent's play outside eligibility.

### Single intervention on fresh deals

We evaluated the frozen rule on the first eligible decision of 100,000 fresh deals per background under seed 77531. Each background used the same shuffled deals, with all current, all old, or randomly mixed old/current policies. We then let those policies continue after the intervention. Differences below use paired normal 95% intervals and percentage points for strict wins.

| Background | Eligible deals | Tree ties | Tree vs simple rule, points | Tree vs simple rule, strict wins (pp) | Tree vs incumbent, strict wins (pp) | Tree vs discard, strict wins (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All current | 53,526 | 985 | +0.038 [0.022, 0.054] | +0.127 [0.066, 0.188] | +0.617 [0.476, 0.757] | +3.490 [3.233, 3.747] |
| All old | 52,738 | 1,057 | +0.013 [−0.004, 0.029] | +0.188 [0.123, 0.252] | +0.772 [0.604, 0.940] | +2.566 [2.348, 2.783] |
| Mixed | 52,571 | 952 | +0.024 [0.008, 0.040] | +0.103 [0.041, 0.164] | +0.675 [0.520, 0.831] | +2.876 [2.635, 3.117] |

The always-trump arm and incumbent had identical outcomes in each background. The raw report includes points, wins, ties, and the paired trump-minus-discard comparisons at each leaf.

The leaf results consistently favor discard on a zero-point trick with at most 54 secured points. They consistently favor trump on a zero-point trick with at least 55 secured points and a winning trump of 4 or higher in strict wins, with point intervals that include zero. A trick containing points with at most one later known void and at most six outstanding trumps is the largest leaf and favors trump across all three backgrounds. The rare one-trump leaf with two later known voids has mixed strict-win signs and intervals spanning zero throughout. The small leaves for a zero-point trick with a high team score and a 2 or 3 as the winning trump, and for a positive-point trick with at most one later known void but more than six outstanding trumps, also have strict-win intervals spanning zero. With two later known voids and more than one own trump, discard improved card points in all three backgrounds and strict wins in two.

```bash
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example learn_rule -- validate 100000 77531
```

[Raw single-intervention results](results/sueca-single-validation.txt)

### Repeated use in full games

We replayed 100,000 fresh deals under seed 991773, with each seat taking the focal role in each scenario. The rule applied on every eligible turn of the tested seat or seats. Unmodified seats and any background adopters used the same policy assignments across arms. The estimates include deals with no intervention and use paired deal-level averages across focal rotations for the 95% intervals. In the both-teammates scenario, each team appears twice among the four focal perspectives. The always-trump arm matched the incumbent action on every eligible turn of the tested seats.

| Background | Tree vs simple rule, points | Tree vs simple rule, strict wins (pp) | Simple rule vs incumbent, strict wins (pp) | Tree vs incumbent, strict wins (pp) |
| --- | ---: | ---: | ---: | ---: |
| All current | +0.011 [0.008, 0.014] | +0.031 [0.021, 0.040] | +0.069 [0.049, 0.089] | +0.100 [0.079, 0.121] |
| All old | −0.000 [−0.003, 0.003] | +0.045 [0.034, 0.056] | +0.072 [0.045, 0.099] | +0.117 [0.091, 0.142] |
| Current partner, old opponents | +0.004 [0.001, 0.007] | +0.037 [0.026, 0.048] | +0.105 [0.079, 0.132] | +0.142 [0.117, 0.168] |
| Old partner, current opponents | +0.012 [0.009, 0.014] | +0.039 [0.030, 0.049] | +0.072 [0.049, 0.096] | +0.112 [0.088, 0.135] |
| All current, both teammates tested | +0.021 [0.016, 0.026] | +0.062 [0.044, 0.081] | +0.114 [0.075, 0.154] | +0.177 [0.137, 0.217] |
| Current partner, learned opponents | +0.007 [0.005, 0.010] | +0.024 [0.015, 0.033] | +0.069 [0.049, 0.089] | +0.093 [0.073, 0.113] |
| Learned partner and opponents | +0.007 [0.005, 0.010] | +0.025 [0.016, 0.033] | +0.055 [0.034, 0.076] | +0.080 [0.059, 0.100] |

The simple rule captured much of the strict-win gain against the incumbents. The fitted exceptions added a smaller gain in all seven tested settings, including games with the frozen tree on the opposing seats. The evidence applies to this late-game eligibility and these simulated partners and opponents.

```bash
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example rule_validation -- 100000 991773
```

[Raw repeated-use results](results/sueca-full-validation.txt) include strict wins, ties, eligibility and action changes for each arm.

## Follow-on experiments

- [Transfer to earlier tricks](phase-transfer.md)
- [Hidden-world inference with unknown policies](unknown-policies.md)
- [Hidden-world inference under misspecified policies](misspecified-policies.md)
- [Multi-objective PIMC and measurement benchmarks](pimc-objectives.md)
- [Trump-or-discard discovery under a PIMC teacher](pimc-trump-rule.md)
- [Partner-feeding rule discovery](partner-feeding.md)
- [Partner-feeding robustness and rule interactions](feeding-robustness.md)
- [Leading strategy discovery and validation](leading-strategy.md)
- [Upgrading PIMC rollout policies with validated rules](pimc-rollout-upgrade.md)
- [Multi-task neural Sueca teacher and belief-weighted PIMC](neural-teacher.md)
- [Exact uniform hidden-world sampling and reference tournament](exact-sampler-and-reference.md)
- [Revalidating human rules against frozen neural v1 and corrected PIMC](human-rules-retest.md)
- [Iteration 2 neural teacher, search ablations, and promotion gates](neural-iter2.md)
- [Iteration 3 four-hand continuation critic and escape from heuristic-rollout bias](neural-iter3.md)
- [Empirically validated handbook of Sueca strategy](sueca-strategy-handbook.md)
