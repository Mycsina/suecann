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

For each observable position, assign unseen cards to the other three players subject to remaining hand sizes and void information inferred from public play. Verify that the enumeration includes the actual hidden deal and that each enumerated deal is consistent with the public history. Begin with equal weight on compatible deals and state that assumption when reporting results. Compare the same legal actions on every hidden deal with heuristic rollouts and exact perfect-information endgame search. Report when action rankings differ across deals or continuation methods. Treat results from perfect-information search as diagnostics for the hidden-information problem.

## 3. Expand coverage with self-play

Collect decisions from games among a mix of frozen policies, starting with the existing heuristics and adding tested rule variants. Vary seats, leaders and trump suits. Keep training and evaluation deals disjoint and keep all observations from a deal in the same split. Compare candidate decisions on duplicate deals and track which partner and opponent policies generated and continued each position.

## 4. Extract and validate rules

Fit small decision trees or explicit threshold rules using only observable features, such as trick points, position within the trick, known voids, and outstanding trumps. Prefer rules that hold across plausible hidden deals and have enough examples to support their conditions. Freeze the conditions and any fallback before testing on fresh deals. Test both a single intervention and repeated use in full games, with duplicate deals across seat assignments and multiple partner and opponent policies. Report eligibility, ties, paired point and strict-win differences, and 95% intervals. Record where a rule is unreliable so that its stated conditions match the evidence.
