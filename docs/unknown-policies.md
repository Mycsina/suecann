# Hidden-world inference with unknown policies

Section 2 of the [strategy discovery report](strategy-discovery.md#2-enumerate-hidden-deals-in-the-endgame) showed that filtering hidden endgame allocations by observed plays improved action choice by 1.370 percentage points over uniform legal worlds when every seat ran the known current heuristic. This experiment tests how much of that gain survives when each seat's policy is unknown.

## Method

Sample 19,107 deals under seed 713031 to collect 10,000 first eligible late-game positions. Before each deal, assign each of the four seats independently to `select_card_heuristic` (current) or `select_card_heuristic_old` (old) with equal probability.

At each eligible position, enumerate every void-compatible hidden allocation of the unseen cards (`1,750,545` legal worlds, mean `175.054` per position) and pair each world with all 16 seat-policy profiles (`28,008,720` world/profile pairs).

- **Legal worlds with current continuations.** Weight all legal worlds equally and evaluate both actions with all-current rollouts.
- **Legal worlds with the policy prior.** Weight all legal world/profile pairs equally and roll out each pair under its profile.
- **Unknown-policy posterior.** Keep only world/profile pairs that reproduce every observed public play before the decision, without conditioning on first eligibility. Weight retained pairs equally (`342,477` pairs across `186,785` worlds, mean `34.248` pairs per position).
- **Known-policy posterior (diagnostic).** Keep only worlds that reproduce the observed plays under the true seat profile (`179,058` worlds, mean `17.906` per position).

Each chooser selects trump if the expected strict-win difference is positive, breaks win ties by expected card points, and defaults to trump on an exact tie. Evaluate every chosen action on the actual hidden deal under the true seat-policy profile.

```bash
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example endgame_worlds -- mixed 10000 713031
```

[Raw unknown-policy results](results/unknown-policies.txt) list world counts and position breakdowns.

## Results

Differences show the first chooser minus the second across 10,000 positions, with paired normal 95% confidence intervals in brackets.

| Comparison | Different choices | Card-point difference | Strict-win difference (pp) |
| --- | ---: | ---: | ---: |
| Legal worlds (current rollouts) vs always trump | 3,913 | +0.802 [+0.707, +0.896] | +2.560 [+2.165, +2.955] |
| Legal worlds (policy prior) vs always trump | 3,948 | +0.820 [+0.725, +0.916] | +2.600 [+2.203, +2.997] |
| Unknown-policy posterior vs always trump | 3,762 | +1.466 [+1.372, +1.560] | +3.950 [+3.545, +4.355] |
| Known-policy posterior (diagnostic) vs always trump | 3,756 | +1.485 [+1.391, +1.578] | +3.990 [+3.585, +4.395] |
| Frozen learned rule vs always trump | 3,236 | +0.278 [+0.194, +0.361] | +0.680 [+0.326, +1.034] |
| Unknown-policy posterior vs legal worlds (policy prior) | 2,478 | +0.646 [+0.581, +0.711] | +1.350 [+1.094, +1.606] |
| Unknown-policy posterior vs legal worlds (current rollouts) | 2,515 | +0.664 [+0.598, +0.731] | +1.390 [+1.132, +1.648] |

By order within the trick, the unknown-policy posterior beats the legal-world prior by +1.436 pp [+1.090, +1.782] in second position (6,197 positions), +1.759 pp [+1.118, +2.401] in third position (1,819 positions), and +0.706 pp [+0.312, +1.100] in fourth position (1,984 positions).

## Interpretation and limitation

Jointly inferring hidden hands and seat policies preserved almost all of the known-policy inference gain (+3.950 pp versus +3.990 pp over always trump). Behavioral inference added +1.350 pp over legal-world rollouts alone, while the frozen surface-feature tree captured +0.680 pp on the same positions.

This result still relies on a well-specified model family. Every seat ran one of the two deterministic policies included in the 16-profile hypothesis set, so exact replay never rejected the true deal. When a table plays an unseen or noisy policy, exact deterministic filtering can reject every legal world. See [hidden-world inference under misspecified policies](misspecified-policies.md) for how soft likelihood weighting behaves under misspecification.
