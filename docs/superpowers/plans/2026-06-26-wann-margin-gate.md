# WANN Decision-Margin Improvement Gate

## Message

The next work should test whether WANN evolution can learn the reactive teacher's decision boundaries when the Phase-0 objective scores the resolver's card ranking directly. Full Stage-B self-play is allowed only after the Phase-0 gates beat the current WANN baseline.

## Evidence

| Probe | Result | Interpretation |
|---|---:|---|
| Per-state 6-knob oracle | 0.9897 card-match / 0.110 regret | The 6φ resolver can express the teacher choices. |
| Per-state EV-lsq knobs | 0.9266 card-match / 0.200 regret | Smooth knob vectors are sufficient for most labels. |
| HGB belief → 6 knobs | ~0.70 card-match / ~1.1 regret | Reactive public belief contains more structure than WANN learns. |
| Best THRESHOLD WANN | 0.603 card-match / 1.578 regret / 55.2% vs Elite | Current WANN learns partially but leaves a large reactive gap. |
| Knob-MSE distillation | 0.550 card-match | Matching knob values does not preserve resolver argmax decisions. |
| 43-input expansion | 0.530 card-match / 2.006 regret | More inputs added noise/search burden rather than strength. |
| Naive regret blend | 38.0% vs Elite | Scalar regret fitness distorted behavior toward myopic capture. |

## Baseline

Use the Stage-B THRESHOLD champion as the production baseline until a gated run beats it.

| Metric | Baseline |
|---|---:|
| Dataset card-match | ~0.603 |
| Mean regret | 1.578 |
| vs Elite | 55.2% ± 3.1% |
| vs OldHeuristic | 68.0% ± 2.9% |

## Objective

`phase0_objective = "decision_margin"` scores WANN knobs by the induced legal-card utility ranking:

```text
u(card) = knobs · φ(card, state)
```

For every state, teacher-best legal cards must outrank non-best legal cards by at least `phase0_margin`. Violations are weighted by teacher EV regret, so costly wrong cards matter more than near-ties. This trains the resolver decision boundary directly instead of matching knob values.

## Gates

Current status: Gate 1 failed on 2026-06-26. Follow-up ablations on 2026-06-27 isolate the cause to WANN representation/search scaling, not the dataset, resolver, margin objective, PFS alone, crossover, zero-connection initialization, structural growth rate, output activation mutation, or weight-sweep averaging. Do not run Gates 2-3 or Stage-B full self-play until the WANN substrate/search plan changes.

### Gate 1: Small-Subset Overfit

Purpose: prove the WANN search can fit the objective at all.

Command:

```bash
cargo build -p sueca_wann --release
./target/release/sueca_wann train --config configs/probe_margin_overfit.toml
```

Success criterion: Phase-0 train score should exceed 0.85. If this fails, the bottleneck is WANN representation/search, not data volume or self-play.

Result from `checkpoints/probe_margin_overfit/2026-06-26-1`:

| Split | Best train margin score | Validation score |
|---|---:|---:|
| Lead | 0.513 | 0.426 |
| Follow | 0.695 | 0.546 |

Full-dataset diagnostic for the resulting champion: 0.590 card-match / 1.734 mean regret, worse than the current baseline (0.603 / 1.578). This confirms the new objective alone does not solve the WANN learning bottleneck.

Follow-up diagnosis:

| Probe | Lead train | Follow train | Conclusion |
|---|---:|---:|---|
| Tiny margin, normal operators, 50/split | 0.742 | 0.911 | WANN can memorize tiny Follow but Lead remains harder. |
| Tiny margin, PFS disabled | 0.853 | 0.883 | PFS blocks some useful Lead paths at tiny scale. |
| Tiny margin, crossover disabled | 0.772 | 0.889 | Crossover is not the main blocker. |
| Tiny margin, PFS+crossover disabled | 0.764 | 0.909 | Removing both does not outperform PFS-only ablation. |
| Tiny margin, fixed THRESHOLD outputs | 0.765 | 0.824 | Output activation mutation is not the blocker. |
| 500 margin, PFS disabled, larger budget | 0.612 | 0.757 | PFS is not sufficient to explain 500-state failure. |
| 500 card-match, normal operators | 0.584 | 0.744 | The old objective also cannot overfit. |
| 500 card-match, PFS disabled | 0.613 | 0.769 | PFS removal helps slightly but does not solve scaling. |
| 500 margin, direct input→output scaffold | 0.581 | 0.754 | Starting from zero connections is not the main blocker. |
| 500 card-match, direct scaffold | 0.591 | 0.789 | Direct scaffolding does not recover memorization. |
| 500 margin, aggressive growth | 0.600 | 0.753 | Default mutation rates are not simply under-growing topology. |
| 500 card-match, aggressive growth | 0.589 | 0.793 | Bigger topologies do not materially improve Lead. |
| 500 margin, W=1 only | 0.593 | 0.751 | The symmetric sweep is not the main blocker. |
| 500 card-match, W=1 only | 0.584 | 0.796 | Single-weight evaluation does not recover overfit. |

Ceiling check on the exact same first-500 Lead/Follow split:

| Model | Train hit | Test hit | Conclusion |
|---|---:|---:|---|
| Per-state max-margin oracle | 0.988 | 0.985 | The 6φ resolver can express the labels. |
| HGB belief→margin q7 | 0.978 | 0.684 | The compressed belief can be memorized by a high-capacity reactive model. |
| HGB belief→EV-lsq q7 | 0.917 | 0.667 | The train split is learnable with q7-like knobs. |

The key symptom is train failure, not just validation/generalization failure: HGB can memorize the same 900 train states using the same belief inputs and q7-like knobs, while WANN cannot exceed ~0.61 Lead / ~0.79 Follow on the 500-state train split under many ablations.

### Gate 2: Full Dataset With Relaxed Complexity

Purpose: test whether parsimony pressure is suppressing useful topology growth.

Command:

```bash
./target/release/sueca_wann train --config configs/probe_margin_relaxed.toml
```

Success criterion: validation score should beat the current WANN Phase-0 baseline and the final genome should beat 0.603 card-match / 1.578 regret on `diagnostic_champion_knobs`.

### Gate 3: Full Dataset Multi-Seed

Purpose: distinguish a robust objective improvement from one lucky seed.

Commands:

```bash
./target/release/sueca_wann train --config configs/probe_margin_full_seed1337.toml
./target/release/sueca_wann train --config configs/probe_margin_full_seed7331.toml
./target/release/sueca_wann train --config configs/probe_margin_full_seed4242.toml
```

Success criterion: at least one seed beats 0.603 card-match and 1.578 regret, and the median run should not regress badly. If only the relaxed run succeeds, tune complexity pressure before full self-play.

## Stop Rules

- If Gate 1 fails, stop adding features and diagnose WANN representation/search.
- If Gate 1 passes but Gates 2-3 fail, keep the objective but tune generalization pressure, mutation rates, and complexity pressure.
- If a Phase-0 champion beats the dataset baseline but later loses in self-play, diagnose Phase 1 rather than changing Phase 0 again.

## Stage-B Full Run

Only after the gates pass, clone the winning Phase-0 config into a Stage-B config with `generations = 600` and `phase0_gens = 150`, then benchmark against the Stage-B THRESHOLD champion.

Full-run success criterion: beat 55.2% vs Elite or produce a simpler rule set within statistical error.
