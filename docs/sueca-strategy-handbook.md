# Empirically validated handbook of Sueca strategy

This handbook consolidates our empirical strategy discovery program in Sueca. Instead of forcing a constrained model to learn interpretable rules directly, we separated playing strength, counterfactual measurement, symbolic rule extraction, and independent full-game validation.

1. **Strong non-heuristic teacher.** Through four iterations of exact uniform sampling ([exact-sampler-and-reference.md](exact-sampler-and-reference.md)), belief-weighted PIMC ([neural-iter2.md](neural-iter2.md)), and a dedicated four-hand continuation critic ([neural-iter3.md](neural-iter3.md)), we built a 128-world offline teacher (`CriticDepth1PIMC(v3_s2, R4, C4, 128, beta = 0.50)`). On our iteration 4 saturation check ([iter4-teacher-check.txt](results/iter4-teacher-check.txt)), this critic teacher beat `v3_s2` paired with 128-world `FeedAndLead` heuristic rollouts by +4.967 percentage points (+0.056 net match points) and showed no detectable difference against Iteration 3's critic teacher (-0.233 percentage points, 95% confidence interval [-1.683, +1.216]). Our distilled zero-search neural player (`v3_s2`, [neural-iter3.md](neural-iter3.md)) passed all six promotion gates, beating exact-uniform 128-world `PIMC(128, FeedAndLead)` in a single forward pass.
2. **Counterfactual dataset.** [strategy_discovery.rs](../code/src/sueca_solver/examples/strategy_discovery.rs) evaluated 180,000 non-forced decisions across 30,000 deals (up to six shuffled non-forced decisions per deal from 50% neural self-play, 25% neural versus corrected PIMC, and 25% neural versus `FeedAndLead`, across tricks 0 to 8) under `CriticDepth1PIMC(128)`. For every legal card on common sampled worlds, we recorded expected card points, strict win probability, and Sueca net match points.
3. **Symbolic rule learning and Pareto frontier.** [discover_rules.py](../code/scripts/discover_rules.py) split the 30,000 deals into disjoint 18,000 train, 6,000 validation, and 6,000 held-out test deals, tested ten traditional Portuguese Sueca heuristics, trained Histogram Gradient Boosting flexible predictive benchmarks, and fit regret-weighted compact decision trees optimizing expected strategic loss plus rule complexity ([strategy-discovery-analysis.md](results/strategy-discovery-analysis.md)).
4. **Independent full-game validation.** [handbook_validate.rs](../code/src/sueca_solver/examples/handbook_validate.rs) tested frozen rules on fresh 3,000-deal benchmarks ([handbook-validate.txt](results/handbook-validate.txt)), followed by a fresh confirmatory seed (`20261701`, [handbook-clean-confirm.txt](results/handbook-clean-confirm.txt)) comparing `FeedAndLead`, the clean two-rule bundle (`F+Clean2`), the three-rule bundle (`F+Clean3`), and `F+All5` against `FeedAndLead`, `v3_s2 Direct` (both two-seat and four-seat balanced single-seat adoption), and corrected `PIMC(32, FeedAndLead)`.

## Methodological scope and caveats

Read the counterfactual wisdom table (W1 to W10) with five constraints in mind.

- **Best-in-class opportunity cost.** For W1 to W5, each delta compares the teacher's highest-valued legal card in each of two action classes, maximized separately for each objective, on states where both classes are legal. These estimates measure the opportunity cost of restricting the teacher's choice to a class. They do not measure performance against a randomly selected alternative or the effect of adopting a complete human policy.
- **Selection optimism and representative features.** Maximizing over noisy 128-world estimates favors larger or higher-variance action classes even on common sampled worlds. Ace and Seven subgroup features describe the hybrid-selected representative card, which can differ from the card maximizing another objective or from what a lightweight human rule can identify without search when multiple Aces or Sevens are legal.
- **Continuation policy discontinuity at trick 7.** `CriticDepth1PIMC` ([iter3.rs](../code/src/sueca_solver/src/iter3.rs)) rolls out the current trick with the fast rollout network and evaluates the next state with the four-hand critic on tricks 0 to 6, then switches to terminal fast rollouts on tricks 7 and 8. That shift contributes to the sharp drop in objective disagreement at trick 7 in W10.
- **State population.** The 180,000 states come from the mixed strong-play population described above and reflect strong-player card distributions rather than beginner tables.
- **Uncertainty intervals.** Deal-clustered 95% normal confidence intervals account for within-deal correlation across sampled turns. They do not account for teacher bias, maximization bias, multiple subgroup comparisons, or repeated policy selection. Full-game validation on fresh deals is therefore mandatory before recommending any rule.

## Ten verdicts on traditional Portuguese Sueca wisdom

All estimates below come from the 6,000 held-out test deals under the 128-world `CriticDepth1PIMC` teacher, with deal-clustered 95% confidence intervals.

| Question | Applicable test states | Card-point delta | Strict-win delta (percentage points) | Net match-point delta | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| **W1. Cash an Ace on lead** (best non-trump Ace vs best other legal lead, overall / trick 0) | 3,422 / 693 | -0.324 / -0.772 | -0.915 / -1.433 | -0.025 / -0.031 | **Unconditional Ace leading loses to the best alternative on average.** Losses are steepest into a known opponent void (-4.447 points, -7.198 percentage points) or with 7+ unseen cards in the suit (-0.713 points). Exploratory trees favor holding trumps over cashing Aces early, while cashing becomes attractive with zero trumps or when 8+ unseen trumps remain (outstanding trumps include partner's cards). |
| **W2. Lead trumps with trump majority** (best trump vs best non-trump, `own > out` / `own >= 4`) | 808 / 635 | -0.409 / **+0.937** | -0.520 / **+1.104** | -0.015 / **+0.057** | **Four or more trumps is the favorable observed subgroup.** Bare trump majority loses on average, 3 trumps sit near zero (-0.070 points [-0.171, +0.031], -0.719 percentage points), and leading from 1 or 2 trumps is costly (-1.760 and -1.199 points). Four or more trumps helps in 57.6% of states. The phase-aligned depth-1 tree splits on score difference (an exploratory deficit branch appears when trailing by 17+ points with opponents at 38 to 59). |
| **W3. Lead a Seven (`bisca`)** (best non-trump Seven vs best other lead, naked unguarded / boss Seven) | 2,006 / 2,346 | **-3.920** / -0.642 | **-6.926** / -1.416 | **-0.206** / -0.045 | **Strong evidence against exposing a naked Seven.** Leading an unguarded non-trump Seven with the Ace unseen outside your hand produces a strict positive predicted win delta in only 3.6% of applicable states. Note that the boss-Seven and Ace-guarded subgroups overlap. |
| **W4. Lead a singleton low card to create a void** (best 0-point singleton vs best 0-point non-singleton, overall / trick 0 / 3+ trumps) | 2,127 / 295 / 526 | **+0.840** / **+1.582** / **+1.307** | **+1.292** / **+2.402** / **+2.034** | **+0.039** / **+0.072** / **+0.063** | **Strong evidence when choosing between low leads.** On trick 0, leading a 0-point singleton gives higher predicted win probability in 85.4% of applicable opening states, averaging +2.402 percentage points. With zero trumps, the strict-win interval crosses zero (+0.349 percentage points). |
| **W5. Lead into partner's known void** (best lead into partner void vs best other lead) | 1,491 | +0.319 [+0.162, +0.477] | -0.030 [-0.478, +0.418] | +0.004 [-0.007, +0.015] | **Card points improve; strict-win and match-point effects remain uncertain.** Card points rise (+0.426 points on tricks 5 to 8), while the strict-win and net match-point intervals span both modest gains and modest losses. |
| **W6. Feed partner your highest card** (requires both a scoring and a 0-point non-trump, 4th seat / 3rd seat / 3rd-seat Ace / 3rd-seat partner trump) | 1,157 / 2,705 / 566 / 476 | **+1.561** / +0.245 / **-0.649** / **-1.260** | **+2.148** / +0.519 / **-1.493** / **-2.309** | **+0.074** / +0.010 / **-0.043** / **-0.076** | **Confirmed in fourth seat; conditional in third seat.** Fourth-seat feeding is strongly positive. In third seat, marginal subgroups show positive averages when the best feed is a Seven (+0.741 points, +1.591 percentage points) or K/J/Q (+0.365 points), and negative averages when the best feed is an Ace (-0.649 points) or when partner won with a trump (-1.260 points). Those figures are separate marginal subgroups rather than tested intersections. |
| **W7. Trump vs discard and Rule 17** (lowest winning trump vs lowest non-trump discard while void and opponent leads, `trick_pts == 0` / `2 to 4` / `>= 10` / Rule 17) | 790 / 928 / 1,055 / 187 | **-0.755** / **+1.559** / **+10.035** / +0.743 | **-1.784** / **+2.248** / **+16.525** / +0.492 [-0.721, +1.706] | **-0.058** / **+0.076** / **+0.481** / +0.019 | **Zero trick points is the best compact observed split.** A single split (`trick_points == 0` discard, otherwise trump) captures 97.04% of the fitted GBDT phase-aligned gain and 90.56% of pure-win gain. Rule 17's single-trump win-probability interval crosses zero ([-0.721, +1.706] percentage points). |
| **W8. Overtake partner when following suit** (highest winning follow vs lowest duck, 3rd seat / 4th seat) | 650 / 389 | **+1.461** / +0.187 | **+1.685** / -0.178 [-0.935, +0.578] | **+0.067** / +0.013 | **Third-seat overtaking improves the mean; fourth-seat results are inconclusive.** Overtaking in third seat helps protect tricks from fourth seat, whereas fourth-seat overtaking has a win interval spanning zero. The learned tree adds a branch avoiding fourth-seat Ace overtaking when 6 or fewer trumps remain unseen. |
| **W9. Beat winning opponent when following suit** (cheapest winning follow vs lowest duck, overall / later opponent known void) | 3,009 / 91 | **+2.395** / +0.182 | **+3.579** / +0.675 [-1.260, +2.610] | **+0.119** / +0.017 | **Confirmed overall; benefit attenuates in the known-void subgroup.** Beating a winning opponent gains strongly overall (especially on 10+ point tricks, +12.303 points and +20.088 percentage points), while the 91-state known-void subgroup is uncertain (+0.675 percentage points, [-1.260, +2.610]). |
| **W10. Points vs strict win vs match points** (selected-card disagreement across legal cards, overall / trick 6) | 36,000 / 3,873 | Not applicable | Disagreement 22.7% / **33.4%** | Disagreement 18.8% / **30.8%** | **Substantial late-game divergence.** Optimizing card points instead of strict-win probability costs 0.506 percentage points per decision on trick 6 and 0.483 percentage points on trick 7 (near-ties explain part of the raw card disagreement rate, and the switch from critic to terminal rollouts at trick 7 reduces raw disagreement sharply). Win probability and match points diverge most in lopsided games (`abs(score_diff) > 25`, 24.3% disagreement in both extremes). |

## Empirically validated compact Sueca strategy (five rules)

Every rule below was audited against exact source code ([heuristic.rs](../code/src/sueca_solver/src/heuristic.rs), [handbook.rs](../code/src/sueca_solver/src/handbook.rs)) and tested in full games ([human-rules-retest.md](human-rules-retest.md), [handbook-validate.txt](results/handbook-validate.txt), [handbook-clean-confirm.txt](results/handbook-clean-confirm.txt)).

### Rule 1. Partner feeding (`Depth2` and production `FeedAndLead`)

- **Conditions.** Partner is currently winning the trick in third or fourth seat, and you hold at least two legal non-trump cards of differing point values.
- **Recommendation (two closely related implementations).**
  - **Frozen `Depth2`** ([human_rules_retest.rs](../code/src/sueca_solver/examples/human_rules_retest.rs)) feeds the maximum non-trump when following suit, feeds high off-suit when partner is secure (fourth seat, or third seat when no unseen card held by fourth seat can beat partner given known voids), and feeds low when partner is vulnerable.
  - **Production `FeedAndLead`** ([heuristic.rs](../code/src/sueca_solver/src/heuristic.rs)) also feeds high when following suit, uses a more conservative off-suit partner-security test, and avoids feeding an off-suit Ace even when secure (preferring the highest scoring non-master card, or the lowest card if none exists, resembling `Depth3b`).
- **Empirical evidence.** Counterfactual fourth-seat feeding gains +1.561 points (+2.148 percentage points). In full games against strong opponents ([human-rules-retest.md](human-rules-retest.md)), frozen `Depth2` added **+3.833, +1.250, +4.050, and +2.083 percentage points** across the four tested neural-v1 and corrected-PIMC environments. On top of `H1` in [handbook-validate.txt](results/handbook-validate.txt), adding `H2` (`HB_12 minus HB_1`) added +3.683 percentage points against `v3_s2 Direct`.
- **Known exceptions.** In third seat, `SmartFeed3rd` suppressed unsafe scoring feeds (when partner won with a trump or fourth seat was known void) and conditionally allowed Aces with 7+ unseen trumps or 45+ team points. That complete modification lost -0.500 percentage points against `v3_s2 Direct` in [handbook-validate.txt](results/handbook-validate.txt) and hurt `F+All5` relative to `F+Clean2` on the confirmatory seed. One hypothesis is that heuristic continuations fail to cash retained Aces reliably, though that mechanism has not been isolated experimentally.

### Rule 2. Hold trumps on lead unless holding four or more (`L1` and `Trump4Plus`)

- **Conditions.** You are leading to a trick and have a choice of suits.
- **Recommendation.**
  - **`L1` (inside `FeedAndLead`)** leads the lowest trump when you hold four or more trumps and have no deterministic non-trump master card to cash (even if zero unseen trumps remain).
  - **`Trump4Plus` (surgical upgrade)** overrides `FeedAndLead` whenever you hold four or more trumps and at least one trump remains unseen, leading the Trump Ace if held and otherwise the lowest trump.
- **Empirical evidence.** Counterfactual trump leads lose -1.760 points with 1 trump and -1.199 points with 2 trumps, but gain +0.937 points (+1.104 percentage points, +0.057 net match points) with 4+ trumps. Added alone on top of `FeedAndLead` ([handbook-validate.txt](results/handbook-validate.txt)), `F+Trump4Plus` gained +0.136 card points [+0.022, +0.250], +0.550 percentage points win margin [-0.060, +1.160], and +0.009 net match points [+0.001, +0.016] versus `FeedAndLead`, plus +0.109 card points [+0.001, +0.216] versus `v3_s2 Direct`. It fires on about 1.1% to 1.2% of non-forced decisions.

### Rule 3. Escape dangerous honor-only non-trump leads (`L2`)

- **Conditions.** You are leading to a trick, you hold at least one non-trump master, every non-trump suit you hold has a lowest card worth more than 2 points (no 0-point or Queen exit card in any non-trump suit), and your highest trump is itself a master trump.
- **Recommendation.** Lead that master trump instead of breaking an expensive non-trump suit.
- **Empirical evidence.** Validated incrementally on top of `Depth2 + L1` across all four environments in [human-rules-retest.md](human-rules-retest.md), clearing zero on card points, win margin (+0.350 to +1.083 percentage points), and net match points in every tested environment.

### Rule 4. Create a ruffing void with an early singleton low lead (`SingletonVoid`)

- **Conditions.** You are leading on tricks 0 to 4, you hold at least one trump, and `FeedAndLead` already chose a 0-point non-trump lead (`Trump4Plus` takes precedence when both apply).
- **Recommendation.** Lead the lowest-ranked 0-point non-trump singleton from a suit in which neither opponent is known void (breaking ties by card ID).
- **Empirical evidence.** Counterfactual gain is +0.840 points (+1.292 percentage points) overall, rising to +1.582 points (+2.402 percentage points, higher predicted win probability in 85.4% of applicable opening states) on trick 0 and +1.307 points (+2.034 percentage points) with 3+ trumps. `SingletonVoid` is the strongest individually demonstrated surgical upgrade on top of `FeedAndLead` ([handbook-validate.txt](results/handbook-validate.txt)), beating `FeedAndLead` head-to-head by **+0.967 percentage points** [+0.096, +1.838], **+0.359 card points** [+0.232, +0.486], and **+0.019 net match points** [+0.009, +0.029]. It fires on about 1.7% to 2.0% of non-forced decisions.

### Rule 5. Never lead a naked unguarded Seven (`AntiNakedSeven`)

- **Conditions.** You are leading a non-trump suit and your baseline choice is a non-trump Seven that is not the suit boss and is not guarded by the Ace of that suit in your hand, while at least one safer non-trump card exists.
- **Recommendation.** Replace the naked Seven with the lowest-point, lowest-rank non-naked non-trump card (breaking ties by card ID).
- **Empirical evidence.** Counterfactual loss of leading a naked Seven is -3.920 card points (-6.926 percentage points, -0.206 net match points). Because `FeedAndLead` already prefers low cards and escapes honor-only suits via `L2`, `AntiNakedSeven` fires on only 0.006% to 0.016% of non-forced decisions on top of `F+Clean2`, so its incremental effect on top of `F+Clean2` is indistinguishable from zero (+0.003 points [-0.004, +0.009] versus `FeedAndLead`, +0.001 points [-0.008, +0.009] versus `v3_s2 Direct`). For human players without a heuristic baseline, avoiding naked Sevens remains one of the highest-value single habits in Sueca.

## Complexity-versus-strength Pareto frontier

On the 6,000 held-out test deals across all six binary tactical dilemmas (`leading_ace`, `leading_trump`, `feeding_high`, `trump_vs_discard`, `following_overtake`, `following_beat_opp`), dynamic programming over validation regret selects optimal allocations for each total decision-tree leaf budget (constants cost zero leaves; [strategy-discovery-analysis.md](results/strategy-discovery-analysis.md)). Note that these six dilemmas overlap and rely on the teacher's within-category card selection, so summed dilemma regret does not directly determine complete-policy game strength. Because phase-aligned and pure-win frontiers choose different tree allocations at the same leaf budget, both frontiers are reported separately.

### Phase-aligned objective frontier (card points / 120 on tricks 0 to 4, win probability on tricks 5 to 8)

| Leaf budget | Leaves used | Held-out phase-aligned regret | Held-out card-point regret | Held-out win regret (percentage points) | Share of 31-leaf gain | Allocation |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 0 | 0.008609 | 0.6283 | 1.1914 | 0.0% | Best constant per dilemma |
| 2 | 2 | 0.008088 | 0.6322 | 1.1353 | 23.6% | `leading_trump` depth 1 |
| 4 | 4 | 0.007665 | 0.5995 | 1.1010 | 42.7% | `leading_ace` depth 1, `leading_trump` depth 1 |
| 8 | 8 | 0.007027 | 0.5432 | 1.0140 | **71.6%** | `leading_ace` depth 1, `leading_trump` depth 2, `trump_vs_discard` depth 1 |
| 16 | 16 | 0.006558 | 0.5007 | 0.9383 | **92.8%** | Depth 2 on `leading_ace`, `leading_trump`, `feeding_high`, `trump_vs_discard` |
| 32 | 31 | 0.006399 | 0.5099 | 0.9024 | 100.0% | Depth 3 on `leading_trump`, `feeding_high`, `following_overtake`; depth 2 on `leading_ace`, `trump_vs_discard` |

### Pure-win objective frontier (win probability across tricks 0 to 8)

| Leaf budget | Leaves used | Held-out pure-win regret (percentage points) | Held-out card-point regret | Share of 31-leaf gain | Allocation |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 0 | 1.1914 | 0.6283 | 0.0% | Best constant per dilemma |
| 2 | 2 | 1.1353 | 0.6322 | 19.2% | `leading_trump` depth 1 |
| 4 | 4 | 1.0724 | 0.6056 | 40.7% | `leading_trump` depth 1, `trump_vs_discard` depth 1 |
| 8 | 8 | 1.0087 | 0.5757 | **62.5%** | `leading_trump` depth 1, `feeding_high` depth 2, `trump_vs_discard` depth 1 |
| 16 | 16 | 0.9341 | 0.5447 | **88.0%** | Depth 2 on `leading_ace`, `feeding_high`, `following_overtake`; depth 1 on `leading_trump`, `trump_vs_discard` |
| 32 | 31 | 0.8989 | 0.5327 | 100.0% | Depth 4 on `feeding_high`; depth 3 on `trump_vs_discard`; depth 2 on `leading_ace`, `leading_trump`, `following_overtake` |

The first 8 leaves capture **71.6%** of the observed 31-leaf phase-aligned improvement and **62.5%** of pure-win improvement. Sixteen leaves capture **92.8%** and **88.0%**, respectively. Histogram Gradient Boosting provides a flexible predictive benchmark on each individual dilemma, not a theoretical ceiling on all playable policies.

## Confirmatory full-game validation and the transfer lesson

Following our initial exploratory validation ([handbook-validate.txt](results/handbook-validate.txt), seed `20261601`), we ran a fresh confirmatory benchmark ([handbook-clean-confirm.txt](results/handbook-clean-confirm.txt), seed `20261701`, 3,000 paired deals per benchmark) comparing `FeedAndLead`, **`F+Clean2`** (`FeedAndLead + SingletonVoid + Trump4Plus`), **`F+Clean3`** (adding `AntiNakedSeven`), and `F+All5` (also adding `SmartFeed3rd` and `H4Follow`). Win margin is defined as `P(win) - P(loss)` in percentage points.

| Confirmatory benchmark (`seed = 20261701`, 3,000 paired deals) | Card points | Strict win delta (percentage points) | Win margin `P(win) - P(loss)` (percentage points) | Net match points |
| --- | ---: | ---: | ---: | ---: |
| **`F+Clean2 minus FeedAndLead`** vs `FeedAndLead` (2-seat) | **+0.571** [+0.415, +0.727] | **+0.950** [+0.433, +1.467] | **+1.633** [+0.654, +2.613] | **+0.028** [+0.017, +0.039] |
| `F+Clean2 minus F+All5` vs `FeedAndLead` (2-seat) | **+0.118** [+0.062, +0.174] | **+0.250** [+0.041, +0.459] | **+0.533** [+0.131, +0.936] | **+0.007** [+0.003, +0.012] |
| **`F+Clean2 minus FeedAndLead`** vs `v3_s2 Direct` (2-seat) | **+0.267** [+0.083, +0.451] | **+0.667** [+0.070, +1.263] | **+1.383** [+0.215, +2.552] | **+0.016** [+0.002, +0.029] |
| `F+Clean2 minus FeedAndLead` vs `v3_s2 Direct` (1-seat, 4-seat balanced) | **+0.126** [+0.029, +0.224] | +0.233 [-0.092, +0.559] | +0.425 [-0.214, +1.064] | +0.005 [-0.002, +0.012] |
| `F+Clean2 minus F+All5` vs `v3_s2 Direct` (1-seat, 4-seat balanced) | **+0.099** [+0.057, +0.140] | **+0.233** [+0.084, +0.383] | **+0.442** [+0.160, +0.724] | **+0.006** [+0.002, +0.009] |
| `F+Clean2 minus FeedAndLead` vs Corrected `PIMC(32)` (2-seat) | +0.058 [-0.126, +0.242] | +0.433 [-0.195, +1.062] | +0.650 [-0.576, +1.876] | +0.008 [-0.006, +0.022] |
| `F+Clean2 minus F+All5` vs Corrected `PIMC(32)` (2-seat) | **+0.148** [+0.077, +0.220] | **+0.383** [+0.160, +0.607] | **+0.733** [+0.291, +1.176] | **+0.010** [+0.005, +0.015] |
| `F+Clean3 minus F+Clean2` across all four benchmarks | -0.003 to +0.003 | -0.017 to 0.000 | -0.033 to +0.017 | 0.000 |

Prior exploratory benchmarks (`seed = 20261601`, [handbook-validate.txt](results/handbook-validate.txt)) also establish the baseline upgrade and negative controls.

| Reference benchmark (`seed = 20261601`, 3,000 paired deals) | Card points | Strict win (%) | Win margin `P(win) - P(loss)` (percentage points) | Net match points |
| --- | ---: | ---: | ---: | ---: |
| `FeedAndLead` vs `Heuristic(current)` (2-seat) | 61.988 | 52.333% | +6.600 [+5.341, +7.859] | +0.102 [+0.087, +0.116] |
| `F+All5` vs `FeedAndLead` (2-seat, +0.583 percentage points strict win over F) | 60.432 | 49.683% | +1.233 [+0.174, +2.293] | +0.023 [+0.011, +0.035] |
| **Negative control (`HB_All` vs `FeedAndLead`)** | 58.478 | 46.267% | **-5.400** [-7.041, -3.759] | **-0.080** [-0.098, -0.061] |

- **Why removing non-transferring overrides mattered.** On the confirmatory seed, dropping `SmartFeed3rd` and `H4Follow` from `F+All5` to form **`F+Clean2`** (`FeedAndLead + SingletonVoid + Trump4Plus`) strictly outperformed `F+All5` on all four metrics against `FeedAndLead` (+0.533 percentage points), in single-seat play with `v3_s2` (+0.442 percentage points), and against corrected `PIMC(32)` (+0.733 percentage points). Changing only **2.88% to 3.07%** of non-forced decisions, `F+Clean2` cleared zero on all four metrics against both `FeedAndLead` (+1.633 percentage points margin, +0.950 percentage points strict win, +0.571 points) and `v3_s2 Direct` (+1.383 percentage points margin, +0.667 percentage points strict win, +0.267 points).
- **Why wholesale replacement (`HB_All`) failed.** Adding the full counterfactual lead replacement `H3` on top of `HB_12` (`HB_123 minus HB_12` on the `H0` baseline) dropped win margin by -3.783 percentage points against `H0` and -3.117 percentage points against `v3_s2 Direct`. Adding `H1` (`trick_points == 0` discard with `trick_number <= 7` and `own_score <= 54`) gave an inconclusive -0.767 percentage points against `v3_s2 Direct` (interval crossing zero). Counterfactual single-decision regrets evaluate moves under the neural teacher's continuation policy. Replacing a complete heuristic with rules distilled under a much stronger continuation can break synergy between opening leads and later follow-up play.
- **Aggregate policy gap to neural play.** Even after the confirmatory `F+Clean2` upgrade, the compact human rule set trails zero-search `v3_s2 Direct` by **-14.867 percentage points** win margin (-16.250 percentage points for `FeedAndLead` on the same seed). Subsequent phase-swap and history-masking experiments ([cooperation-and-gap.md](cooperation-and-gap.md)) decomposed that gap into leading (`-5.12` percentage points), off-suit void ruffing/discarding (`-4.13` percentage points), and off-suit partner feeding (`-2.50` percentage points), while showing that `v3_s2` beats the handbook by about `+9.5` percentage points even with zero GRU sequence history. Follow-up two-seed confirmatory testing (`20261601` / `20261801` / `20261901` / `20262001`, [score-count-explore.txt](results/score-count-explore.txt), [score-count-confirm.txt](results/score-count-confirm.txt)) confirmed four additional compact upgrades folded into the live `HANDBOOK_PLAY` bot: protecting sole Seven guards and clearing zero-point singletons on discard (`+0.33` to `+0.35` percentage points against `v3_s2`), safer third-seat follow feeding (`+0.32` percentage points against `F+Clean2`), pulling the last 1 to 2 opposing trumps with a master trump when holding a side-suit master (`+0.06` to `+0.08` points and `+0.15` to `+0.22` percentage points against `v3_s2`), and cutting with an unbeatable high trump when it immediately locks 61 points (`+0.35` to `+0.45` percentage points win margin against `HANDBOOK_PLAY`, `+0.10` to `+0.23` percentage points against `v3_s2`).

## Reproducing the pipeline

```bash
# 1. Generate 180,000 counterfactual 128-world CriticDepth1PIMC decisions (30,000 deals)
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example strategy_discovery -- \
  code/checkpoints/neural/neural_teacher_v3_s2.bin \
  code/checkpoints/neural/iter4_fast_rollout.bin \
  code/checkpoints/neural/iter4_perfect_critic.bin \
  /tmp/sueca_strategy_csv 30000 6 128 0.50 20261501

# 2. Run wisdom tests, regret-weighted trees, and Pareto frontier on deal-disjoint splits
uv run --with numpy --with pandas --with scikit-learn python3 code/scripts/discover_rules.py \
  --in-dir /tmp/sueca_strategy_csv \
  --out-json docs/results/strategy-discovery-rules.json \
  --out-md docs/results/strategy-discovery-analysis.md

# 3. Run exploratory and confirmatory clean-bundle full-game validation (3,000 paired deals each)
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example handbook_validate -- \
  code/checkpoints/neural/neural_teacher_v3_s2.bin 3000 20261601

cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example handbook_validate -- \
  --clean-confirm code/checkpoints/neural/neural_teacher_v3_s2.bin 3000 20261701
```
