# Empirically validated handbook of Sueca strategy

This handbook consolidates our empirical strategy discovery program in Sueca. Instead of forcing a constrained model to learn interpretable rules directly, we separated playing strength, counterfactual measurement, symbolic rule extraction, and independent full-game validation.

1. **Strong non-heuristic teacher.** Through four iterations of exact uniform sampling ([exact-sampler-and-reference.md](exact-sampler-and-reference.md)), belief-weighted PIMC ([neural-iter2.md](neural-iter2.md)), and a dedicated four-hand continuation critic ([neural-iter3.md](neural-iter3.md)), we built a converged 128-world offline teacher (`CriticDepth1PIMC(v3_s2, R4, C4, 128, beta = 0.50)`) that beats Iteration 2's best 128-world heuristic-rollout search teacher by +4.967 percentage points (+0.056 net match points; [iter4-teacher-check.txt](results/iter4-teacher-check.txt)) and distilled a zero-search neural player (`v3_s2`) that beats exact-uniform 128-world `PIMC(128, FeedAndLead)` in a single forward pass.
2. **Counterfactual dataset.** [strategy_discovery.rs](../code/src/sueca_solver/examples/strategy_discovery.rs) evaluated 180,000 non-forced decisions across 30,000 mixed strong deals (tricks 0 to 8) under `CriticDepth1PIMC(128)`, measuring expected card points, strict win probability, and Sueca net match points for every legal card on common sampled worlds.
3. **Symbolic rule learning and Pareto frontier.** [discover_rules.py](../code/scripts/discover_rules.py) split the 30,000 deals into strictly disjoint 18,000 train, 6,000 validation, and 6,000 held-out test deals, tested ten traditional Portuguese Sueca heuristics, trained HistGradientBoosting upper bounds, and fit regret-weighted compact decision trees optimizing expected strategic loss plus rule complexity ([strategy-discovery-analysis.md](results/strategy-discovery-analysis.md)).
4. **Independent full-game validation.** [handbook_validate.rs](../code/src/sueca_solver/examples/handbook_validate.rs) tested frozen rules on fresh 3,000-deal benchmarks against `Heuristic(current)`, `FeedAndLead`, corrected `PIMC(32, FeedAndLead)`, and converged `v3_s2 Direct` in both two-seat and four-seat balanced single-seat adoption ([handbook-validate.txt](results/handbook-validate.txt)).

## Ten verdicts on traditional Portuguese Sueca wisdom

All estimates below come from the 6,000 held-out test deals under the converged 128-world `CriticDepth1PIMC` teacher, with deal-clustered 95% confidence intervals.

| Question | Applicable test states | Card-point delta | Strict-win delta (pp) | Net match-point delta | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| **W1. Cash an Ace on lead** (overall / trick 0) | 3,422 / 693 | -0.324 / -0.772 | -0.915 / -1.433 | -0.025 / -0.031 | **Refuted as an unconditional rule.** Cashing an Ace early loses against strong play (especially into an opponent known void, -4.447 points / -7.198 percentage points, or with 7+ unseen cards in suit, -0.713 points). Hold Aces unless you hold zero trumps, opponents hold 8+ trumps, or your team already has 41+ points. |
| **W2. Lead trumps with trump majority** (`own > out` / `own >= 4`) | 808 / 635 | -0.409 / **+0.937** | -0.520 / **+1.104** | -0.015 / **+0.057** | **Threshold refined.** Bare trump majority still loses; leading from 1 or 2 trumps is costly (-1.760 and -1.199 points). The true positive threshold is **four or more trumps** (helps 57.6% of states), plus an aggressive deficit draw when trailing by 17+ points with opponents at 38 to 59. |
| **W3. Lead a Seven (`bisca`)** (naked unguarded / boss Seven) | 2,006 / 2,346 | **-3.920** / -0.642 | **-6.926** / -1.416 | **-0.206** / -0.045 | **Strongly confirmed.** Leading a naked unguarded Seven (Ace unseen outside your hand) is one of the worst errors in Sueca, helping in only 3.6% of situations. |
| **W4. Lead a singleton low card to create a void** (overall / trick 0 / 3+ trumps) | 2,127 / 295 / 526 | **+0.840** / **+1.582** / **+1.307** | **+1.292** / **+2.402** / **+2.034** | **+0.039** / **+0.072** / **+0.063** | **Strongly confirmed.** Leading a 0-point singleton early (trick 0 helps 85.4% of the time) creates high-value ruffing voids whenever you hold trumps; with zero trumps, the strict-win interval crosses zero (+0.349 percentage points). |
| **W5. Lead into partner's known void** | 1,491 | +0.319 [+0.162, +0.477] | -0.030 [-0.478, +0.418] | +0.004 [-0.007, +0.015] | **Mixed.** Improves card points (+0.426 points on tricks 5 to 8) but is neutral on strict wins against the best alternative lead. |
| **W6. Feed partner your highest card** (4th seat / 3rd seat / 3rd-seat Ace / 3rd-seat partner trump) | 1,157 / 2,705 / 566 / 476 | **+1.561** / +0.245 / **-0.649** / **-1.260** | **+2.148** / +0.519 / **-1.493** / **-2.309** | **+0.074** / +0.010 / **-0.043** / **-0.076** | **Confirmed in fourth seat; conditional in third seat.** Fourth-seat feeding is strongly positive. In third seat, feeding a Seven (+0.741 points / +1.591 percentage points) or K/J/Q (+0.365 points) helps when partner holds a boss non-trump, whereas feeding an Ace or feeding when partner won with a trump loses under neural play. |
| **W7. Trump vs discard and Rule 17** (`trick_pts == 0` / `2–4` / `>= 10` / Rule 17) | 790 / 928 / 1,055 / 187 | **-0.755** / **+1.559** / **+10.035** / +0.743 | **-1.784** / **+2.248** / **+16.525** / +0.492 | **-0.058** / **+0.076** / **+0.481** / +0.019 | **Refined.** The exact threshold is **0 trick points**, not `< 5` points. A single split (`trick_points == 0 -> discard`, else trump) captures **97.04%** of GBDT's phase-aligned explainable gain and 90.56% of pure-win gain. |
| **W8. Overtake partner when following suit** (3rd seat / 4th seat) | 650 / 389 | **+1.461** / +0.187 | **+1.685** / -0.178 | **+0.067** / +0.013 | **Third-seat security play.** Overtaking partner is valuable in third seat with an Ace or Seven to prevent fourth seat from stealing the trick, and unnecessary in fourth seat (never burn an Ace in fourth seat when 6 or fewer trumps remain unseen). |
| **W9. Beat winning opponent when following suit** (overall / later opponent void) | 3,009 / 91 | **+2.395** / +0.182 | **+3.579** / +0.675 | **+0.119** / +0.017 | **Confirmed with one clear exception.** Beating a winning opponent is strongly positive (especially on 10+ point tricks, +12.303 points / +20.088 percentage points), but collapses when a later opponent is known void in the led suit. |
| **W10. Points vs strict win vs match points** (overall / trick 6) | 36,000 / 3,873 | — | Disagreement 22.7% / **33.4%** | Disagreement 18.8% / **30.8%** | **Substantial late-game divergence.** Optimizing card points instead of strict-win probability costs 0.506 percentage points per decision on trick 6 and 0.483 percentage points on trick 7. Win probability and match points diverge most in lopsided games (`|score_diff| > 25`, 24.3% disagreement). |

## Empirically validated compact Sueca strategy (five core rules)

Every rule below survived **both** counterfactual discovery and independent full-game validation against strong players ([human-rules-retest.md](human-rules-retest.md), [handbook-validate.txt](results/handbook-validate.txt)).

### Rule 1 — Partner feeding (`Depth2`)

- **Conditions.** Partner is currently winning the trick and you are not forced to play a single card.
- **Recommendation.** In fourth seat (or when partner's card is a boss card and your team is not exposed to a known fourth-seat void), feed your highest-point non-trump card (`A > 7 > K > J > Q`). In third seat when partner's winning card is vulnerable, discard your lowest-value non-trump card.
- **Empirical evidence.** Counterfactual fourth-seat feeding gains +1.561 points (+2.148 percentage points). In full games, `Depth2` is the single largest human rule upgrade, adding +4.5 to +5.2 percentage points over `Heuristic(current)` and +3.68 percentage points against converged `v3_s2 Direct`.
- **Known exceptions.** In third seat against strong neural opponents, feeding when partner won with a trump (-1.260 points) or feeding an Ace into a non-boss trick (-0.649 points) is risky, though further restricting `Depth2` with a hard third-seat Ace ban hurt full-game heuristic play by -0.500 percentage points against `v3_s2` because heuristic continuations fail to cash held Aces reliably.

### Rule 2 — Hold your trumps on lead unless you hold four or more (`L1` + `Trump4Plus`)

- **Conditions.** You are leading to a trick and hold both trumps and non-trumps.
- **Recommendation.** Do not lead trumps when holding 1, 2, or 3 trumps (except under Rule 3). When holding **four or more trumps** and at least one trump remains unseen, lead a trump (lead the Trump Ace if you hold it, otherwise a low trump) to draw opposing trumps.
- **Empirical evidence.** Counterfactual trump leads lose -1.760 points with 1 trump and -1.199 points with 2 trumps, but gain +0.937 points (+1.104 percentage points, +0.057 net match points) with 4+ trumps. In full games on top of `FeedAndLead`, adding `Trump4Plus` gained +0.136 card points (+0.022 to +0.250), +0.550 percentage points (-0.060 to +1.160), and +0.009 net match points (+0.001 to +0.016) head-to-head against `FeedAndLead`, plus +0.109 card points (+0.001 to +0.216) against `v3_s2 Direct`.

### Rule 3 — Escape dangerous honor-only non-trump leads (`L2`)

- **Conditions.** You are leading to a trick, hold trumps, and every non-trump suit in your hand has minimum card value greater than 2 points (you hold no 0-point or Queen exit cards in any non-trump suit).
- **Recommendation.** Lead a trump instead of breaking an honor-only non-trump suit (especially avoiding naked Sevens).
- **Empirical evidence.** Validated across all four strong environments in [human-rules-retest.md](human-rules-retest.md), clearing zero incrementally on card points, win margin (+0.35 to +1.08 percentage points), and net match points in every tested environment.

### Rule 4 — Create a ruffing void with an early singleton low lead (`SingletonVoid`)

- **Conditions.** You are leading on tricks 0 to 4, hold at least one trump, and are choosing among 0-point non-trump leads.
- **Recommendation.** Prefer a **singleton** 0-point non-trump card from a suit in which neither opponent is known void.
- **Empirical evidence.** Counterfactual gain is +0.840 points (+1.292 percentage points) overall, rising to +1.582 points (+2.402 percentage points, 85.4% win improvement) on trick 0 and +1.307 points (+2.034 percentage points) with 3+ trumps. In full games on top of `FeedAndLead`, `F+SingletonVoid` beat `FeedAndLead` head-to-head by **+0.967 percentage points** (+0.096 to +1.838), **+0.359 card points** (+0.232 to +0.486), and **+0.019 net match points** (+0.009 to +0.029).

### Rule 5 — Never lead a naked unguarded Seven (`AntiNakedSeven`) and protect zero-point ruffs only selectively

- **Conditions.** You are leading a non-trump suit containing a Seven whose Ace is neither played nor in your hand.
- **Recommendation.** Never lead the naked Seven when any safer non-trump card exists.
- **Empirical evidence.** Counterfactual loss of leading a naked Seven is -3.920 card points (-6.926 percentage points, -0.206 net match points; helps in only 3.6% of states). Because `FeedAndLead` already prefers low cards and escapes honor-only suits via `L2`, `AntiNakedSeven` fires rarely on top of `FeedAndLead` (+0.006 points), but serves as an essential human safeguard.

## Complexity-versus-strength Pareto frontier

On the 6,000 held-out test deals across all six binary tactical dilemmas (`leading_ace`, `leading_trump`, `feeding_high`, `trump_vs_discard`, `following_overtake`, `following_beat_opp`), dynamic programming over validation regret produces an out-of-sample complexity-versus-strength frontier ([strategy-discovery-analysis.md](results/strategy-discovery-analysis.md)).

| Rule budget | Rules used | Held-out phase-aligned regret | Held-out pure-win regret (pp) | Held-out card-point regret | Dominant rules added |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 0 | 0.008609 | 1.1914 | 0.6283 | Best constant per dilemma |
| 2 | 2 | 0.008088 | 1.1353 | 0.6322 | `leading_trump` depth 1 |
| 4 | 4 | 0.007665 | 1.0724 | 0.5995 | `+ leading_ace` (phase) or `+ trump_vs_discard` (pure win) |
| 8 | 8 | 0.007027 | 1.0087 | 0.5432 | `+ trump_vs_discard` depth 1, `leading_trump` depth 2, `feeding_high` depth 2 |
| 16 | 16 | 0.006558 | 0.9341 | 0.5007 | Depth 2 across leading, feeding, and trumping |
| 32 | 31 | 0.006399 | 0.8989 | 0.5099 | Depth 3 across leading, feeding, and overtaking |

Nearly three-quarters of the total tree-achievable regret reduction arrives in the first **8 to 16 rules**; adding 15 more rules (16 to 31) trims pure-win regret by only 0.035 percentage points.

## Full-game validation and the counterfactual-to-heuristic transfer lesson

Full-game validation across 3,000 paired deals per benchmark ([handbook-validate.txt](results/handbook-validate.txt)) produced two equally important lessons.

| Benchmark (3,000 paired deals each) | Card points | Strict win (%) | Win margin (pp) | Net match points |
| --- | ---: | ---: | ---: | ---: |
| `FeedAndLead` vs `Heuristic(current)` | 61.988 | 52.333% | +6.600 [+5.341, +7.859] | +0.102 [+0.087, +0.116] |
| `F+SingletonVoid` vs `FeedAndLead` | 60.359 | 49.567% | **+0.967** [+0.096, +1.838] | **+0.019** [+0.009, +0.029] |
| `F+Trump4Plus` vs `FeedAndLead` | 60.136 | 49.367% | +0.550 [-0.060, +1.160] | **+0.009** [+0.001, +0.016] |
| `F+All5` vs `FeedAndLead` | 60.432 | 49.683% | **+1.233** [+0.174, +2.293] | **+0.023** [+0.011, +0.035] |
| `F+All5 minus FeedAndLead` vs `v3_s2 Direct` (2-seat) | **+0.232** [+0.041, +0.423] | +0.417 pp | +0.717 [-0.440, +1.873] | +0.009 [-0.005, +0.022] |
| `F+All5 minus FeedAndLead` vs `v3_s2 Direct` (1-seat, 4-seat balanced) | +0.049 [-0.059, +0.157] | +0.033 pp | +0.050 [-0.621, +0.721] | +0.001 [-0.007, +0.009] |
| `F+All5 minus FeedAndLead` vs Corrected `PIMC(32)` | +0.019 [-0.179, +0.216] | +0.217 pp | +0.367 [-0.923, +1.656] | +0.002 [-0.013, +0.017] |
| **Negative control:** `HB_All` (full lead replacement `H3`) vs `FeedAndLead` | 58.478 | 46.267% | **-5.400** [-7.041, -3.759] | **-0.080** [-0.098, -0.061] |

- **Why `HB_All` lost while surgical upgrades won.** In `HB_All`, replacing `FeedAndLead`'s lead heuristics wholesale with `H3` (which suppressed Ace leads based on counterfactual `Q(Ace) - Q(best_neural_non_Ace)`) dropped performance by -3.783 percentage points versus `H0` and -3.117 percentage points versus `v3_s2`. Similarly, discarding on 0-point tricks throughout tricks 0 to 7 (`H1`) lost -0.767 percentage points against `v3_s2` when paired with a heuristic continuation. Counterfactual single-decision regrets assume the neural teacher's continuation policy after you hold back an Ace or preserve a trump. Without neural follow-up play, holding back guaranteed tricks can backfire against a strong opponent.
- **What transfers robustly.** Adding `SingletonVoid` and `Trump4Plus` surgically on top of `FeedAndLead` (`Depth2 + L1 + L2`) improves head-to-head play against `FeedAndLead` by **+1.233 percentage points** (+0.432 card points, +0.023 net match points) and improves card points against converged `v3_s2 Direct` (+0.232 points) while remaining non-negative in single-seat partnership play with `v3_s2` and against corrected `PIMC(32)`. Even so, the best compact human rule set still trails zero-search `v3_s2 Direct` by -15.9 percentage points, quantifying how much of expert Sueca strength comes from continuous history tracking, card counting, and partner inference rather than static local rules.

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

# 3. Validate frozen Handbook rules in full games across 3,000 paired deals per benchmark
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example handbook_validate -- \
  code/checkpoints/neural/neural_teacher_v3_s2.bin 3000 20261601
```
