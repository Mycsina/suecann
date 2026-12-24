# Leading strategy discovery and validation

`select_card_heuristic` in [heuristic.rs](../code/src/sueca_solver/src/heuristic.rs) uses a fixed two-step lead rule: always cash the shortest-suit non-trump master when holding one, and otherwise lead the lowest card of the longest non-trump suit. It never leads a trump while holding any non-trump card and never leads a short suit to create a void.

This experiment measures counterfactual move values for leading decisions under `PIMC-LateStrictWin(16)` and `Heuristic(current)`, fits Pareto-optimal rules, and validates frozen leading rules in repeated full-game play against `Heuristic(current)`, `PIMC-16`, and `PIMC-32`.

## Method

Play 6,000 training deals and 6,000 held-out test deals with `PIMC-LateStrictWin(16)` on all four seats. On each deal, sample one general lead on tricks 1 through 9 for choice diagnostics, one master-lead state (holding a non-trump master and at least one alternative), and one no-master lead state. Extract 16 strictly observable features and evaluate candidate leads under paired continuation seeds for both `PIMC-LateStrictWin(16)` and `Heuristic(current)`.

Candidate lead actions:

- `CashMasterShort`: non-trump master in shortest suit (exact incumbent).
- `CashMasterLong`: non-trump master in longest suit.
- `LeadTrumpHigh` and `LeadTrumpLow`: highest and lowest trump in hand.
- `LeadLowLong`: lowest card in longest non-trump suit (exact incumbent fallback).
- `LeadLowShort`: lowest card in shortest non-trump suit, preferring zero-point cards before point-bearing short suits.
- `LeadLowNonTrump`: lowest non-master non-trump card.

```bash
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example leading_strategy -- 6000 6000 16 517903
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example leading_strategy -- validate 50000 3000 2000 628411
```

Raw outputs live in [leading-strategy.txt](results/leading-strategy.txt) and [leading-validation.txt](results/leading-validation.txt).

## What PIMC-16 leads and where the incumbent fails

On 6,000 held-out leads (`Diagnostic 0`), `PIMC-LateStrictWin(16)` chose `NonTrumpLowShort` on 24.3% of leads (versus 7.6% for incumbent `NonTrumpLowLong`), `CashMaster` on 23.1% (`CashMasterShort` 20.1%, `CashMasterOther` 3.0%), trumps on 22.3% (`TrumpLow` 13.7%, `TrumpHigh` 8.6%), and non-master point cards on 13.6%.

Held-out counterfactual comparisons (`PIMC-LateStrictWin(16)` continuations, deal-clustered 95% intervals):

| Comparison (alternative minus baseline) | Held-out n | Always alternative (pts / strict wins) | Best fitted `CardPoints` rule (pts / strict wins) |
| --- | ---: | ---: | ---: |
| `LeadTrumpHigh` vs `CashMasterShort` (M1) | 4,076 | −1.152 / −3.238 pp | `shortest_nt_min_pts > 2 && hold_trump_master`: +0.117 [+0.069, +0.166] / +0.172 [−0.002, +0.345] pp (`n=187`) |
| `LeadLowNonTrump` vs `CashMasterShort` (M2) | 5,633 | −1.258 / −2.787 pp | 0 splits (`CashMasterShort` dominates) |
| `CashMasterLong` vs `CashMasterShort` (M3) | 942 | +0.293 [−0.435, +1.021] / +0.849 [−1.450, +3.148] pp | Intervals cross zero |
| `LeadLowShort` vs `LeadLowLong` (N1) | 4,015 | +0.150 [−0.235, +0.535] / +0.946 [−0.294, +2.187] pp | Early (tricks 1–3, `n=2,080`): +0.627 [+0.019, +1.236] / +2.115 [+0.256, +3.975] pp; mid (4–6): −0.630 |
| `LeadTrumpHigh` vs `LeadLowLong` (N2) | 4,850 | −1.707 / −3.567 pp | 0 splits (`LeadLowLong` dominates) |
| `LeadTrumpLow` vs `LeadLowLong` (N3) | 4,850 | −1.089 / −1.959 pp | `own_trumps >= 4`: +0.163 [+0.033, +0.294] / +0.433 [+0.069, +0.797] pp (`n=545`) |

Two findings stand out from single-decision counterfactuals:

- **Cash non-trump masters almost always.** Holding a non-trump master loses over 1.1 points and 2.7 pp overall, except when holding the boss trump with no safe low non-trump cards left (`L2`, +0.117 points across all master leads, roughly +2.5 points on the 4.6% of hands where it applies).
- **Draw trumps with a low trump, not a high trump, when holding 4 or more trumps.** With no non-trump master and 4 or more trumps (`L1`), `LeadTrumpLow` gains +1.45 card points and +3.85 pp on applicable hands (4 trumps: +1.039 pts and +4.337 pp; 5 trumps: +2.306 pts; 6 trumps: +4.952 pts and +19.048 pp), whereas `LeadTrumpHigh` is neutral (+0.024 pts at 4 trumps) because leading high spends trump honors instead of probing partner's honors and extracting enemy trumps cheaply.

## Repeated full-game validation and opponent-strength reversals

Frozen leading rules tested on both focal teammates against unmodified `Heuristic(current)` (50,000 deals), `PIMC-LateStrictWin(16)` (3,000 deals), and `PIMC-LateStrictWin(32)` (2,000 deals) under seed `628411`:

- `L1`: no non-trump master and `own_trumps >= 4` → `LeadTrumpLow`.
- `L2`: has non-trump master, `hold_trump_master`, and `shortest_nt_min_pts > 2` → `LeadTrumpHigh`.
- `L3`: no non-trump master, tricks 1 through 3, and `own_trumps >= 1` → `LeadLowShort`.
- `L3All`: no non-trump master → `LeadLowShort`.

| Arm (both teammates) | vs `Heuristic(current)` (50k deals) pts / strict wins | vs `PIMC-16` (3k deals) pts / strict wins | vs `PIMC-32` (2k deals) pts / strict wins |
| --- | ---: | ---: | ---: |
| `L1` (0.20 acts/hand) | +0.346 / +0.492 [+0.394, +0.590] pp | +0.545 / +1.150 [+0.686, +1.614] pp | +0.582 / +0.925 [+0.353, +1.497] pp |
| `L2` (0.12–0.13 acts/hand) | −0.014 / −0.209 [−0.274, −0.144] pp | +0.273 / +0.383 [+0.133, +0.634] pp | — |
| `L3` (0.52–0.60 acts/hand) | +0.310 / +0.528 [+0.371, +0.685] pp | −0.212 / −0.300 [−1.092, +0.492] pp | — |
| `L3All` (0.88–1.09 acts/hand) | +0.470 / +0.852 [+0.679, +1.025] pp | −0.331 [−0.601, −0.061] / −0.550 pp | — |
| `L1+L2` (0.30–0.33 acts/hand) | +0.341 / +0.302 [+0.188, +0.416] pp | +0.773 / +1.417 [+0.908, +1.926] pp | +0.907 / +1.450 [+0.814, +2.086] pp |
| `L1+L2+L3` (0.74–0.80 acts/hand) | +0.593 / +0.817 [+0.649, +0.985] pp | +0.564 / +0.867 [+0.009, +1.724] pp | +0.749 / +1.450 [+0.452, +2.448] pp |
| `FeedD3b` (0.88–0.93 acts/hand) | +1.714 / +3.143 [+2.998, +3.288] pp | +1.494 / +3.133 [+2.453, +3.814] pp | +1.628 / +3.075 [+2.262, +3.888] pp |
| `FeedD3b + L1+L2+L3` | +2.350 / +4.128 [+3.939, +4.317] pp | +2.054 / +4.067 [+3.102, +5.032] pp | +2.202 / +4.425 [+3.317, +5.533] pp |

## Interpretation

- **`L1` is a universal high-leverage rule.** Leading a low trump with 4 or more trumps and no non-trump master fires once every five hands and gains +0.492 pp against `Heuristic(current)`, +1.150 pp against `PIMC-16`, and +0.925 pp against `PIMC-32`.
- **`L2` helps against PIMC opponents and hurts slightly against `Heuristic(current)`.** Against PIMC opponents who retain trumps to ruff late non-trump masters, pulling the boss trump first adds +0.273 points and +0.383 pp (`L1+L2` reaches +0.907 points and +1.450 pp against `PIMC-32`).
- **Short-suit void creation (`L3` and `L3All`) reverses against strong opponents.** Leading a short non-trump suit beats `Heuristic(current)` by +0.852 pp, but loses −0.331 points against `PIMC-16` and degrades `L1+L2` on both `PIMC-16` (+0.773 down to +0.564 points) and `PIMC-32` (+0.907 down to +0.749 points). `PIMC` opponents read the void and avoid leading back into it, whereas `Heuristic(current)` walks into the ruff.
- **Leading and partner-feeding rules compose cleanly.** The 2×2 interaction between `FeedD3b` and `L1+L2+L3` is slightly positive against `Heuristic(current)` (+0.043 points, +0.168 pp [+0.021, +0.315]) and indistinguishable from zero against `PIMC-16` (−0.003 points) and `PIMC-32` (−0.174 points).
