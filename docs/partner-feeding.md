# Partner-feeding rule discovery

Section 4 of the research plan asks when the common Sueca heuristic ("when your partner is winning the trick, give them your highest-value card") holds and when it reverses. This experiment measures counterfactual move values under `PIMC-LateStrictWin(16)` and `Heuristic(current)`, fits a Pareto frontier of human-readable rules, and validates the discovered rules across 100,000 full hands.

## Method

Play 8,000 training deals and 8,000 held-out test deals with `PIMC-LateStrictWin(16)` on all four seats. An eligible decision occurs on tricks 1 through 9 when the acting player sits third or fourth, partner currently wins the trick, and the player holds at least two legal non-trump cards with different point values (`7,934` eligible training deals and `7,934` held-out test deals; one eligible decision sampled uniformly per deal).

At each sampled decision, compare three candidate cards under paired continuation seeds for both `PIMC-LateStrictWin(16)` and `Heuristic(current)`:

- **`FeedMax` (folk rule).** Highest-point legal non-trump card (breaking ties by non-master, then lower rank).
- **`FeedNonMasterMax`.** Highest-point legal non-trump card that is not the highest unplayed card in its suit, falling back to `PlayLow` if every point-bearing card is a master.
- **`PlayLow`.** Lowest-point, lowest-ranked legal non-trump card.

Extract 15 strictly observable features covering trick order, suit following, partner trick security (accounting for publicly known opponent voids), trump status, master status, void creation, overtaking, scores, and tricks remaining. Fit depth-1, depth-2, and depth-3 trees (`min_leaf = 317`) on the training deals, evaluate on the held-out deals, and validate the discovered rules in repeated full-game play across 50,000 paired deals (100,000 hands) against `Heuristic(current)`.

```bash
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example partner_feeding -- 8000 8000 16 319741
cargo run --locked --release --manifest-path code/Cargo.toml -p sueca_solver --example partner_feeding -- validate 50000 419283
```

[Raw partner-feeding results](results/partner-feeding.txt) list all 23 strata, fitted trees, and repeated-play totals.

## Where the folk rule holds and where it reverses

Values show `FeedMax` minus `PlayLow` on the held-out test set (`n = 7,934`), with paired normal 95% confidence intervals.

| Stratum | n | PIMC points | PIMC strict wins (pp) | Heuristic points | Heuristic strict wins (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Overall | 7,934 | +0.432 [+0.219, +0.645] | +1.160 [+0.416, +1.904] | +1.280 [+1.109, +1.451] | +2.634 [+1.980, +3.289] |
| 3rd to play | 5,064 | −0.180 [−0.448, +0.087] | −0.237 [−1.145, +0.671] | +0.542 [+0.323, +0.762] | +1.284 [+0.453, +2.114] |
| 4th to play | 2,870 | +1.512 [+1.166, +1.859] | +3.624 [+2.338, +4.909] | +2.581 [+2.317, +2.846] | +5.017 [+3.962, +6.073] |
| Following led suit | 4,465 | +1.222 [+0.922, +1.521] | +2.576 [+1.542, +3.609] | +2.360 [+2.127, +2.593] | +4.726 [+3.825, +5.626] |
| Void (off-suit discard) | 3,469 | −0.585 [−0.879, −0.291] | −0.663 [−1.721, +0.395] | −0.110 [−0.354, +0.133] | −0.058 [−0.996, +0.881] |
| 3rd, 4th-seat opp void in led suit | 518 | −0.875 [−1.390, −0.359] | −0.386 [−1.993, +1.220] | −0.946 [−1.437, −0.455] | −1.544 [−3.146, +0.057] |

## Discovered rule and Pareto frontier

Continuous `CardPoints` fitting again outperformed binary `StrictWin` fitting on both card points and strict wins. The depth-3 tree has three conditions:

1. **Following the led suit.** Play your highest-point non-trump card (`FeedMax`, training delta +1.441 points).
2. **Void in the led suit, partner not secure.** Play your lowest non-trump card (`PlayLow`, training delta −1.881 points for feeding).
3. **Void in the led suit, partner secure (4th seat or no beating card remains).** Feed a 7, King, Jack, or Queen (`FeedMax`, training delta +1.611 points), but do not discard an off-suit Ace (`PlayLow`, training delta −1.278 points for discarding an Ace).

| Rule (complexity) | PIMC vs PlayLow (pts / strict wins) | PIMC vs FeedMax (pts / strict wins) | Heuristic vs PlayLow (pts / strict wins) |
| --- | ---: | ---: | ---: |
| Always PlayLow (0 splits) | +0.000 / +0.000 pp | −0.432 / −1.160 pp | +0.000 / +0.000 pp |
| Always FeedMax (folk rule) | +0.432 / +1.160 pp | +0.000 / +0.000 pp | +1.280 / +2.634 pp |
| Heuristic(current) incumbent | — | — | +1.108 / +2.042 pp |
| Depth-1 (`must_follow_suit`) | +0.687 / +1.449 pp | +0.256 / +0.290 pp | — |
| Depth-2 (`follow OR secure`) | +0.934 / +2.004 pp | +0.502 / +0.844 pp | +1.625 / +3.315 pp |
| Depth-3 (`+ keep off-suit Ace`) | +1.014 / +2.042 pp | +0.582 / +0.882 pp | +1.660 / +3.264 pp |

Both Depth-2 and Depth-3 beat the folk rule (`Always FeedMax`) by more than +0.50 points and +0.84 percentage points in strict wins on held-out PIMC-16 deals, and also beat `Heuristic(current)` on the same states.

## Repeated full-game validation against Heuristic(current)

Applying the discovered rules to both teammates across 50,000 paired deals (100,000 full hands) against unmodified `Heuristic(current)`:

| Rule (both teammates) | Changed actions | Points delta | Strict-win delta (pp) | Net match points |
| --- | ---: | ---: | ---: | ---: |
| Depth-2 (`follow OR secure -> FeedMax, else PlayLow`) | 93,672 | +1.709 [+1.673, +1.745] | +3.103 [+2.955, +3.251] | +0.087 [+0.084, +0.090] |
| Depth-3b (`+ off-suit Ace -> FeedNonMasterMax`) | 88,562 | +1.673 [+1.638, +1.708] | +3.040 [+2.897, +3.183] | +0.085 [+0.082, +0.088] |
| Depth-3 (`+ off-suit Ace -> PlayLow`) | 92,623 | +1.545 [+1.510, +1.581] | +2.808 [+2.663, +2.953] | +0.078 [+0.075, +0.081] |

Why the gain is large (+3.103 pp, over 17 times the late-game trump rule's +0.177 pp): `select_card_heuristic` in `code/src/sueca_solver/src/heuristic.rs` avoided feeding master cards when following suit (`select_smear_card`) and dumped low cards in third seat whenever it could not overtake an insecure partner, even when holding a 7 or King in the led suit. Depth-2 fixes both behaviors across both PIMC and heuristic play; Depth-3's off-suit Ace preservation adds another +0.080 points under PIMC-16 where later play cashes the saved Ace.
