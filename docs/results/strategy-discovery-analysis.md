# Sueca strategy discovery

Deal-disjoint split with 18,000 train, 6,000 validation, and 6,000 test deals (seed 42).

## Traditional wisdom on held-out deals

Deltas are action A minus action B. The last column for W1–W9 is the percentage of applicable states where action A strictly improves win probability. Brackets show 95% normal intervals clustered by deal. An interval needs at least two deals.
For W7, negative deltas favor discarding, including in the Rule 17 subgroup.
The boss and guarded Seven subgroups can overlap.

### W1 — Cash an Ace on lead

| Subgroup | N | Deals | Δ pts | Δ win (pp) | Δ MP | Win improves (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Overall | 3,422 | 2,762 | -0.3238 [-0.4121, -0.2355] | -0.9147 [-1.1146, -0.7149] | -0.0251 [-0.0303, -0.0199] | 37.7849 [36.1284, 39.4414] |
| Trick 0 | 693 | 693 | -0.7722 [-0.8902, -0.6542] | -1.4331 [-1.6370, -1.2293] | -0.0307 [-0.0363, -0.0251] | 31.8903 [28.4179, 35.3628] |
| Trick 1–2 | 1,199 | 1,145 | -0.2887 [-0.3834, -0.1940] | -0.8444 [-1.0206, -0.6683] | -0.0249 [-0.0298, -0.0201] | 39.6997 [36.9306, 42.4689] |
| Trick 3–4 | 850 | 815 | -0.2780 [-0.4479, -0.1081] | -1.2534 [-1.6593, -0.8475] | -0.0357 [-0.0453, -0.0261] | 42.4706 [39.0864, 45.8547] |
| Trick 5–8 | 680 | 639 | 0.0142 [-0.3059, 0.3343] | -0.0869 [-0.8420, 0.6681] | -0.0065 [-0.0269, 0.0139] | 34.5588 [30.9499, 38.1677] |
| Opponent known void 0 | 3,315 | 2,691 | -0.1907 [-0.2728, -0.1086] | -0.7119 [-0.8999, -0.5239] | -0.0192 [-0.0242, -0.0142] | 38.5822 [36.8917, 40.2727] |
| Opponent known void 1 | 107 | 102 | -4.4465 [-5.3823, -3.5107] | -7.1978 [-9.4225, -4.9730] | -0.2088 [-0.2618, -0.1558] | 13.0841 [6.6178, 19.5505] |
| Unseen cards in Ace suit ≤3 | 370 | 345 | -0.3770 [-0.9208, 0.1668] | -0.7937 [-2.0887, 0.5013] | -0.0136 [-0.0488, 0.0217] | 30.0000 [25.2149, 34.7851] |
| Unseen cards in Ace suit 4–6 | 1,618 | 1,450 | 0.0330 [-0.0807, 0.1468] | -0.1936 [-0.4291, 0.0418] | -0.0076 [-0.0137, -0.0015] | 47.6514 [45.1913, 50.1115] |
| Unseen cards in Ace suit ≥7 | 1,434 | 1,310 | -0.7127 [-0.8001, -0.6252] | -1.7596 [-1.9473, -1.5718] | -0.0478 [-0.0525, -0.0432] | 28.6611 [26.3161, 31.0060] |

### W2 — Lead trumps when holding trump majority

| Subgroup | N | Deals | Δ pts | Δ win (pp) | Δ MP | Win improves (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Overall | 8,091 | 4,820 | -1.0533 [-1.1128, -0.9938] | -2.1673 [-2.3149, -2.0198] | -0.0522 [-0.0558, -0.0487] | 24.1503 [23.1999, 25.1007] |
| Own trumps 1 | 3,237 | 2,600 | -1.7595 [-1.8666, -1.6523] | -3.1659 [-3.4508, -2.8810] | -0.0862 [-0.0929, -0.0795] | 15.6627 [14.4106, 16.9147] |
| Own trumps 2 | 2,769 | 2,278 | -1.1992 [-1.2851, -1.1133] | -2.5086 [-2.7295, -2.2878] | -0.0625 [-0.0677, -0.0572] | 21.1268 [19.5744, 22.6791] |
| Own trumps 3 | 1,450 | 1,311 | -0.0699 [-0.1710, 0.0312] | -0.7191 [-0.9487, -0.4894] | -0.0047 [-0.0105, 0.0012] | 34.2069 [31.7352, 36.6786] |
| Own trumps 4+ | 635 | 614 | 0.9373 [0.7887, 1.0858] | 1.1040 [0.7670, 1.4410] | 0.0569 [0.0489, 0.0650] | 57.6378 [53.7600, 61.5156] |
| Trump majority 0 | 7,283 | 4,474 | -1.1248 [-1.1841, -1.0655] | -2.3502 [-2.5035, -2.1969] | -0.0564 [-0.0600, -0.0527] | 24.0011 [23.0048, 24.9973] |
| Trump majority 1 | 808 | 692 | -0.4087 [-0.6657, -0.1516] | -0.5196 [-1.0234, -0.0159] | -0.0151 [-0.0293, -0.0008] | 25.4950 [22.3994, 28.5907] |
| Has trump Ace 0 | 6,297 | 4,180 | -1.2388 [-1.3040, -1.1736] | -2.2394 [-2.4055, -2.0733] | -0.0583 [-0.0623, -0.0544] | 24.6943 [23.6134, 25.7752] |
| Has trump Ace 1 | 1,794 | 1,581 | -0.4021 [-0.5409, -0.2633] | -1.9144 [-2.2420, -1.5869] | -0.0308 [-0.0389, -0.0227] | 22.2408 [20.2887, 24.1929] |
| Trick 0 | 1,170 | 1,170 | -1.0461 [-1.1389, -0.9533] | -1.7857 [-1.9451, -1.6264] | -0.0516 [-0.0562, -0.0470] | 25.3846 [22.8897, 27.8795] |
| Trick 1–2 | 2,213 | 2,016 | -1.2681 [-1.3506, -1.1856] | -2.9246 [-3.0762, -2.7730] | -0.0620 [-0.0663, -0.0577] | 18.9336 [17.3117, 20.5555] |
| Trick 3–4 | 1,976 | 1,826 | -1.2416 [-1.3514, -1.1318] | -2.7608 [-2.9996, -2.5220] | -0.0630 [-0.0692, -0.0568] | 25.8097 [23.8641, 27.7553] |
| Trick 5–8 | 2,732 | 2,322 | -0.7462 [-0.8821, -0.6102] | -1.2882 [-1.6656, -0.9107] | -0.0368 [-0.0456, -0.0281] | 26.6471 [24.9587, 28.3356] |

### W3 — Lead a Seven (bisca)

| Subgroup | N | Deals | Δ pts | Δ win (pp) | Δ MP | Win improves (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Overall | 4,352 | 3,244 | -2.1527 [-2.2450, -2.0604] | -3.9559 [-4.1843, -3.7276] | -0.1190 [-0.1244, -0.1135] | 15.3952 [14.3258, 16.4646] |
| Boss Seven | 2,346 | 1,940 | -0.6419 [-0.7619, -0.5219] | -1.4160 [-1.7577, -1.0742] | -0.0447 [-0.0525, -0.0368] | 25.4902 [23.7253, 27.2551] |
| Guarded Seven | 692 | 634 | -0.9092 [-0.9866, -0.8318] | -1.7897 [-1.9378, -1.6415] | -0.0574 [-0.0618, -0.0530] | 9.6821 [7.4990, 11.8652] |
| Naked unguarded Seven | 2,006 | 1,732 | -3.9195 [-4.0175, -3.8215] | -6.9264 [-7.1614, -6.6914] | -0.2058 [-0.2114, -0.2003] | 3.5892 [2.7710, 4.4075] |

### W4 — Create a void with a singleton low lead

| Subgroup | N | Deals | Δ pts | Δ win (pp) | Δ MP | Win improves (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Overall | 2,127 | 1,790 | 0.8403 [0.7485, 0.9320] | 1.2917 [1.0851, 1.4983] | 0.0393 [0.0341, 0.0445] | 63.3756 [61.3110, 65.4403] |
| Own trumps 0 | 512 | 484 | 0.3196 [0.1009, 0.5383] | 0.3491 [-0.2587, 0.9569] | 0.0129 [-0.0002, 0.0259] | 44.9219 [40.5320, 49.3118] |
| Own trumps 1–2 | 1,089 | 977 | 0.8595 [0.7333, 0.9858] | 1.3761 [1.1228, 1.6295] | 0.0401 [0.0328, 0.0474] | 64.4628 [61.5779, 67.3477] |
| Own trumps 3+ | 526 | 500 | 1.3071 [1.1703, 1.4440] | 2.0343 [1.7696, 2.2990] | 0.0634 [0.0563, 0.0706] | 79.0875 [75.5930, 82.5819] |
| Trick 0 | 295 | 295 | 1.5823 [1.4048, 1.7598] | 2.4016 [2.0833, 2.7199] | 0.0724 [0.0633, 0.0816] | 85.4237 [81.3901, 89.4573] |
| Trick 1–2 | 626 | 598 | 1.1584 [1.0257, 1.2910] | 1.9222 [1.6600, 2.1844] | 0.0562 [0.0492, 0.0631] | 76.9968 [73.6714, 80.3222] |
| Trick 3–4 | 643 | 618 | 0.6867 [0.5229, 0.8505] | 1.1360 [0.7811, 1.4908] | 0.0341 [0.0251, 0.0431] | 58.6314 [54.7871, 62.4757] |
| Trick 5–8 | 563 | 544 | 0.2732 [0.0573, 0.4891] | 0.1870 [-0.3522, 0.7261] | 0.0093 [-0.0041, 0.0226] | 42.0959 [37.9604, 46.2314] |

### W5 — Lead into partner's known void

| Subgroup | N | Deals | Δ pts | Δ win (pp) | Δ MP | Win improves (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Overall | 1,491 | 1,308 | 0.3193 [0.1621, 0.4766] | -0.0296 [-0.4776, 0.4184] | 0.0036 [-0.0072, 0.0145] | 34.6076 [32.1613, 37.0539] |
| No outstanding trumps | 107 | 104 | 0.8778 [0.0372, 1.7184] | 1.7453 [-0.7272, 4.2177] | 0.0194 [-0.0424, 0.0813] | 19.6262 [12.1893, 27.0631] |
| Outstanding trumps | 1,384 | 1,220 | 0.2762 [0.1194, 0.4329] | -0.1668 [-0.6082, 0.2745] | 0.0024 [-0.0083, 0.0131] | 35.7659 [33.2142, 38.3176] |
| Trick 0 | 0 | 0 | — | — | — | — |
| Trick 1–2 | 116 | 116 | 0.0702 [-0.3174, 0.4577] | -0.3806 [-1.1139, 0.3527] | -0.0019 [-0.0216, 0.0178] | 37.9310 [29.0627, 46.7994] |
| Trick 3–4 | 339 | 332 | 0.0777 [-0.1810, 0.3363] | -0.4661 [-0.9353, 0.0030] | -0.0050 [-0.0197, 0.0096] | 46.6077 [41.2190, 51.9963] |
| Trick 5–8 | 1,036 | 958 | 0.4263 [0.2231, 0.6295] | 0.1525 [-0.4678, 0.7728] | 0.0071 [-0.0075, 0.0217] | 30.3089 [27.4708, 33.1469] |

### W6 — Feed partner your highest-value card

| Subgroup | N | Deals | Δ pts | Δ win (pp) | Δ MP | Win improves (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Overall | 3,862 | 3,015 | 0.6388 [0.5330, 0.7446] | 1.0069 [0.7360, 1.2777] | 0.0288 [0.0225, 0.0351] | 53.4179 [51.8319, 55.0039] |
| Fourth seat | 1,157 | 1,056 | 1.5606 [1.4277, 1.6936] | 2.1480 [1.7190, 2.5770] | 0.0735 [0.0641, 0.0828] | 61.9706 [59.1676, 64.7736] |
| Third seat | 2,705 | 2,280 | 0.2446 [0.1081, 0.3810] | 0.5188 [0.1826, 0.8549] | 0.0097 [0.0017, 0.0177] | 49.7597 [47.8600, 51.6594] |
| Third seat / Partner winning with boss card 0 | 1,075 | 1,000 | -0.2686 [-0.5459, 0.0087] | -0.6444 [-1.2285, -0.0604] | -0.0160 [-0.0309, -0.0011] | 38.8837 [35.9549, 41.8126] |
| Third seat / Partner winning with boss card 1 | 1,630 | 1,481 | 0.5830 [0.4523, 0.7137] | 1.2859 [0.8820, 1.6899] | 0.0266 [0.0177, 0.0356] | 56.9325 [54.5020, 59.3631] |
| Third seat / Partner winning with trump 0 | 2,229 | 1,957 | 0.5659 [0.4201, 0.7116] | 1.1226 [0.7558, 1.4895] | 0.0281 [0.0195, 0.0367] | 54.2396 [52.1391, 56.3401] |
| Third seat / Partner winning with trump 1 | 476 | 451 | -1.2600 [-1.6020, -0.9180] | -2.3091 [-3.1234, -1.4947] | -0.0764 [-0.0964, -0.0563] | 28.7815 [24.7074, 32.8557] |
| Third seat / Fourth-seat opponent known void 0 | 2,486 | 2,124 | 0.2819 [0.1374, 0.4263] | 0.5689 [0.2113, 0.9266] | 0.0114 [0.0029, 0.0199] | 52.0917 [50.1102, 54.0733] |
| Third seat / Fourth-seat opponent known void 1 | 219 | 209 | -0.1789 [-0.5561, 0.1983] | -0.0508 [-0.9226, 0.8211] | -0.0094 [-0.0306, 0.0117] | 23.2877 [17.5893, 28.9860] |
| Third seat / Feed Ace | 566 | 529 | -0.6487 [-1.1510, -0.1464] | -1.4931 [-2.5069, -0.4794] | -0.0431 [-0.0697, -0.0164] | 47.5265 [43.3274, 51.7256] |
| Third seat / Feed Seven | 658 | 628 | 0.7410 [0.4526, 1.0294] | 1.5913 [0.8180, 2.3646] | 0.0324 [0.0145, 0.0502] | 57.4468 [53.6439, 61.2497] |
| Third seat / Feed K/J/Q | 1,481 | 1,342 | 0.3654 [0.2757, 0.4551] | 0.8111 [0.4857, 1.1366] | 0.0198 [0.0130, 0.0266] | 47.1978 [44.6494, 49.7463] |

### W7 — Trump versus discard and preserve the last trump

| Subgroup | N | Deals | Δ pts | Δ win (pp) | Δ MP | Win improves (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Overall | 2,993 | 2,417 | 4.0998 [3.8789, 4.3206] | 6.4318 [5.8283, 7.0352] | 0.1901 [0.1764, 0.2038] | 57.9686 [56.2231, 59.7141] |
| Trick position 1 | 1,413 | 1,290 | 2.3379 [2.0525, 2.6233] | 4.2618 [3.4742, 5.0493] | 0.1132 [0.0953, 0.1311] | 52.0878 [49.4726, 54.7029] |
| Trick position 2 | 661 | 625 | 4.6959 [4.2646, 5.1272] | 5.8960 [4.8515, 6.9404] | 0.2108 [0.1859, 0.2358] | 60.6657 [56.9917, 64.3396] |
| Trick position 3 | 919 | 863 | 6.3799 [5.9225, 6.8373] | 10.1536 [8.8145, 11.4926] | 0.2934 [0.2640, 0.3229] | 65.0707 [61.9987, 68.1427] |
| Trick points 0 | 790 | 739 | -0.7549 [-1.0361, -0.4738] | -1.7838 [-2.6408, -0.9269] | -0.0581 [-0.0773, -0.0388] | 31.0127 [27.7794, 34.2459] |
| Trick points 2–4 | 928 | 859 | 1.5589 [1.2934, 1.8244] | 2.2481 [1.4628, 3.0335] | 0.0759 [0.0577, 0.0942] | 48.1681 [44.9522, 51.3840] |
| Trick points ≥10 | 1,055 | 1,000 | 10.0350 [9.7389, 10.3311] | 16.5251 [15.3972, 17.6530] | 0.4808 [0.4590, 0.5026] | 85.9716 [83.8746, 88.0685] |
| Own trump is last 0 | 2,017 | 1,724 | 4.4713 [4.1986, 4.7440] | 7.0967 [6.4166, 7.7768] | 0.2102 [0.1947, 0.2257] | 64.5513 [62.5074, 66.5952] |
| Own trump is last 1 | 976 | 895 | 3.3319 [2.9476, 3.7162] | 5.0575 [3.8715, 6.2436] | 0.1485 [0.1216, 0.1755] | 44.3648 [41.2000, 47.5296] |
| Ruffing | 2,644 | 2,234 | 4.1904 [3.9544, 4.4265] | 6.7403 [6.1000, 7.3805] | 0.1962 [0.1816, 0.2107] | 59.1150 [57.2597, 60.9703] |
| Overtrumping | 349 | 334 | 3.4129 [2.7672, 4.0586] | 4.0947 [2.2579, 5.9314] | 0.1441 [0.1022, 0.1859] | 49.2837 [44.0451, 54.5222] |
| Rule 17 / last trump, trick points <5, trick number <6 | 187 | 184 | 0.7426 [0.1621, 1.3232] | 0.4923 [-0.7208, 1.7055] | 0.0190 [-0.0120, 0.0499] | 54.0107 [46.8086, 61.2128] |

### W8 — Overtake partner versus duck

| Subgroup | N | Deals | Δ pts | Δ win (pp) | Δ MP | Win improves (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Overall | 1,039 | 977 | 0.9837 [0.7536, 1.2139] | 0.9872 [0.4992, 1.4751] | 0.0464 [0.0342, 0.0587] | 47.9307 [44.8872, 50.9742] |
| Trick position 2 | 650 | 620 | 1.4608 [1.1627, 1.7589] | 1.6847 [1.0549, 2.3145] | 0.0666 [0.0510, 0.0823] | 50.0000 [46.1294, 53.8706] |
| Trick position 3 | 389 | 380 | 0.1866 [-0.1515, 0.5248] | -0.1784 [-0.9353, 0.5784] | 0.0127 [-0.0064, 0.0318] | 44.4730 [39.5396, 49.4064] |
| Current winner is boss 0 | 875 | 833 | 0.9796 [0.7324, 1.2267] | 0.7578 [0.2687, 1.2468] | 0.0432 [0.0305, 0.0559] | 49.6000 [46.2928, 52.9072] |
| Current winner is boss 1 | 164 | 163 | 1.0061 [0.4173, 1.5948] | 2.2109 [0.5574, 3.8645] | 0.0636 [0.0256, 0.1016] | 39.0244 [31.5063, 46.5424] |
| Win card points ≥10 | 775 | 742 | 1.2305 [0.9447, 1.5162] | 1.3656 [0.7797, 1.9514] | 0.0615 [0.0467, 0.0763] | 50.9677 [47.4317, 54.5037] |
| Win card points <10 | 264 | 260 | 0.2595 [-0.0597, 0.5787] | -0.1237 [-0.9719, 0.7245] | 0.0023 [-0.0177, 0.0223] | 39.0152 [33.0992, 44.9311] |

### W9 — Beat winning opponent versus duck

| Subgroup | N | Deals | Δ pts | Δ win (pp) | Δ MP | Win improves (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Overall | 3,009 | 2,432 | 2.3950 [2.2374, 2.5526] | 3.5794 [3.2184, 3.9404] | 0.1193 [0.1104, 0.1283] | 63.2104 [61.5108, 64.9100] |
| Trick position 1 | 1,466 | 1,330 | 0.3527 [0.2235, 0.4819] | 0.3327 [0.0290, 0.6364] | 0.0175 [0.0096, 0.0254] | 51.8417 [49.2832, 54.4003] |
| Trick position 2 | 806 | 767 | 3.5383 [3.2344, 3.8422] | 5.8210 [5.0599, 6.5821] | 0.1796 [0.1619, 0.1974] | 73.0769 [70.0287, 76.1252] |
| Trick position 3 | 737 | 692 | 5.2070 [4.8197, 5.5944] | 7.5862 [6.6534, 8.5189] | 0.2559 [0.2332, 0.2787] | 75.0339 [71.9153, 78.1525] |
| Trick points 0 | 1,250 | 1,148 | 0.2302 [0.1077, 0.3526] | 0.4546 [0.1179, 0.7912] | 0.0131 [0.0055, 0.0207] | 53.2800 [50.5410, 56.0190] |
| Trick points 2–4 | 1,330 | 1,218 | 2.2320 [2.0424, 2.4216] | 3.0193 [2.5562, 3.4824] | 0.1108 [0.0991, 0.1225] | 64.6617 [62.1140, 67.2093] |
| Trick points ≥10 | 192 | 190 | 12.3025 [11.6938, 12.9112] | 20.0883 [17.5865, 22.5900] | 0.6080 [0.5639, 0.6522] | 91.6667 [87.7431, 95.5902] |
| Win card is Seven 0 | 2,440 | 2,060 | 2.1528 [1.9842, 2.3214] | 3.2325 [2.8487, 3.6164] | 0.1054 [0.0960, 0.1148] | 63.1967 [61.3007, 65.0928] |
| Win card is Seven 1 | 569 | 552 | 3.4334 [3.0218, 3.8450] | 5.0670 [4.1266, 6.0073] | 0.1790 [0.1542, 0.2039] | 63.2689 [59.3378, 67.2000] |
| Win card is Ace 0 | 2,088 | 1,804 | 1.6245 [1.4752, 1.7738] | 2.4291 [2.0910, 2.7672] | 0.0833 [0.0744, 0.0922] | 62.0211 [59.9589, 64.0833] |
| Win card is Ace 1 | 921 | 868 | 4.1417 [3.7736, 4.5098] | 6.1873 [5.3221, 7.0524] | 0.2011 [0.1806, 0.2216] | 65.9066 [62.8400, 68.9732] |
| Later opponent known void 0 | 2,918 | 2,369 | 2.4640 [2.3037, 2.6243] | 3.6700 [3.3031, 4.0369] | 0.1226 [0.1134, 0.1317] | 63.9822 [62.2636, 65.7008] |
| Later opponent known void 1 | 91 | 91 | 0.1817 [-0.5630, 0.9264] | 0.6750 [-1.2598, 2.6098] | 0.0165 [-0.0237, 0.0567] | 38.4615 [28.4103, 48.5128] |

### W10 — Objective divergence

| Subgroup | N | Deals | Pts/win disagree (%) | Pts/MP disagree (%) | Win/MP disagree (%) | Win regret of pts choice (pp) | MP regret of pts choice | Pts regret of win choice |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Overall | 36,000 | 6,000 | 22.6667 [22.2292, 23.1042] | 18.7722 [18.3621, 19.1824] | 19.4139 [18.9928, 19.8350] | 0.2769 [0.2625, 0.2913] | 0.0058 [0.0055, 0.0061] | 0.1767 [0.1700, 0.1834] |
| Trick 0 | 4,141 | 3,333 | 21.7097 [20.4544, 22.9650] | 17.1939 [16.0404, 18.3474] | 16.3729 [15.2508, 17.4949] | 0.1253 [0.1140, 0.1367] | 0.0021 [0.0019, 0.0023] | 0.0874 [0.0784, 0.0963] |
| Trick 1 | 4,129 | 3,303 | 23.2260 [21.9311, 24.5208] | 17.6314 [16.4630, 18.7998] | 18.3580 [17.1735, 19.5425] | 0.1554 [0.1411, 0.1697] | 0.0023 [0.0021, 0.0026] | 0.1001 [0.0905, 0.1096] |
| Trick 2 | 4,091 | 3,248 | 24.9572 [23.6126, 26.3019] | 18.7485 [17.5526, 19.9443] | 20.6551 [19.3780, 21.9322] | 0.1813 [0.1643, 0.1983] | 0.0031 [0.0028, 0.0034] | 0.1381 [0.1240, 0.1522] |
| Trick 3 | 3,979 | 3,187 | 27.7457 [26.3619, 29.1294] | 19.3265 [18.0961, 20.5568] | 21.8397 [20.5518, 23.1275] | 0.2516 [0.2277, 0.2754] | 0.0040 [0.0036, 0.0044] | 0.1794 [0.1622, 0.1967] |
| Trick 4 | 3,965 | 3,199 | 30.3405 [28.9031, 31.7778] | 21.8916 [20.6009, 23.1822] | 25.9773 [24.5909, 27.3637] | 0.2995 [0.2698, 0.3291] | 0.0054 [0.0049, 0.0060] | 0.2421 [0.2197, 0.2645] |
| Trick 5 | 3,864 | 3,127 | 32.3499 [30.8663, 33.8335] | 26.0870 [24.7064, 27.4675] | 29.2184 [27.7834, 30.6534] | 0.3755 [0.3305, 0.4205] | 0.0077 [0.0070, 0.0084] | 0.3223 [0.2928, 0.3518] |
| Trick 6 | 3,873 | 3,135 | 33.3592 [31.8757, 34.8426] | 30.7514 [29.2992, 32.2035] | 32.4555 [30.9712, 33.9397] | 0.5056 [0.4519, 0.5593] | 0.0117 [0.0107, 0.0127] | 0.4010 [0.3663, 0.4357] |
| Trick 7 | 3,972 | 3,160 | 9.2649 [8.3380, 10.1917] | 14.7281 [13.6196, 15.8366] | 8.6858 [7.8152, 9.5564] | 0.4830 [0.4012, 0.5647] | 0.0124 [0.0108, 0.0141] | 0.1181 [0.0992, 0.1370] |
| Trick 8 | 3,986 | 3,190 | 1.6056 [1.2159, 1.9954] | 3.2614 [2.7144, 3.8085] | 1.9568 [1.5293, 2.3843] | 0.1384 [0.0915, 0.1852] | 0.0037 [0.0027, 0.0047] | 0.0199 [0.0121, 0.0276] |
| Score difference <−25 | 5,869 | 3,448 | 23.5304 [22.4424, 24.6185] | 18.2314 [17.2352, 19.2276] | 24.2631 [23.1692, 25.3570] | 0.2698 [0.2303, 0.3092] | 0.0066 [0.0058, 0.0074] | 0.2623 [0.2411, 0.2834] |
| Score difference −25 to −11 | 5,681 | 3,745 | 21.2815 [20.2067, 22.3562] | 17.2153 [16.2159, 18.2147] | 16.3880 [15.4197, 17.3562] | 0.2825 [0.2463, 0.3187] | 0.0053 [0.0046, 0.0059] | 0.1298 [0.1178, 0.1419] |
| Score difference −10 to 10 | 12,132 | 5,057 | 21.7524 [21.0099, 22.4949] | 18.2493 [17.5468, 18.9517] | 15.8919 [15.2252, 16.5585] | 0.2784 [0.2542, 0.3026] | 0.0051 [0.0047, 0.0056] | 0.1242 [0.1159, 0.1325] |
| Score difference 11 to 25 | 5,955 | 3,920 | 24.8363 [23.7119, 25.9607] | 20.1175 [19.0805, 21.1546] | 19.4291 [18.4136, 20.4445] | 0.3263 [0.2891, 0.3635] | 0.0059 [0.0053, 0.0066] | 0.1637 [0.1500, 0.1773] |
| Score difference >25 | 6,363 | 3,598 | 22.8194 [21.7866, 23.8522] | 20.3992 [19.4115, 21.3869] | 24.3439 [23.2998, 25.3879] | 0.2296 [0.2060, 0.2531] | 0.0066 [0.0060, 0.0072] | 0.2519 [0.2295, 0.2742] |

## Symbolic policies on held-out deals

The phase-aligned target is Δ pts / 120 on tricks 0–4 and Δ win probability on tricks 5–8. The pure-win target uses Δ win probability throughout. Each row is weighted by the absolute target for tree fitting. Each split minimizes the sum of its children's weighted action errors, with at least 200 training states per leaf.
Objective, points, and win regret each measure loss relative to their own per-state best action. The oracle chooses the best action for the training objective. GBDT gain captured uses the better held-out constant as its reference and is undefined when GBDT does not improve on it.

### leading_ace

A = lead an Ace. B = lead a non-Ace. Applicable states by split are 10,346 train, 3,544 validation, and 3,422 test.

Missing feature values use these training medians. trick_number = 2.0, own_score = 16.0, opp_score = 0.0, score_diff = 5.0, own_trumps = 2.0, out_trumps = 6.0, has_trump_ace = 0.0, ace_opp_known_void = 0.0, ace_suit_unseen = 6.0, trump_majority = 0.0, seven_is_boss = 0.0, seven_has_ace_guard = 0.0.

#### Phase aligned

| Policy | Rules | Objective regret | Pts regret | Win regret (pp) | GBDT gain captured (%) |
| --- | --- | --- | --- | --- | --- |
| always_a | 0 | 0.010466 | 0.9721 | 1.9442 | — |
| always_b | 0 | 0.007571 | 0.6484 | 1.0295 | — |
| oracle | — | 0.000000 | 0.1159 | 0.1823 | — |
| gbdt | — | 0.002720 | 0.2812 | 0.5270 | — |
| depth_1 | 2 | 0.004800 | 0.4343 | 0.8046 | 57.14 |
| depth_2 | 4 | 0.004166 | 0.3650 | 0.7301 | 70.20 |
| depth_3 | 8 | 0.004023 | 0.4037 | 0.7131 | 73.14 |
| depth_4 | 14 | 0.003875 | 0.3765 | 0.7099 | 76.19 |

**depth_1**

```text
IF own_trumps <= 0.5 THEN lead an Ace
IF own_trumps > 0.5 THEN lead a non-Ace
```

**depth_2**

```text
IF own_trumps <= 0.5 AND ace_suit_unseen <= 6.5 THEN lead an Ace
IF own_trumps <= 0.5 AND ace_suit_unseen > 6.5 THEN lead a non-Ace
IF own_trumps > 0.5 AND out_trumps <= 7.5 THEN lead a non-Ace
IF own_trumps > 0.5 AND out_trumps > 7.5 THEN lead an Ace
```

**depth_3**

```text
IF own_trumps <= 0.5 AND ace_suit_unseen <= 6.5 AND seven_is_boss <= 0.5 THEN lead an Ace
IF own_trumps <= 0.5 AND ace_suit_unseen <= 6.5 AND seven_is_boss > 0.5 THEN lead a non-Ace
IF own_trumps <= 0.5 AND ace_suit_unseen > 6.5 AND out_trumps <= 4.5 THEN lead a non-Ace
IF own_trumps <= 0.5 AND ace_suit_unseen > 6.5 AND out_trumps > 4.5 THEN lead an Ace
IF own_trumps > 0.5 AND out_trumps <= 7.5 AND own_score <= 46.5 THEN lead a non-Ace
IF own_trumps > 0.5 AND out_trumps <= 7.5 AND own_score > 46.5 THEN lead an Ace
IF own_trumps > 0.5 AND out_trumps > 7.5 AND ace_suit_unseen <= 7.5 THEN lead an Ace
IF own_trumps > 0.5 AND out_trumps > 7.5 AND ace_suit_unseen > 7.5 THEN lead a non-Ace
```

**depth_4**

```text
IF own_trumps <= 0.5 AND ace_suit_unseen <= 6.5 AND seven_is_boss <= 0.5 AND own_score <= 39.5 THEN lead an Ace
IF own_trumps <= 0.5 AND ace_suit_unseen <= 6.5 AND seven_is_boss <= 0.5 AND own_score > 39.5 THEN lead an Ace
IF own_trumps <= 0.5 AND ace_suit_unseen <= 6.5 AND seven_is_boss > 0.5 AND score_diff <= -0.5 THEN lead a non-Ace
IF own_trumps <= 0.5 AND ace_suit_unseen <= 6.5 AND seven_is_boss > 0.5 AND score_diff > -0.5 THEN lead an Ace
IF own_trumps <= 0.5 AND ace_suit_unseen > 6.5 AND out_trumps <= 4.5 THEN lead a non-Ace
IF own_trumps <= 0.5 AND ace_suit_unseen > 6.5 AND out_trumps > 4.5 THEN lead an Ace
IF own_trumps > 0.5 AND out_trumps <= 7.5 AND own_score <= 46.5 AND own_score <= 1.0 THEN lead a non-Ace
IF own_trumps > 0.5 AND out_trumps <= 7.5 AND own_score <= 46.5 AND own_score > 1.0 THEN lead a non-Ace
IF own_trumps > 0.5 AND out_trumps <= 7.5 AND own_score > 46.5 AND trump_majority <= 0.5 THEN lead an Ace
IF own_trumps > 0.5 AND out_trumps <= 7.5 AND own_score > 46.5 AND trump_majority > 0.5 THEN lead a non-Ace
IF own_trumps > 0.5 AND out_trumps > 7.5 AND ace_suit_unseen <= 7.5 AND trick_number <= 2.5 THEN lead an Ace
IF own_trumps > 0.5 AND out_trumps > 7.5 AND ace_suit_unseen <= 7.5 AND trick_number > 2.5 THEN lead an Ace
IF own_trumps > 0.5 AND out_trumps > 7.5 AND ace_suit_unseen > 7.5 AND own_score <= 12.5 THEN lead a non-Ace
IF own_trumps > 0.5 AND out_trumps > 7.5 AND ace_suit_unseen > 7.5 AND own_score > 12.5 THEN lead an Ace
```

#### Pure win

| Policy | Rules | Objective regret | Pts regret | Win regret (pp) | GBDT gain captured (%) |
| --- | --- | --- | --- | --- | --- |
| always_a | 0 | 0.019442 | 0.9721 | 1.9442 | — |
| always_b | 0 | 0.010295 | 0.6484 | 1.0295 | — |
| oracle | — | 0.000000 | 0.2189 | 0.0000 | — |
| gbdt | — | 0.004780 | 0.3385 | 0.4780 | — |
| depth_1 | 2 | 0.007891 | 0.5945 | 0.7891 | 43.59 |
| depth_2 | 4 | 0.007319 | 0.5068 | 0.7319 | 53.96 |
| depth_3 | 7 | 0.007408 | 0.5229 | 0.7408 | 52.35 |
| depth_4 | 12 | 0.007153 | 0.5173 | 0.7153 | 56.98 |

**depth_1**

```text
IF own_score <= 40.5 THEN lead a non-Ace
IF own_score > 40.5 THEN lead an Ace
```

**depth_2**

```text
IF own_score <= 40.5 AND out_trumps <= 8.5 THEN lead a non-Ace
IF own_score <= 40.5 AND out_trumps > 8.5 THEN lead an Ace
IF own_score > 40.5 AND trump_majority <= 0.5 THEN lead an Ace
IF own_score > 40.5 AND trump_majority > 0.5 THEN lead a non-Ace
```

**depth_3**

```text
IF own_score <= 40.5 AND out_trumps <= 8.5 AND score_diff <= 7.5 THEN lead a non-Ace
IF own_score <= 40.5 AND out_trumps <= 8.5 AND score_diff > 7.5 THEN lead a non-Ace
IF own_score <= 40.5 AND out_trumps > 8.5 AND ace_suit_unseen <= 6.5 THEN lead an Ace
IF own_score <= 40.5 AND out_trumps > 8.5 AND ace_suit_unseen > 6.5 THEN lead a non-Ace
IF own_score > 40.5 AND trump_majority <= 0.5 AND seven_is_boss <= 0.5 THEN lead an Ace
IF own_score > 40.5 AND trump_majority <= 0.5 AND seven_is_boss > 0.5 THEN lead a non-Ace
IF own_score > 40.5 AND trump_majority > 0.5 THEN lead a non-Ace
```

**depth_4**

```text
IF own_score <= 40.5 AND out_trumps <= 8.5 AND score_diff <= 7.5 AND own_trumps <= 3.5 THEN lead a non-Ace
IF own_score <= 40.5 AND out_trumps <= 8.5 AND score_diff <= 7.5 AND own_trumps > 3.5 THEN lead a non-Ace
IF own_score <= 40.5 AND out_trumps <= 8.5 AND score_diff > 7.5 AND seven_has_ace_guard <= 0.5 THEN lead a non-Ace
IF own_score <= 40.5 AND out_trumps <= 8.5 AND score_diff > 7.5 AND seven_has_ace_guard > 0.5 THEN lead an Ace
IF own_score <= 40.5 AND out_trumps > 8.5 AND ace_suit_unseen <= 6.5 AND own_score <= 3.5 THEN lead an Ace
IF own_score <= 40.5 AND out_trumps > 8.5 AND ace_suit_unseen <= 6.5 AND own_score > 3.5 THEN lead an Ace
IF own_score <= 40.5 AND out_trumps > 8.5 AND ace_suit_unseen > 6.5 AND own_score <= 10.5 THEN lead a non-Ace
IF own_score <= 40.5 AND out_trumps > 8.5 AND ace_suit_unseen > 6.5 AND own_score > 10.5 THEN lead a non-Ace
IF own_score > 40.5 AND trump_majority <= 0.5 AND seven_is_boss <= 0.5 AND ace_suit_unseen <= 6.5 THEN lead an Ace
IF own_score > 40.5 AND trump_majority <= 0.5 AND seven_is_boss <= 0.5 AND ace_suit_unseen > 6.5 THEN lead an Ace
IF own_score > 40.5 AND trump_majority <= 0.5 AND seven_is_boss > 0.5 THEN lead a non-Ace
IF own_score > 40.5 AND trump_majority > 0.5 THEN lead a non-Ace
```

### leading_trump

A = lead trump. B = lead non-trump. Applicable states by split are 24,119 train, 8,068 validation, and 8,091 test.

Missing feature values use these training medians. trick_number = 3.0, own_score = 24.0, opp_score = 11.0, score_diff = 10.0, own_trumps = 2.0, out_trumps = 5.0, has_trump_ace = 0.0, ace_opp_known_void = 0.0, ace_suit_unseen = 0.0, trump_majority = 0.0, seven_is_boss = 0.0, seven_has_ace_guard = 0.0.

#### Phase aligned

| Policy | Rules | Objective regret | Pts regret | Win regret (pp) | GBDT gain captured (%) |
| --- | --- | --- | --- | --- | --- |
| always_a | 0 | 0.018230 | 1.5435 | 3.0169 | — |
| always_b | 0 | 0.007203 | 0.4902 | 0.8495 | — |
| oracle | — | 0.000000 | 0.1525 | 0.1041 | — |
| gbdt | — | 0.003517 | 0.3212 | 0.4669 | — |
| depth_1 | 2 | 0.005759 | 0.5008 | 0.6941 | 39.16 |
| depth_2 | 4 | 0.005046 | 0.4186 | 0.6272 | 58.51 |
| depth_3 | 8 | 0.004973 | 0.4060 | 0.6055 | 60.48 |
| depth_4 | 15 | 0.004975 | 0.4119 | 0.6056 | 60.44 |

**depth_1**

```text
IF score_diff <= -16.5 THEN lead trump
IF score_diff > -16.5 THEN lead non-trump
```

**depth_2**

```text
IF score_diff <= -16.5 AND opp_score <= 42.5 THEN lead non-trump
IF score_diff <= -16.5 AND opp_score > 42.5 THEN lead trump
IF score_diff > -16.5 AND own_trumps <= 3.5 THEN lead non-trump
IF score_diff > -16.5 AND own_trumps > 3.5 THEN lead trump
```

**depth_3**

```text
IF score_diff <= -16.5 AND opp_score <= 42.5 AND own_trumps <= 2.5 THEN lead non-trump
IF score_diff <= -16.5 AND opp_score <= 42.5 AND own_trumps > 2.5 THEN lead trump
IF score_diff <= -16.5 AND opp_score > 42.5 AND opp_score <= 59.5 THEN lead trump
IF score_diff <= -16.5 AND opp_score > 42.5 AND opp_score > 59.5 THEN lead non-trump
IF score_diff > -16.5 AND own_trumps <= 3.5 AND own_score <= 64.5 THEN lead non-trump
IF score_diff > -16.5 AND own_trumps <= 3.5 AND own_score > 64.5 THEN lead non-trump
IF score_diff > -16.5 AND own_trumps > 3.5 AND score_diff <= 16.5 THEN lead trump
IF score_diff > -16.5 AND own_trumps > 3.5 AND score_diff > 16.5 THEN lead trump
```

**depth_4**

```text
IF score_diff <= -16.5 AND opp_score <= 42.5 AND own_trumps <= 2.5 AND own_trumps <= 1.5 THEN lead non-trump
IF score_diff <= -16.5 AND opp_score <= 42.5 AND own_trumps <= 2.5 AND own_trumps > 1.5 THEN lead non-trump
IF score_diff <= -16.5 AND opp_score <= 42.5 AND own_trumps > 2.5 THEN lead trump
IF score_diff <= -16.5 AND opp_score > 42.5 AND opp_score <= 59.5 AND has_trump_ace <= 0.5 THEN lead trump
IF score_diff <= -16.5 AND opp_score > 42.5 AND opp_score <= 59.5 AND has_trump_ace > 0.5 THEN lead trump
IF score_diff <= -16.5 AND opp_score > 42.5 AND opp_score > 59.5 AND score_diff <= -46.5 THEN lead non-trump
IF score_diff <= -16.5 AND opp_score > 42.5 AND opp_score > 59.5 AND score_diff > -46.5 THEN lead trump
IF score_diff > -16.5 AND own_trumps <= 3.5 AND own_score <= 64.5 AND own_score <= 60.5 THEN lead non-trump
IF score_diff > -16.5 AND own_trumps <= 3.5 AND own_score <= 64.5 AND own_score > 60.5 THEN lead non-trump
IF score_diff > -16.5 AND own_trumps <= 3.5 AND own_score > 64.5 AND out_trumps <= 1.5 THEN lead non-trump
IF score_diff > -16.5 AND own_trumps <= 3.5 AND own_score > 64.5 AND out_trumps > 1.5 THEN lead non-trump
IF score_diff > -16.5 AND own_trumps > 3.5 AND score_diff <= 16.5 AND score_diff <= 9.5 THEN lead trump
IF score_diff > -16.5 AND own_trumps > 3.5 AND score_diff <= 16.5 AND score_diff > 9.5 THEN lead trump
IF score_diff > -16.5 AND own_trumps > 3.5 AND score_diff > 16.5 AND own_score <= 29.5 THEN lead trump
IF score_diff > -16.5 AND own_trumps > 3.5 AND score_diff > 16.5 AND own_score > 29.5 THEN lead trump
```

#### Pure win

| Policy | Rules | Objective regret | Pts regret | Win regret (pp) | GBDT gain captured (%) |
| --- | --- | --- | --- | --- | --- |
| always_a | 0 | 0.030169 | 1.5435 | 3.0169 | — |
| always_b | 0 | 0.008495 | 0.4902 | 0.8495 | — |
| oracle | — | 0.000000 | 0.2282 | 0.0000 | — |
| gbdt | — | 0.004528 | 0.3564 | 0.4528 | — |
| depth_1 | 2 | 0.006941 | 0.5008 | 0.6941 | 39.17 |
| depth_2 | 4 | 0.006279 | 0.4236 | 0.6279 | 55.86 |
| depth_3 | 8 | 0.006276 | 0.5271 | 0.6276 | 55.95 |
| depth_4 | 14 | 0.006232 | 0.4978 | 0.6232 | 57.04 |

**depth_1**

```text
IF score_diff <= -16.5 THEN lead trump
IF score_diff > -16.5 THEN lead non-trump
```

**depth_2**

```text
IF score_diff <= -16.5 AND opp_score <= 37.5 THEN lead non-trump
IF score_diff <= -16.5 AND opp_score > 37.5 THEN lead trump
IF score_diff > -16.5 AND own_trumps <= 3.5 THEN lead non-trump
IF score_diff > -16.5 AND own_trumps > 3.5 THEN lead trump
```

**depth_3**

```text
IF score_diff <= -16.5 AND opp_score <= 37.5 AND out_trumps <= 5.5 THEN lead non-trump
IF score_diff <= -16.5 AND opp_score <= 37.5 AND out_trumps > 5.5 THEN lead trump
IF score_diff <= -16.5 AND opp_score > 37.5 AND opp_score <= 59.5 THEN lead trump
IF score_diff <= -16.5 AND opp_score > 37.5 AND opp_score > 59.5 THEN lead non-trump
IF score_diff > -16.5 AND own_trumps <= 3.5 AND own_score <= 63.5 THEN lead non-trump
IF score_diff > -16.5 AND own_trumps <= 3.5 AND own_score > 63.5 THEN lead trump
IF score_diff > -16.5 AND own_trumps > 3.5 AND has_trump_ace <= 0.5 THEN lead trump
IF score_diff > -16.5 AND own_trumps > 3.5 AND has_trump_ace > 0.5 THEN lead non-trump
```

**depth_4**

```text
IF score_diff <= -16.5 AND opp_score <= 37.5 AND out_trumps <= 5.5 THEN lead non-trump
IF score_diff <= -16.5 AND opp_score <= 37.5 AND out_trumps > 5.5 THEN lead trump
IF score_diff <= -16.5 AND opp_score > 37.5 AND opp_score <= 59.5 AND opp_score <= 51.5 THEN lead trump
IF score_diff <= -16.5 AND opp_score > 37.5 AND opp_score <= 59.5 AND opp_score > 51.5 THEN lead trump
IF score_diff <= -16.5 AND opp_score > 37.5 AND opp_score > 59.5 AND score_diff <= -46.5 THEN lead non-trump
IF score_diff <= -16.5 AND opp_score > 37.5 AND opp_score > 59.5 AND score_diff > -46.5 THEN lead trump
IF score_diff > -16.5 AND own_trumps <= 3.5 AND own_score <= 63.5 AND trick_number <= 7.5 THEN lead non-trump
IF score_diff > -16.5 AND own_trumps <= 3.5 AND own_score <= 63.5 AND trick_number > 7.5 THEN lead non-trump
IF score_diff > -16.5 AND own_trumps <= 3.5 AND own_score > 63.5 AND opp_score <= 3.5 THEN lead non-trump
IF score_diff > -16.5 AND own_trumps <= 3.5 AND own_score > 63.5 AND opp_score > 3.5 THEN lead trump
IF score_diff > -16.5 AND own_trumps > 3.5 AND has_trump_ace <= 0.5 AND score_diff <= 14.5 THEN lead trump
IF score_diff > -16.5 AND own_trumps > 3.5 AND has_trump_ace <= 0.5 AND score_diff > 14.5 THEN lead trump
IF score_diff > -16.5 AND own_trumps > 3.5 AND has_trump_ace > 0.5 AND ace_suit_unseen <= 1.5 THEN lead non-trump
IF score_diff > -16.5 AND own_trumps > 3.5 AND has_trump_ace > 0.5 AND ace_suit_unseen > 1.5 THEN lead trump
```

### feeding_high

A = feed high. B = feed low. Applicable states by split are 11,711 train, 3,907 validation, and 3,862 test.

Missing feature values use these training medians. trick_number = 4.0, trick_pos = 2.0, trick_points = 10.0, own_score = 23.0, opp_score = 17.0, score_diff = 2.0, own_trumps = 1.0, out_trumps = 4.0, partner_win_boss = 1.0, partner_win_trump = 0.0, fourth_opp_known_void_led = 0.0, high_feed_is_ace = 0.0, high_feed_is_seven = 0.0.

#### Phase aligned

| Policy | Rules | Objective regret | Pts regret | Win regret (pp) | GBDT gain captured (%) |
| --- | --- | --- | --- | --- | --- |
| always_a | 0 | 0.011013 | 0.8490 | 1.6056 | — |
| always_b | 0 | 0.017934 | 1.4878 | 2.6125 | — |
| oracle | — | 0.000000 | 0.2642 | 0.0627 | — |
| gbdt | — | 0.007293 | 0.5317 | 0.9636 | — |
| depth_1 | 2 | 0.009589 | 0.7914 | 1.3621 | 38.28 |
| depth_2 | 4 | 0.008881 | 0.6757 | 1.2354 | 57.30 |
| depth_3 | 8 | 0.008659 | 0.8015 | 1.2071 | 63.29 |
| depth_4 | 12 | 0.008773 | 0.7922 | 1.2179 | 60.21 |

**depth_1**

```text
IF high_feed_is_ace <= 0.5 THEN feed high
IF high_feed_is_ace > 0.5 THEN feed low
```

**depth_2**

```text
IF high_feed_is_ace <= 0.5 AND fourth_opp_known_void_led <= 0.5 THEN feed high
IF high_feed_is_ace <= 0.5 AND fourth_opp_known_void_led > 0.5 THEN feed low
IF high_feed_is_ace > 0.5 AND out_trumps <= 6.5 THEN feed low
IF high_feed_is_ace > 0.5 AND out_trumps > 6.5 THEN feed high
```

**depth_3**

```text
IF high_feed_is_ace <= 0.5 AND fourth_opp_known_void_led <= 0.5 AND opp_score <= 55.5 THEN feed high
IF high_feed_is_ace <= 0.5 AND fourth_opp_known_void_led <= 0.5 AND opp_score > 55.5 THEN feed low
IF high_feed_is_ace <= 0.5 AND fourth_opp_known_void_led > 0.5 AND own_score <= 41.5 THEN feed low
IF high_feed_is_ace <= 0.5 AND fourth_opp_known_void_led > 0.5 AND own_score > 41.5 THEN feed high
IF high_feed_is_ace > 0.5 AND out_trumps <= 6.5 AND own_score <= 44.5 THEN feed low
IF high_feed_is_ace > 0.5 AND out_trumps <= 6.5 AND own_score > 44.5 THEN feed high
IF high_feed_is_ace > 0.5 AND out_trumps > 6.5 AND partner_win_boss <= 0.5 THEN feed high
IF high_feed_is_ace > 0.5 AND out_trumps > 6.5 AND partner_win_boss > 0.5 THEN feed low
```

**depth_4**

```text
IF high_feed_is_ace <= 0.5 AND fourth_opp_known_void_led <= 0.5 AND opp_score <= 55.5 AND score_diff <= 50.5 THEN feed high
IF high_feed_is_ace <= 0.5 AND fourth_opp_known_void_led <= 0.5 AND opp_score <= 55.5 AND score_diff > 50.5 THEN feed low
IF high_feed_is_ace <= 0.5 AND fourth_opp_known_void_led <= 0.5 AND opp_score > 55.5 AND trick_number <= 7.5 THEN feed low
IF high_feed_is_ace <= 0.5 AND fourth_opp_known_void_led <= 0.5 AND opp_score > 55.5 AND trick_number > 7.5 THEN feed high
IF high_feed_is_ace <= 0.5 AND fourth_opp_known_void_led > 0.5 AND own_score <= 41.5 THEN feed low
IF high_feed_is_ace <= 0.5 AND fourth_opp_known_void_led > 0.5 AND own_score > 41.5 THEN feed high
IF high_feed_is_ace > 0.5 AND out_trumps <= 6.5 AND own_score <= 44.5 AND own_score <= 1.0 THEN feed low
IF high_feed_is_ace > 0.5 AND out_trumps <= 6.5 AND own_score <= 44.5 AND own_score > 1.0 THEN feed low
IF high_feed_is_ace > 0.5 AND out_trumps <= 6.5 AND own_score > 44.5 THEN feed high
IF high_feed_is_ace > 0.5 AND out_trumps > 6.5 AND partner_win_boss <= 0.5 AND trick_points <= 2.5 THEN feed high
IF high_feed_is_ace > 0.5 AND out_trumps > 6.5 AND partner_win_boss <= 0.5 AND trick_points > 2.5 THEN feed high
IF high_feed_is_ace > 0.5 AND out_trumps > 6.5 AND partner_win_boss > 0.5 THEN feed low
```

#### Pure win

| Policy | Rules | Objective regret | Pts regret | Win regret (pp) | GBDT gain captured (%) |
| --- | --- | --- | --- | --- | --- |
| always_a | 0 | 0.016056 | 0.8490 | 1.6056 | — |
| always_b | 0 | 0.026125 | 1.4878 | 2.6125 | — |
| oracle | — | 0.000000 | 0.3445 | 0.0000 | — |
| gbdt | — | 0.009145 | 0.5777 | 0.9145 | — |
| depth_1 | 2 | 0.013621 | 0.7914 | 1.3621 | 35.23 |
| depth_2 | 4 | 0.012354 | 0.6757 | 1.2354 | 53.56 |
| depth_3 | 8 | 0.012201 | 0.7220 | 1.2201 | 55.77 |
| depth_4 | 12 | 0.011405 | 0.7386 | 1.1405 | 67.30 |

**depth_1**

```text
IF high_feed_is_ace <= 0.5 THEN feed high
IF high_feed_is_ace > 0.5 THEN feed low
```

**depth_2**

```text
IF high_feed_is_ace <= 0.5 AND fourth_opp_known_void_led <= 0.5 THEN feed high
IF high_feed_is_ace <= 0.5 AND fourth_opp_known_void_led > 0.5 THEN feed low
IF high_feed_is_ace > 0.5 AND out_trumps <= 6.5 THEN feed low
IF high_feed_is_ace > 0.5 AND out_trumps > 6.5 THEN feed high
```

**depth_3**

```text
IF high_feed_is_ace <= 0.5 AND fourth_opp_known_void_led <= 0.5 AND trick_points <= 1.0 THEN feed low
IF high_feed_is_ace <= 0.5 AND fourth_opp_known_void_led <= 0.5 AND trick_points > 1.0 THEN feed high
IF high_feed_is_ace <= 0.5 AND fourth_opp_known_void_led > 0.5 AND own_score <= 41.5 THEN feed low
IF high_feed_is_ace <= 0.5 AND fourth_opp_known_void_led > 0.5 AND own_score > 41.5 THEN feed high
IF high_feed_is_ace > 0.5 AND out_trumps <= 6.5 AND own_score <= 44.5 THEN feed low
IF high_feed_is_ace > 0.5 AND out_trumps <= 6.5 AND own_score > 44.5 THEN feed high
IF high_feed_is_ace > 0.5 AND out_trumps > 6.5 AND partner_win_boss <= 0.5 THEN feed high
IF high_feed_is_ace > 0.5 AND out_trumps > 6.5 AND partner_win_boss > 0.5 THEN feed low
```

**depth_4**

```text
IF high_feed_is_ace <= 0.5 AND fourth_opp_known_void_led <= 0.5 AND trick_points <= 1.0 AND trick_pos <= 2.5 THEN feed low
IF high_feed_is_ace <= 0.5 AND fourth_opp_known_void_led <= 0.5 AND trick_points <= 1.0 AND trick_pos > 2.5 THEN feed high
IF high_feed_is_ace <= 0.5 AND fourth_opp_known_void_led <= 0.5 AND trick_points > 1.0 AND score_diff <= -44.5 THEN feed low
IF high_feed_is_ace <= 0.5 AND fourth_opp_known_void_led <= 0.5 AND trick_points > 1.0 AND score_diff > -44.5 THEN feed high
IF high_feed_is_ace <= 0.5 AND fourth_opp_known_void_led > 0.5 AND own_score <= 41.5 THEN feed low
IF high_feed_is_ace <= 0.5 AND fourth_opp_known_void_led > 0.5 AND own_score > 41.5 THEN feed high
IF high_feed_is_ace > 0.5 AND out_trumps <= 6.5 AND own_score <= 44.5 AND opp_score <= 1.0 THEN feed low
IF high_feed_is_ace > 0.5 AND out_trumps <= 6.5 AND own_score <= 44.5 AND opp_score > 1.0 THEN feed low
IF high_feed_is_ace > 0.5 AND out_trumps <= 6.5 AND own_score > 44.5 THEN feed high
IF high_feed_is_ace > 0.5 AND out_trumps > 6.5 AND partner_win_boss <= 0.5 AND trick_pos <= 2.5 THEN feed high
IF high_feed_is_ace > 0.5 AND out_trumps > 6.5 AND partner_win_boss <= 0.5 AND trick_pos > 2.5 THEN feed high
IF high_feed_is_ace > 0.5 AND out_trumps > 6.5 AND partner_win_boss > 0.5 THEN feed low
```

### trump_vs_discard

A = trump. B = discard. Applicable states by split are 9,300 train, 3,001 validation, and 2,993 test.

Missing feature values use these training medians. trick_number = 5.0, trick_pos = 2.0, trick_points = 4.0, own_score = 25.0, opp_score = 31.0, score_diff = -6.0, own_trumps = 2.0, out_trumps = 4.0, own_trump_is_last = 0.0, winning_card_is_trump = 0.0.

#### Phase aligned

| Policy | Rules | Objective regret | Pts regret | Win regret (pp) | GBDT gain captured (%) |
| --- | --- | --- | --- | --- | --- |
| always_a | 0 | 0.013073 | 0.7721 | 1.7342 | — |
| always_b | 0 | 0.061958 | 4.8718 | 8.1659 | — |
| oracle | — | 0.000000 | 0.8743 | 0.0562 | — |
| gbdt | — | 0.010135 | 0.7222 | 1.2229 | — |
| depth_1 | 2 | 0.010222 | 0.5728 | 1.2634 | 97.04 |
| depth_2 | 4 | 0.010183 | 0.5573 | 1.2595 | 98.35 |
| depth_3 | 7 | 0.010367 | 0.5792 | 1.2765 | 92.10 |
| depth_4 | 10 | 0.010843 | 0.6593 | 1.3304 | 75.90 |

**depth_1**

```text
IF trick_points <= 1.0 THEN discard
IF trick_points > 1.0 THEN trump
```

**depth_2**

```text
IF trick_points <= 1.0 AND trick_number <= 7.5 THEN discard
IF trick_points <= 1.0 AND trick_number > 7.5 THEN trump
IF trick_points > 1.0 AND own_score <= 21.5 THEN trump
IF trick_points > 1.0 AND own_score > 21.5 THEN trump
```

**depth_3**

```text
IF trick_points <= 1.0 AND trick_number <= 7.5 AND own_score <= 54.5 THEN discard
IF trick_points <= 1.0 AND trick_number <= 7.5 AND own_score > 54.5 THEN trump
IF trick_points <= 1.0 AND trick_number > 7.5 THEN trump
IF trick_points > 1.0 AND own_score <= 21.5 AND trick_number <= 0.5 THEN trump
IF trick_points > 1.0 AND own_score <= 21.5 AND trick_number > 0.5 THEN trump
IF trick_points > 1.0 AND own_score > 21.5 AND score_diff <= -21.5 THEN trump
IF trick_points > 1.0 AND own_score > 21.5 AND score_diff > -21.5 THEN trump
```

**depth_4**

```text
IF trick_points <= 1.0 AND trick_number <= 7.5 AND own_score <= 54.5 AND opp_score <= 54.5 THEN discard
IF trick_points <= 1.0 AND trick_number <= 7.5 AND own_score <= 54.5 AND opp_score > 54.5 THEN trump
IF trick_points <= 1.0 AND trick_number <= 7.5 AND own_score > 54.5 THEN trump
IF trick_points <= 1.0 AND trick_number > 7.5 THEN trump
IF trick_points > 1.0 AND own_score <= 21.5 AND trick_number <= 0.5 THEN trump
IF trick_points > 1.0 AND own_score <= 21.5 AND trick_number > 0.5 AND opp_score <= 17.5 THEN trump
IF trick_points > 1.0 AND own_score <= 21.5 AND trick_number > 0.5 AND opp_score > 17.5 THEN trump
IF trick_points > 1.0 AND own_score > 21.5 AND score_diff <= -21.5 THEN trump
IF trick_points > 1.0 AND own_score > 21.5 AND score_diff > -21.5 AND score_diff <= -13.5 THEN trump
IF trick_points > 1.0 AND own_score > 21.5 AND score_diff > -21.5 AND score_diff > -13.5 THEN trump
```

#### Pure win

| Policy | Rules | Objective regret | Pts regret | Win regret (pp) | GBDT gain captured (%) |
| --- | --- | --- | --- | --- | --- |
| always_a | 0 | 0.017342 | 0.7721 | 1.7342 | — |
| always_b | 0 | 0.081659 | 4.8718 | 8.1659 | — |
| oracle | — | 0.000000 | 0.9418 | 0.0000 | — |
| gbdt | — | 0.012143 | 0.7950 | 1.2143 | — |
| depth_1 | 2 | 0.012634 | 0.5728 | 1.2634 | 90.56 |
| depth_2 | 4 | 0.013193 | 0.6473 | 1.3193 | 79.79 |
| depth_3 | 7 | 0.013009 | 0.6108 | 1.3009 | 83.33 |
| depth_4 | 10 | 0.013009 | 0.6108 | 1.3009 | 83.33 |

**depth_1**

```text
IF trick_points <= 1.0 THEN discard
IF trick_points > 1.0 THEN trump
```

**depth_2**

```text
IF trick_points <= 1.0 AND opp_score <= 54.5 THEN discard
IF trick_points <= 1.0 AND opp_score > 54.5 THEN trump
IF trick_points > 1.0 AND score_diff <= 48.5 THEN trump
IF trick_points > 1.0 AND score_diff > 48.5 THEN trump
```

**depth_3**

```text
IF trick_points <= 1.0 AND opp_score <= 54.5 AND own_score <= 54.5 THEN discard
IF trick_points <= 1.0 AND opp_score <= 54.5 AND own_score > 54.5 THEN trump
IF trick_points <= 1.0 AND opp_score > 54.5 AND opp_score <= 61.5 THEN trump
IF trick_points <= 1.0 AND opp_score > 54.5 AND opp_score > 61.5 THEN discard
IF trick_points > 1.0 AND score_diff <= 48.5 AND out_trumps <= 6.5 THEN trump
IF trick_points > 1.0 AND score_diff <= 48.5 AND out_trumps > 6.5 THEN trump
IF trick_points > 1.0 AND score_diff > 48.5 THEN trump
```

**depth_4**

```text
IF trick_points <= 1.0 AND opp_score <= 54.5 AND own_score <= 54.5 AND trick_number <= 6.5 THEN discard
IF trick_points <= 1.0 AND opp_score <= 54.5 AND own_score <= 54.5 AND trick_number > 6.5 THEN discard
IF trick_points <= 1.0 AND opp_score <= 54.5 AND own_score > 54.5 THEN trump
IF trick_points <= 1.0 AND opp_score > 54.5 AND opp_score <= 61.5 THEN trump
IF trick_points <= 1.0 AND opp_score > 54.5 AND opp_score > 61.5 THEN discard
IF trick_points > 1.0 AND score_diff <= 48.5 AND out_trumps <= 6.5 AND score_diff <= -5.5 THEN trump
IF trick_points > 1.0 AND score_diff <= 48.5 AND out_trumps <= 6.5 AND score_diff > -5.5 THEN trump
IF trick_points > 1.0 AND score_diff <= 48.5 AND out_trumps > 6.5 AND score_diff <= 14.5 THEN trump
IF trick_points > 1.0 AND score_diff <= 48.5 AND out_trumps > 6.5 AND score_diff > 14.5 THEN trump
IF trick_points > 1.0 AND score_diff > 48.5 THEN trump
```

### following_overtake

A = overtake partner. B = duck. Applicable states by split are 3,015 train, 1,018 validation, and 1,039 test.

Missing feature values use these training medians. trick_number = 2.0, trick_pos = 2.0, trick_points = 2.0, own_score = 14.0, opp_score = 13.0, score_diff = 0.0, out_trumps = 5.0, current_winner_is_boss = 0.0, win_card_pts = 11.0, win_card_is_seven = 0.0, win_card_is_ace = 1.0, later_opp_known_void_suit = 0.0.

#### Phase aligned

| Policy | Rules | Objective regret | Pts regret | Win regret (pp) | GBDT gain captured (%) |
| --- | --- | --- | --- | --- | --- |
| always_a | 0 | 0.011069 | 0.9319 | 1.9010 | — |
| always_b | 0 | 0.020393 | 1.9157 | 2.8881 | — |
| oracle | — | 0.000000 | 0.2446 | 0.1096 | — |
| gbdt | — | 0.006735 | 0.6534 | 0.9995 | — |
| depth_1 | 2 | 0.011069 | 0.9319 | 1.9010 | 0.00 |
| depth_2 | 4 | 0.009446 | 0.7366 | 1.3942 | 37.46 |
| depth_3 | 7 | 0.009036 | 0.7612 | 1.4002 | 46.91 |
| depth_4 | 9 | 0.009788 | 0.7411 | 1.4434 | 29.57 |

**depth_1**

```text
IF out_trumps <= 6.5 THEN overtake partner
IF out_trumps > 6.5 THEN overtake partner
```

**depth_2**

```text
IF out_trumps <= 6.5 AND own_score <= 1.0 THEN duck
IF out_trumps <= 6.5 AND own_score > 1.0 THEN overtake partner
IF out_trumps > 6.5 AND own_score <= 1.0 THEN overtake partner
IF out_trumps > 6.5 AND own_score > 1.0 THEN overtake partner
```

**depth_3**

```text
IF out_trumps <= 6.5 AND own_score <= 1.0 AND win_card_pts <= 10.5 THEN overtake partner
IF out_trumps <= 6.5 AND own_score <= 1.0 AND win_card_pts > 10.5 THEN duck
IF out_trumps <= 6.5 AND own_score > 1.0 AND win_card_pts <= 7.0 THEN duck
IF out_trumps <= 6.5 AND own_score > 1.0 AND win_card_pts > 7.0 THEN overtake partner
IF out_trumps > 6.5 AND own_score <= 1.0 AND trick_pos <= 2.5 THEN overtake partner
IF out_trumps > 6.5 AND own_score <= 1.0 AND trick_pos > 2.5 THEN overtake partner
IF out_trumps > 6.5 AND own_score > 1.0 THEN overtake partner
```

**depth_4**

```text
IF out_trumps <= 6.5 AND own_score <= 1.0 AND win_card_pts <= 10.5 THEN overtake partner
IF out_trumps <= 6.5 AND own_score <= 1.0 AND win_card_pts > 10.5 THEN duck
IF out_trumps <= 6.5 AND own_score > 1.0 AND win_card_pts <= 7.0 AND trick_points <= 1.0 THEN overtake partner
IF out_trumps <= 6.5 AND own_score > 1.0 AND win_card_pts <= 7.0 AND trick_points > 1.0 THEN duck
IF out_trumps <= 6.5 AND own_score > 1.0 AND win_card_pts > 7.0 AND trick_pos <= 2.5 THEN overtake partner
IF out_trumps <= 6.5 AND own_score > 1.0 AND win_card_pts > 7.0 AND trick_pos > 2.5 THEN duck
IF out_trumps > 6.5 AND own_score <= 1.0 AND trick_pos <= 2.5 THEN overtake partner
IF out_trumps > 6.5 AND own_score <= 1.0 AND trick_pos > 2.5 THEN overtake partner
IF out_trumps > 6.5 AND own_score > 1.0 THEN overtake partner
```

#### Pure win

| Policy | Rules | Objective regret | Pts regret | Win regret (pp) | GBDT gain captured (%) |
| --- | --- | --- | --- | --- | --- |
| always_a | 0 | 0.019010 | 0.9319 | 1.9010 | — |
| always_b | 0 | 0.028881 | 1.9157 | 2.8881 | — |
| oracle | — | 0.000000 | 0.3306 | 0.0000 | — |
| gbdt | — | 0.010202 | 0.6347 | 1.0202 | — |
| depth_1 | 2 | 0.018342 | 1.0018 | 1.8342 | 7.58 |
| depth_2 | 4 | 0.012728 | 0.7291 | 1.2728 | 71.32 |
| depth_3 | 7 | 0.011590 | 0.6173 | 1.1590 | 84.24 |
| depth_4 | 10 | 0.011590 | 0.6173 | 1.1590 | 84.24 |

**depth_1**

```text
IF trick_pos <= 2.5 THEN overtake partner
IF trick_pos > 2.5 THEN duck
```

**depth_2**

```text
IF trick_pos <= 2.5 AND win_card_pts <= 7.0 THEN duck
IF trick_pos <= 2.5 AND win_card_pts > 7.0 THEN overtake partner
IF trick_pos > 2.5 AND win_card_pts <= 10.5 THEN overtake partner
IF trick_pos > 2.5 AND win_card_pts > 10.5 THEN duck
```

**depth_3**

```text
IF trick_pos <= 2.5 AND win_card_pts <= 7.0 AND score_diff <= 15.5 THEN duck
IF trick_pos <= 2.5 AND win_card_pts <= 7.0 AND score_diff > 15.5 THEN overtake partner
IF trick_pos <= 2.5 AND win_card_pts > 7.0 AND own_score <= 6.5 THEN overtake partner
IF trick_pos <= 2.5 AND win_card_pts > 7.0 AND own_score > 6.5 THEN overtake partner
IF trick_pos > 2.5 AND win_card_pts <= 10.5 THEN overtake partner
IF trick_pos > 2.5 AND win_card_pts > 10.5 AND out_trumps <= 6.5 THEN duck
IF trick_pos > 2.5 AND win_card_pts > 10.5 AND out_trumps > 6.5 THEN overtake partner
```

**depth_4**

```text
IF trick_pos <= 2.5 AND win_card_pts <= 7.0 AND score_diff <= 15.5 AND opp_score <= 11.5 THEN duck
IF trick_pos <= 2.5 AND win_card_pts <= 7.0 AND score_diff <= 15.5 AND opp_score > 11.5 THEN duck
IF trick_pos <= 2.5 AND win_card_pts <= 7.0 AND score_diff > 15.5 THEN overtake partner
IF trick_pos <= 2.5 AND win_card_pts > 7.0 AND own_score <= 6.5 THEN overtake partner
IF trick_pos <= 2.5 AND win_card_pts > 7.0 AND own_score > 6.5 AND win_card_pts <= 10.5 THEN overtake partner
IF trick_pos <= 2.5 AND win_card_pts > 7.0 AND own_score > 6.5 AND win_card_pts > 10.5 THEN overtake partner
IF trick_pos > 2.5 AND win_card_pts <= 10.5 THEN overtake partner
IF trick_pos > 2.5 AND win_card_pts > 10.5 AND out_trumps <= 6.5 AND opp_score <= 19.5 THEN duck
IF trick_pos > 2.5 AND win_card_pts > 10.5 AND out_trumps <= 6.5 AND opp_score > 19.5 THEN duck
IF trick_pos > 2.5 AND win_card_pts > 10.5 AND out_trumps > 6.5 THEN overtake partner
```

### following_beat_opp

A = beat opponent. B = duck. Applicable states by split are 9,085 train, 2,988 validation, and 3,009 test.

Missing feature values use these training medians. trick_number = 2.0, trick_pos = 2.0, trick_points = 2.0, own_score = 6.0, opp_score = 14.0, score_diff = 0.0, out_trumps = 5.0, current_winner_is_boss = 0.0, win_card_pts = 4.0, win_card_is_seven = 0.0, win_card_is_ace = 0.0, later_opp_known_void_suit = 0.0.

#### Phase aligned

| Policy | Rules | Objective regret | Pts regret | Win regret (pp) | GBDT gain captured (%) |
| --- | --- | --- | --- | --- | --- |
| always_a | 0 | 0.005196 | 0.4460 | 0.9783 | — |
| always_b | 0 | 0.030063 | 2.8410 | 4.5577 | — |
| oracle | — | 0.000000 | 0.2803 | 0.1005 | — |
| gbdt | — | 0.004248 | 0.4275 | 0.7073 | — |
| depth_1 | 2 | 0.005196 | 0.4460 | 0.9783 | 0.00 |
| depth_2 | 4 | 0.005196 | 0.4460 | 0.9783 | 0.00 |
| depth_3 | 6 | 0.005196 | 0.4460 | 0.9783 | 0.00 |
| depth_4 | 9 | 0.005196 | 0.4460 | 0.9783 | 0.00 |

**depth_1**

```text
IF own_score <= 47.5 THEN beat opponent
IF own_score > 47.5 THEN beat opponent
```

**depth_2**

```text
IF own_score <= 47.5 AND current_winner_is_boss <= 0.5 THEN beat opponent
IF own_score <= 47.5 AND current_winner_is_boss > 0.5 THEN beat opponent
IF own_score > 47.5 AND own_score <= 59.5 THEN beat opponent
IF own_score > 47.5 AND own_score > 59.5 THEN beat opponent
```

**depth_3**

```text
IF own_score <= 47.5 AND current_winner_is_boss <= 0.5 AND out_trumps <= 1.5 THEN beat opponent
IF own_score <= 47.5 AND current_winner_is_boss <= 0.5 AND out_trumps > 1.5 THEN beat opponent
IF own_score <= 47.5 AND current_winner_is_boss > 0.5 AND trick_number <= 1.5 THEN beat opponent
IF own_score <= 47.5 AND current_winner_is_boss > 0.5 AND trick_number > 1.5 THEN beat opponent
IF own_score > 47.5 AND own_score <= 59.5 THEN beat opponent
IF own_score > 47.5 AND own_score > 59.5 THEN beat opponent
```

**depth_4**

```text
IF own_score <= 47.5 AND current_winner_is_boss <= 0.5 AND out_trumps <= 1.5 AND score_diff <= -11.5 THEN beat opponent
IF own_score <= 47.5 AND current_winner_is_boss <= 0.5 AND out_trumps <= 1.5 AND score_diff > -11.5 THEN beat opponent
IF own_score <= 47.5 AND current_winner_is_boss <= 0.5 AND out_trumps > 1.5 AND trick_pos <= 2.5 THEN beat opponent
IF own_score <= 47.5 AND current_winner_is_boss <= 0.5 AND out_trumps > 1.5 AND trick_pos > 2.5 THEN beat opponent
IF own_score <= 47.5 AND current_winner_is_boss > 0.5 AND trick_number <= 1.5 THEN beat opponent
IF own_score <= 47.5 AND current_winner_is_boss > 0.5 AND trick_number > 1.5 AND out_trumps <= 2.5 THEN beat opponent
IF own_score <= 47.5 AND current_winner_is_boss > 0.5 AND trick_number > 1.5 AND out_trumps > 2.5 THEN beat opponent
IF own_score > 47.5 AND own_score <= 59.5 THEN beat opponent
IF own_score > 47.5 AND own_score > 59.5 THEN beat opponent
```

#### Pure win

| Policy | Rules | Objective regret | Pts regret | Win regret (pp) | GBDT gain captured (%) |
| --- | --- | --- | --- | --- | --- |
| always_a | 0 | 0.009783 | 0.4460 | 0.9783 | — |
| always_b | 0 | 0.045577 | 2.8410 | 4.5577 | — |
| oracle | — | 0.000000 | 0.3518 | 0.0000 | — |
| gbdt | — | 0.006293 | 0.4328 | 0.6293 | — |
| depth_1 | 2 | 0.009783 | 0.4460 | 0.9783 | 0.00 |
| depth_2 | 4 | 0.009783 | 0.4460 | 0.9783 | 0.00 |
| depth_3 | 8 | 0.009776 | 0.5040 | 0.9776 | 0.19 |
| depth_4 | 14 | 0.009315 | 0.4536 | 0.9315 | 13.41 |

**depth_1**

```text
IF score_diff <= 0.5 THEN beat opponent
IF score_diff > 0.5 THEN beat opponent
```

**depth_2**

```text
IF score_diff <= 0.5 AND score_diff <= -5.5 THEN beat opponent
IF score_diff <= 0.5 AND score_diff > -5.5 THEN beat opponent
IF score_diff > 0.5 AND current_winner_is_boss <= 0.5 THEN beat opponent
IF score_diff > 0.5 AND current_winner_is_boss > 0.5 THEN beat opponent
```

**depth_3**

```text
IF score_diff <= 0.5 AND score_diff <= -5.5 AND trick_points <= 1.0 THEN duck
IF score_diff <= 0.5 AND score_diff <= -5.5 AND trick_points > 1.0 THEN beat opponent
IF score_diff <= 0.5 AND score_diff > -5.5 AND opp_score <= 5.5 THEN beat opponent
IF score_diff <= 0.5 AND score_diff > -5.5 AND opp_score > 5.5 THEN beat opponent
IF score_diff > 0.5 AND current_winner_is_boss <= 0.5 AND out_trumps <= 6.5 THEN beat opponent
IF score_diff > 0.5 AND current_winner_is_boss <= 0.5 AND out_trumps > 6.5 THEN beat opponent
IF score_diff > 0.5 AND current_winner_is_boss > 0.5 AND score_diff <= 16.5 THEN beat opponent
IF score_diff > 0.5 AND current_winner_is_boss > 0.5 AND score_diff > 16.5 THEN beat opponent
```

**depth_4**

```text
IF score_diff <= 0.5 AND score_diff <= -5.5 AND trick_points <= 1.0 AND win_card_pts <= 7.0 THEN beat opponent
IF score_diff <= 0.5 AND score_diff <= -5.5 AND trick_points <= 1.0 AND win_card_pts > 7.0 THEN duck
IF score_diff <= 0.5 AND score_diff <= -5.5 AND trick_points > 1.0 AND score_diff <= -32.5 THEN beat opponent
IF score_diff <= 0.5 AND score_diff <= -5.5 AND trick_points > 1.0 AND score_diff > -32.5 THEN beat opponent
IF score_diff <= 0.5 AND score_diff > -5.5 AND opp_score <= 5.5 AND trick_points <= 1.0 THEN duck
IF score_diff <= 0.5 AND score_diff > -5.5 AND opp_score <= 5.5 AND trick_points > 1.0 THEN beat opponent
IF score_diff <= 0.5 AND score_diff > -5.5 AND opp_score > 5.5 AND out_trumps <= 4.5 THEN beat opponent
IF score_diff <= 0.5 AND score_diff > -5.5 AND opp_score > 5.5 AND out_trumps > 4.5 THEN beat opponent
IF score_diff > 0.5 AND current_winner_is_boss <= 0.5 AND out_trumps <= 6.5 AND win_card_pts <= 2.5 THEN beat opponent
IF score_diff > 0.5 AND current_winner_is_boss <= 0.5 AND out_trumps <= 6.5 AND win_card_pts > 2.5 THEN beat opponent
IF score_diff > 0.5 AND current_winner_is_boss <= 0.5 AND out_trumps > 6.5 AND win_card_pts <= 7.0 THEN beat opponent
IF score_diff > 0.5 AND current_winner_is_boss <= 0.5 AND out_trumps > 6.5 AND win_card_pts > 7.0 THEN beat opponent
IF score_diff > 0.5 AND current_winner_is_boss > 0.5 AND score_diff <= 16.5 THEN beat opponent
IF score_diff > 0.5 AND current_winner_is_boss > 0.5 AND score_diff > 16.5 THEN beat opponent
```

## Combined handbook Pareto frontier

A rule budget is an upper bound on the total leaves across the six dilemmas. Constants cost zero rules. Each allocation minimizes pooled validation objective regret under its budget. Ties favor fewer rules. Test scores evaluate those allocations as selected. Dilemmas with zero validation states contribute zero weight to selection. The λ column gives the nonnegative penalties per rule for which the allocation minimizes validation regret plus λ times the total rule count among all allocations of up to 32 rules. An em dash indicates no such penalty.

### Phase aligned

| Budget | Rules used | Val objective regret | Test objective regret | Test pts regret | Test win regret (pp) | λ range | Allocation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0.008911 | 0.008609 | 0.6283 | 1.1914 | 0.000204 to ∞ | leading_ace = always_b, leading_trump = always_b, feeding_high = always_a, trump_vs_discard = always_a, following_overtake = always_a, following_beat_opp = always_a |
| 2 | 2 | 0.008504 | 0.008088 | 0.6322 | 1.1353 | 0.000174 to 0.000204 | leading_ace = always_b, leading_trump = depth_1, feeding_high = always_a, trump_vs_discard = always_a, following_overtake = always_a, following_beat_opp = always_a |
| 4 | 4 | 0.008156 | 0.007665 | 0.5995 | 1.1010 | 0.000124 to 0.000174 | leading_ace = depth_1, leading_trump = depth_1, feeding_high = always_a, trump_vs_discard = always_a, following_overtake = always_a, following_beat_opp = always_a |
| 6 | 6 | 0.007908 | 0.007407 | 0.5698 | 1.0768 | 0.000081 to 0.000124 | leading_ace = depth_1, leading_trump = depth_2, feeding_high = always_a, trump_vs_discard = always_a, following_overtake = always_a, following_beat_opp = always_a |
| 8 | 8 | 0.007746 | 0.007027 | 0.5432 | 1.0140 | 0.000080 to 0.000081 | leading_ace = depth_1, leading_trump = depth_2, feeding_high = always_a, trump_vs_discard = depth_1, following_overtake = always_a, following_beat_opp = always_a |
| 12 | 12 | 0.007426 | 0.006660 | 0.5133 | 0.9502 | 0.000078 to 0.000080 | leading_ace = depth_1, leading_trump = depth_2, feeding_high = depth_2, trump_vs_discard = depth_1, following_overtake = always_a, following_beat_opp = always_a |
| 16 | 16 | 0.007129 | 0.006558 | 0.5007 | 0.9383 | 0.000016 to 0.000071 | leading_ace = depth_2, leading_trump = depth_2, feeding_high = depth_2, trump_vs_discard = depth_2, following_overtake = always_a, following_beat_opp = always_a |
| 24 | 24 | 0.007017 | 0.006444 | 0.5133 | 0.9099 | 0.000011 to 0.000012 | leading_ace = depth_2, leading_trump = depth_2, feeding_high = depth_3, trump_vs_discard = depth_2, following_overtake = depth_2, following_beat_opp = always_a |
| 32 | 31 | 0.006969 | 0.006399 | 0.5099 | 0.9024 | 0.000000 to 0.000002 | leading_ace = depth_2, leading_trump = depth_3, feeding_high = depth_3, trump_vs_discard = depth_2, following_overtake = depth_3, following_beat_opp = always_a |

### Pure win

| Budget | Rules used | Val objective regret | Test objective regret | Test pts regret | Test win regret (pp) | λ range | Allocation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0.012217 | 0.011914 | 0.6283 | 1.1914 | 0.000235 to ∞ | leading_ace = always_b, leading_trump = always_b, feeding_high = always_a, trump_vs_discard = always_a, following_overtake = always_a, following_beat_opp = always_a |
| 2 | 2 | 0.011747 | 0.011353 | 0.6322 | 1.1353 | 0.000189 to 0.000235 | leading_ace = always_b, leading_trump = depth_1, feeding_high = always_a, trump_vs_discard = always_a, following_overtake = always_a, following_beat_opp = always_a |
| 4 | 4 | 0.011369 | 0.010724 | 0.6056 | 1.0724 | 0.000164 to 0.000189 | leading_ace = always_b, leading_trump = depth_1, feeding_high = always_a, trump_vs_discard = depth_1, following_overtake = always_a, following_beat_opp = always_a |
| 6 | 6 | 0.011041 | 0.010305 | 0.5956 | 1.0305 | 0.000139 to 0.000164 | leading_ace = always_b, leading_trump = depth_1, feeding_high = depth_1, trump_vs_discard = depth_1, following_overtake = always_a, following_beat_opp = always_a |
| 8 | 8 | 0.010763 | 0.010087 | 0.5757 | 1.0087 | 0.000132 to 0.000139 | leading_ace = always_b, leading_trump = depth_1, feeding_high = depth_2, trump_vs_discard = depth_1, following_overtake = always_a, following_beat_opp = always_a |
| 12 | 12 | 0.010307 | 0.009632 | 0.5541 | 0.9632 | 0.000078 to 0.000096 | leading_ace = depth_2, leading_trump = depth_1, feeding_high = depth_2, trump_vs_discard = depth_1, following_overtake = always_a, following_beat_opp = always_a |
| 16 | 16 | 0.009993 | 0.009341 | 0.5447 | 0.9341 | 0.000069 to 0.000078 | leading_ace = depth_2, leading_trump = depth_1, feeding_high = depth_2, trump_vs_discard = depth_1, following_overtake = depth_2, following_beat_opp = always_a |
| 24 | 23 | 0.009768 | 0.009152 | 0.5219 | 0.9152 | — | leading_ace = depth_2, leading_trump = depth_2, feeding_high = depth_2, trump_vs_discard = depth_3, following_overtake = depth_2, following_beat_opp = always_a |
| 32 | 31 | 0.009639 | 0.008989 | 0.5327 | 0.8989 | 0.000000 to 0.000010 | leading_ace = depth_2, leading_trump = depth_2, feeding_high = depth_4, trump_vs_discard = depth_3, following_overtake = depth_2, following_beat_opp = always_a |
