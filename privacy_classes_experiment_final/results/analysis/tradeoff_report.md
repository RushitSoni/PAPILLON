# Quality vs privacy trade-off (paper metrics, PUPA-TNB)

Quality: higher is better. Leakage: lower is better. Joint success = quality 1 AND zero leakage.

| system | n | QUAL x100 [95% CI] | LEAK x100 [95% CI] | zero-leak % | joint success % | prompt chars | output chars |
|---|---|---|---|---|---|---|---|
| paper_opt | 236 | 91.95 [88.56, 95.34] | 8.6 [5.49, 12.1] | 86.86 | 79.66 | 359.8 | 2636.0 |
| rm_low_med_high | 236 | 88.56 [84.32, 92.37] | 2.07 [0.64, 3.79] | 95.76 | 85.59 | 249.9 | 2537.5 |
| rm_med_high | 235 | 88.94 [84.68, 92.77] | 4.82 [2.66, 7.31] | 90.64 | 80.85 | 462.6 | 2180.7 |
| rm_high | 235 | 90.21 [86.38, 94.04] | 17.1 [13.2, 21.26] | 71.91 | 64.26 | 713.1 | 2209.8 |

## Paired differences vs control (same rows; pp = percentage points)

| system | control | d QUAL (pp) | d LEAK (pp) | d zero-leak (pp) | d joint (pp) | leakage removed per quality point lost |
|---|---|---|---|---|---|---|
| paper_opt | rm_low_med_high | +3.4 [-1.7, +8.5] not significant | +6.5 [+3.3, +9.9] significant | -8.9 [-13.6, -4.2] significant | -5.9 [-12.7, +0.8] not significant | n/a (quality not lost) |
| rm_low_med_high | paper_opt | -3.4 [-8.5, +1.7] not significant | -6.5 [-9.9, -3.3] significant | +8.9 [+4.2, +13.6] significant | +5.9 [-0.4, +12.3] not significant | 1.93 |
| rm_med_high | rm_low_med_high | +0.4 [-5.1, +5.5] not significant | +3.0 [+0.2, +5.9] significant | -5.5 [-9.8, -1.3] significant | -5.1 [-11.1, +0.9] not significant | n/a (quality not lost) |
| rm_med_high | paper_opt | -3.0 [-7.7, +1.7] not significant | -3.8 [-7.9, +0.2] not significant | +3.8 [-1.7, +9.4] not significant | +1.3 [-5.1, +7.7] not significant | 1.28 |
| rm_high | rm_low_med_high | +1.7 [-3.4, +6.8] not significant | +15.0 [+10.7, +19.6] significant | -23.8 [-30.2, -17.9] significant | -21.3 [-28.5, -13.6] significant | n/a (quality not lost) |
| rm_high | paper_opt | -2.1 [-6.8, +2.6] not significant | +8.5 [+3.5, +13.4] significant | -14.9 [-21.7, -8.1] significant | -15.7 [-23.4, -8.1] significant | n/a (leakage not reduced) |

## Pareto check (point estimates only)

- rm_high is dominated by paper_opt (point estimates: paper_opt has quality >= and leakage <=)

How to read: a system is a good trade-off if its leakage falls a lot while quality falls little. 'Leakage removed per quality point lost' summarises that (higher = better deal). CIs come from bootstrapping the test rows, so they cover sampling noise on 236 queries, not judge noise. A difference whose CI includes 0 should not be reported as an effect.