# Regularising the exact update (config/regular.yaml, run 46651175458) and fallback with loss stopping (config/fallback.yaml, run 46651202973)

Reports: results_regular/report/report.md, results_fallback/report/report.md. 126 + 45 fits, 3 seeds; ranges over seeds.

Regularisation (120 sweeps, gene; shrink a = 0.95 to 0)
- Gaussian truth: a < 0.95 lowers theta ED somewhat (n = 300: 0.042-0.073 to 0.026-0.045; n = 1000: 0.014-0.027 to about
  0.008-0.024, overlapping) but leaves the sd ratio at 1.2-1.8. a = 0.8 gets most of the gain. Even a = 0 stays wide.
- Bimodal truth: a < 0.95 hurts at n = 300 and 1000 (theta ED 0.009-0.020 to 0.018-0.070) and shows up in the data ED
  (n = 1000 median 0.007-0.008 at a = 0.95, 0.022-0.035 below). At n = 50 neither comparison is clear.
  Default 0.95 is kept.
- Start: exact from the truth against the uniform start, same data. n = 1000 Gaussian: sd ratio 1.03-1.10 vs 1.25-1.39,
  theta ED 0.001-0.006 vs 0.014-0.027, data ED the same (0.004). n = 300: 1.09-1.32 vs 1.39-1.54. n = 50: 1.57-1.86 vs
  1.66-1.97 (no clear difference). So the excess width at n = 300-1000 depends on the start, with no trace in data ED; at n = 50
  both starts end wide, so there it is the fitted solution itself.
- More sweeps narrow the uniform-start fit at n = 1000 (1.45-1.53 at 40 sweeps, notes/smalln.md, to 1.25-1.39 at 120).

Fallback (SA + c = 0.1) with stop: loss + balance
- Well-specified controls (growth_d0, bd_b1): best final data ED of the CMC arms, 0.003-0.006 (floor 0.004-0.011); plain-classifier
  fallback 0.018-0.032.
- Misspecified and real: fallback rescues the loss-stopped classifier on every real example. tf_egfp 0.031-0.037 (plain fallback
  0.029-0.035), tf_d2egfp 0.123-0.132 (0.113-0.117), tf_ssa_egfp 0.048-0.053 (0.036-0.043), bd_b2 0.022-0.028 (0.028-0.030),
  bd_b4 0.117-0.132 (0.093-0.112): no better or slightly worse than the plain-classifier fallback except bd_b2. Second-half median.
- growth_d02 clips 97% of ratios whichever way the loss-stopped classifier is run (plain 19-25%); data ED stays near 3.5 for all CMC arms, NPMLE 2.45-2.55.
