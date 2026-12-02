# Sensitivity to the initial distribution p(theta) (config/init.yaml, run 46657812789; results_init/report/report.md)

210 fits, 3 seeds, starts default / rep (other algorithm seed) / narrow / low / high / wide / natural / truth, twice the usual sweeps.
Ranges over seeds. d_all: energy distance between the fitted population and the default start's (all parameters, prior scale).
d_default and sd ratios skip parameters that do not vary in the truth, so use d_all for growth and tf_sim.

- linear_bayes (identified): no sensitivity; every start within the rep noise or close to it, theta ED 0.001-0.003.
- bd_ssa: none of the non-truth starts moves the means by more than 0.15 true sds; sd ratios 0.88-1.09, rep 0.94-1.04. Truth start: sd 0.66-1.00 of
  the default, theta ED 0.001-0.003 vs 0.010-0.013.
- gene (n = 300, 2000; exact and bal alike): narrow, wide, natural are close to rep, high slightly narrower (sd ratio down to 0.88). Low: means off by
  up to 2.1 true sds at half way, 0.10-0.45 at the end; sd ratio 0.55-1.08 and still different at the end, theta ED lower than default.
  Truth start: sd ratio down to 0.54, theta ED 0.001-0.002 at n = 2000. Exact and bal agree, so this is not classifier error.
- growth_snapshot: strongest. low, high, natural shift means by 2.9-4.4 true sds at the end (down from 3.2-4.5 half way), data ED 0.003-0.010 vs
  0.002-0.003 for default (floor 0.002). log k1 and log km1 move together (k1 0.03 to 1.49, km1 - k1 = 1.50 to 1.58): a ridge. d_all 0.47-0.90 vs rep 0.001-0.004.
- growth_tracked: smaller. natural close to default (d_all 0.004-0.007); low varies a lot by seed (theta ED 0.069-0.760).
- tf_sim: d_all 0.018-0.137 vs rep 0.012-0.022; the parameters that do not vary in the truth (log_offset, log_sigma) move most. Half-way values
  unreliable (labels canonicalised only at the end).
- Limits: in growth and tf_sim the truth has parameters with zero sd, and a jitter scaled by the covariance cannot move those,
  so the truth start there is trapped by construction and shows only that the truth fits. Real data not included.

## Real data and bootstrap intervals from several starts (results_initreal, results_initboot)

Real transfection (`stop: loss` + balance + fallback; 3 seeds share one data set, so they vary only the algorithm;
shifts in units of the default fit's sd; parameters log delta, gamma, km0, t0, offset, sigma):
- rep, narrow, wide: within 0.5 default sds at the end, data ED as default.
- low: 2 of 3 seeds on tf_d2egfp and 1 of 3 on tf_egfp end in a worse fit (data ED 0.88-0.89 vs 0.10; 0.23 vs 0.02-0.04),
  shifted 2-6 sds in t0 and offset. These are caught by the data ED. The remaining low seed on tf_d2egfp fits as well
  as default but has log sigma's mean 2.2 sds lower and its sd 3.2 times larger.
- high: same data ED on most seeds, but the cell-to-cell sd of log sigma is 0.05-0.68 of the default's. Among fits
  with equal data ED, the sd of log sigma depends on the start; the other five parameters do not.

Bootstrap (20 replicates, 80 sweeps, 3 data sets; parameters with zero true sd excluded):
- growth_snapshot, log k1 mean: replicate medians +0.6-0.8 (default), -2.0 to -2.3 (low), +3.8 to +4.4 (high) true sds
  from the truth; interval widths about 1 true sd; intervals from low and high never overlap the default's and
  never cover the truth. log RT mean overlaps across starts. The bootstrap reports a precise answer whose value is set
  by the start.
- gene n = 300 and 1000 (balance): the default start's degradation sds are 1.5-1.9 times the truth, intervals 0.4-0.6
  true sds wide, cover the truth 0/3; the truth start gives 0.93-1.11 and never overlaps the default's interval
  (0/3 for all three at both n). The low start gives intermediate values with wide intervals (mean intervals for the
  degradation rates 1.3-3.7 true sds wide), which overlap the default's. Transcription rates agree across starts.
- gene n = 300, exact ratio: same pattern but wider intervals, so the truth start's intervals overlap the default's
  for 2-3 of 3 data sets.
