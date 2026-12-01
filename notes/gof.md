# A goodness-of-fit test for CMC fits (branch feat-gof)

Code: `cmc/gof.py`, `workflow/scripts/gof.py` (rule `gof`), `workflow/scripts/gof_report.py` (rule
`gof_report` in `workflow/diagnostics.smk`), tests in `tests/test_gof.py`. `experiments.yml` builds the
test instead of only the fit when a config has a top-level `gof:` block; other configs are unaffected.
Generated reports: `results_gof*/report/gof.md`, `gof_auc.png`, `gof_ess.png`.

## The test, as it would appear in a paper

Let y = (y_1, ..., y_J) be the fitted data blocks, n_j cells each, and P a fitted population.

**Statistic.** For each block j draw m_j = 4 n_j cells i.i.d. from P and simulate their outputs q_j, with
noise. Split data and simulations at random into K = 5 folds. For each fold, train a fresh classifier of the
fit's own kind (here the MLP, log1p features for counts) on the other folds and score the held-out points by
its estimated log ratio s = log p_data / p_sim, clipped to [-8, 8]. With every point scored once,

    T(y, P) = (1/J) sum_j AUC_j,   AUC_j = P(s(y_j) > s(q_j)) + P(s(y_j) = s(q_j)) / 2.

Large values mean misfit. Secondary statistics, from the same scores and also averaged over blocks: the
ESS fraction of the weights exp s(q) (small = misfit; one noise draw per particle, so not the same number as
the fit's `ess_pre_min`), the sd of s(y), and the Donsker-Varadhan bound mean s(y) - log mean exp s(q).

**Null.** Let R(z) be a refit of data z, and P = the fitted population for y. Simulate z_1..z_B (B = 39) from P,
with the observed block sizes (cells i.i.d. from P). Compute T_b = T(z_b, R(z_b)) and T_0 = T(y, R(y)) by the
same code, and p = (1 + #{b: T_b >= T_0}) / (B + 1). The smallest p-value is 0.025.

Three choices of R were run:
- `norefit`: R(z) = P.
- `refit`, warm start: k CMC sweeps on z started at P (k = 10 in `config/gof.yaml`; 40 in `gof_k40.yaml`).
- `refit`, full: R(z) is CMC from the prior with the fit's own settings and number of sweeps (`gof_full.yaml`).

Only the full refit treats y and z_b alike. It is the usual parametric bootstrap, so approximate: it needs P
close to the true population. Under the warm start the replicates begin at the population that generated
them and y does not, so it is not exchangeable.

In both refit versions T_0 is the statistic of a rerun on y, not of the reported population. CMC's output
varies from sweep to sweep, so the two differ (see below).

## What was run, and in what order

| run | config | what | jobs |
|---|---|---|---|
| 46456869324 | gof_smoke | plumbing check, not reported | 3 |
| 46457963069 | gof | 11 examples x 3 seeds, warm start k = 10, and no refit | 33 |
| 46504309664 | gof_k40 | 5 examples x 3 seeds, warm start k = 40 | 15 |
| 46544941796 | gof_full | 4 examples x 3 seeds, full refit | 12 |

All fit/test jobs succeeded; `summarise` failed in each run, as expected for subset configs. The k = 10 warm
start with AUC primary was fixed beforehand. k = 40 was added after seeing the k = 10 p-values (they looked
slightly conservative, and I wanted to know whether ten sweeps is enough), and the full refit after k = 40
rejected gene 3/3. So three refit procedures, four statistics and a no-refit null were tried; all are
reported, and the full refit's status as the recommended one is post hoc for these results, though
it is the standard construction. The data are the same across configs, so the runs are not independent evidence.
The base fits agree exactly across runs except tf_sim seed 1, which is not bit-reproducible between
runners (its no-refit p-value is 0.025, 0.500, 0.275 in the three runs).

## Results

AUC, rejections at 5% (p <= 0.05); seeds in order.

| example | warm k=10 p | warm k=40 p | full refit p | no-refit p (k=10 run) |
|---|---|---|---|---|
| linear | 0.025, 0.450, 0.400 | | | 0.025, 0.025, 0.025 |
| growth_tracked | 0.750, 0.325, 0.750 | 0.075, 0.500, 0.325 | 0.800, 0.775, 0.700 | 1.000, 0.025, 0.025 |
| gene | 0.850, 0.450, 0.550 | 0.025, 0.025, 0.025 | 0.975, 0.100, 0.350 | 1.000, 0.025, 0.025 |
| bd_ssa_tracked | 0.750, 0.425, 0.800 | 0.675, 0.525, 0.275 | | 0.025, 0.025, 0.175 |
| tf_sim | 0.750, 0.500, 0.375 | 0.375, 0.325, 0.650 | 0.700, 0.775, 0.775 | 0.025, 0.025, 0.025 |
| **well specified, rejected** | **1/15** | **3/12** | **0/9** | **12/15** |
| growth_d005 | 0.025 x3 | | 0.025 x3 | 0.025 x3 |
| growth_d02 | 0.025 x3 | | | 0.025 x3 |
| bd_b2 | 0.025 x3 | 0.025 x3 | | 0.025 x3 |
| bd_b4 | 0.025 x3 | | | 0.025 x3 |
| **misspecified, rejected** | **12/12** | **3/3** | **3/3** | **12/12** |
| tf_egfp, tf_d2egfp (real) | 0.025 x6 | | | 0.025 x6 |

Observed AUC: well specified 0.49-0.61 (k = 10), bd_b2 0.68-0.71, bd_b4 0.93, growth_d005 0.96, growth_d02 1.00,
tf_egfp 0.93-0.95, tf_d2egfp 0.99, against null 95% points of 0.51-0.71. The secondary statistics gave the same
reject counts under the refit nulls (k = 10: 1/15, 12/12, 6/6 for every statistic).

1. **Power is clear for the misspecification tested.** Every misspecified and real fit exceeds all 39
   replicates under every null. These are strong cases (HANDOFF 4.10 says the "mild" strengths were not
   mild); bd_b2 is the weakest and passes by a small margin (0.684 against a largest null value of about
   0.66). Nothing here shows where power begins.
2. **The no-refit null is badly anti-conservative.** It rejects 12/15 well-specified fits. Replicates scored at
   their exact generator give AUC 0.50 +- 0.01, while a CMC fit of well-specified data sits at 0.49-0.65: the
   test detects CMC's own error, not model error. It should not be used.
3. **The warm start is not calibrated in k.** k = 10 rejects 1/15 (linear seed 1, all four statistics), k = 40
   rejects gene 3/3. The observed AUC rises with k on gene (mean 0.526 to 0.609) and growth_tracked (0.540 to
   0.618) while the null median hardly moves (0.546 to 0.560; 0.556 to 0.560). Which k is "right" cannot be read
   off the data, and k = 10 was not validated by the k = 40 run.
4. **The full refit gives 0/9 rejections**, the only procedure that treats y and the replicates alike, but it
   looks conservative: p-values mean 0.66, median 0.78, KS p = 0.021 against uniform. That is 9 p-values from
   3 examples (the KS test assumes independent, continuous p-values; these are neither), so it is a hint, not a
   calibration result. For comparison KS p is 0.227 (k = 10) and 0.125 (k = 40).
5. **The reported fit against the full-refit null.** With a full refit the original fit is itself one draw of the
   procedure, so its own AUC can be ranked directly, at no extra fit: p = 0.975, 0.675, 0.025 (growth_tracked);
   0.925, 0.100, 0.025 (gene); 0.825, 0.450, 0.225 (tf_sim); 0.025 x3 (growth_d005). Well specified 2/9
   rejected, KS not computed. This is the more relevant question for a user (is *this* population adequate?)
   but it was added after seeing the runs.

None of the procedures is shown to be calibrated: 15 (or 12, or 9) p-values, with shared data across configs,
cannot distinguish 5% from 15%. Exact 95% intervals for the rejection rate: 1/15 gives 0.2-32%, 3/12 (k = 40) 5.5-57%, 0/9 gives
0-34%, 2/9 gives 3-60%. A calibration statement needs many more data sets per example.

### bd_ssa_tracked
The known CMC shortfall (HANDOFF 4.10 point 5) is **not** rejected by the refit tests (k = 10: 0.750, 0.425, 0.800;
k = 40: 0.675, 0.525, 0.275); the no-refit test rejects 2/3. The refit null absorbs CMC's own error, as intended.
The other side of this: the test is blind to errors of CMC that it reproduces on replicates, so not rejecting
says "consistent with the model *as fitted by CMC*", not "the population is right". It was not run with the full refit.

### Relation to the heuristic flag
The flag (`stability.py`) fires on tf_sim 3/3 (well specified, swings) where the test rejects 0/3, and on all
misspecified and real fits. With k = 10 the test also rejects linear seed 1, which is not flagged. The two agree on the rest.

## Things seen but not explained
- **The null is wide and often bimodal** (clusters near 0.48-0.50 and 0.58-0.66). CMC sometimes ends a
  sweep on a good population and sometimes on a swung one. Tests of one sweep are therefore noisy and lose power;
  averaging the statistic over the last few sweeps, or fitting with stochastic approximation, might help.
  Not tested.
- **Well-specified AUC below 0.5** (down to 0.47, where sampling error is about 0.007). This fits the idea that P was fitted to
  all of y, so an excess of data over simulations in the training folds is matched by a deficit in the held-out
  fold. It is the overfitting effect a refit null is there to allow for. Not checked.
- **Population spread falls during refits**: ratio of mean parameter sd at the last to the first refit sweep,
  gene at k = 40: 0.82-0.91 (observed), 0.77-0.82 (null); growth 0.92-0.94. The refit AUC correlates
  negatively with that ratio within a run (seed 1, k = 10: -0.31 to -0.78). Whether the shrinkage is slow EM
  convergence or a drift of the resample-move step is not known; it could explain why k matters.
- **growth_d02 under k = 10 has a tight refit null near 0.50** (others: median 0.55), probably because its
  fitted population is narrow. Not checked.

## The classifier matters
All runs use sklearn's MLP with its default early stopping on **validation accuracy** (`stop=acc`), both in the CMC
fits and in the statistic. The feat-traj branch (commit db19a32) reports that under class imbalance this
stops training after about 12 epochs, leaving the network undertrained, and that stopping on validation log-loss
(`stop: loss`) brings CMC to about twice the NPMLE's error on the tracked examples. I have not reproduced that here.
Our statistic has a 1:4 imbalance (the CMC fits 1:16 or 1:8), so it is likely affected: the power reported here is
power *with this classifier*, and `stop=loss` would likely raise it (and change the null, since the fits
would improve). Also, an undertrained classifier is one candidate reason the bd_ssa_tracked shortfall goes
unseen. Re-run the three configs once `stop: loss` is merged before quoting numbers in the paper.

## Run time
Minutes, range over seeds, GitHub runners, 4 worker processes with one BLAS thread each; B = 39, so 40 data sets.
"Test" = all statistics (two per data set) and 40 refits; the base fit is separate.

| example | fit | test k=10 | fit + test | test k=40 | fit + test | test full | fit + test |
|---|---|---|---|---|---|---|---|
| linear | 10-21 | 47-106 | 57-127 | | | | |
| growth_tracked | 4-6 | 7-9 | 11-15 | 22-31 | 26-36 | 92-94 | 98-100 |
| gene | 3-7 | 16-35 | 20-42 | 83-125 | 89-132 | 55-119 | 59-126 |
| bd_ssa_tracked | 29-41 | 27-43 | 56-84 | 104-188 | 133-227 | | |
| tf_sim | 3-7 | 3-7 | 6-13 | 22-24 | 28-30 | 66-109 | 71-117 |
| growth_d005 | 5-11 | 13 | 23-24 | | | 63-132 | 68-142 |
| growth_d02 | 4-7 | 5-11 | 9-18 | | | | |
| bd_b2 | 36-47 | 43-44 | 87-90 | 122-167 | 158-214 | | |
| bd_b4 | 35-50 | 29-44 | 64-94 | | | | |
| tf_egfp | 14-20 | 5-8 | 20-27 | | | | |
| tf_d2egfp | 9-18 | 4-8 | 13-26 | | | | |

No-refit statistics cost 3-35 s each. A full refit costs roughly 10-25 fits of wall time on 4 cores. It was not run for
bd_* (a fit takes 30-50 min, so 40 refits would be near or over the 350-minute job limit) or linear: splitting
the bootstrap across jobs would be needed.

## Recommendation
Use the full-refit bootstrap, ranking the reported fit's own statistic, and quote the warm-start version only as a
cheap screen. Do not use the no-refit null. Before the paper: rerun with `stop: loss`; more data sets per example
for calibration; B of at least 99 (p-value floor 0.025 leaves no resolution below 5%); milder misspecification (e.g.
growth delta 0.001) to find where power starts.
