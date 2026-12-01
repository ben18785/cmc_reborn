# Bounded density ratio and classifier variance (branch `feat-ratio`)

Config `config/ratio.yaml` (results `results_ratio/`), report rule `ratio_report` in
`workflow/diagnostics.smk` (`workflow/scripts/ratio_report.py`): `results_ratio/report/report.md`,
`traces_alpha.png`, `traces_var.png`. Unit tests `tests/test_bounded_ratio.py`.

## What was added

- `Settings.ratio_alpha` (default 0 = unchanged): the multiplier uses the alpha-relative ratio
  r_a = p / (a p + (1 - a) q) = r / (a r + 1 - a) (Yamada et al. 2011, 2013), computed from the
  classifier's estimate of log r (`cmc.ratio.relative_log_ratio`). r_a <= 1/a, so the bound replaces
  clipping (the runs set `clip: 1.0e+9`). It is not bounded below (r_a ~ r / (1 - a) as r -> 0).
- `Settings.warm_start` (default False): each refit of block j's MLP starts from its previous weights.
  The input scaler is fitted once, on the (fixed) data, and frozen. sklearn keeps the early-stopping state
  across warm fits; left alone, a refit that never beats the previous fit's validation score restores the
  previous fit's weights. `ClassifierRatio._warm_fit` resets that state (unit-tested).
- `Settings.n_ensemble` (default 1): K classifiers with different seeds (initialisation, early-stopping
  split, minibatch order), same training samples (no bootstrap); their log ratios are averaged.
- History records `frac_ext`: fraction of estimated log ratios with |log r| >= 8 before the alpha transform
  (`frac_clip` is 0 by construction for the unclipped alpha runs).

## What the EM with r_a targets

Write p for the data density, q_G for the pushforward of population G (q_G = sum_i w_i k_i over the
particles, k_i the output density of particle i). The update

    w_i <- w_i E[r_a(y) | theta_i] / sum_k w_k E[r_a(y) | theta_k],   r_a = p / (a p + (1 - a) q_G)

is exactly the EM algorithm for the mixture a p + (1 - a) sum_i w_i k_i whose first component, the data's
own density, is held fixed at weight a. With the exact multiplier each update therefore does not decrease

    L_a(G) = E_p log(a p + (1 - a) q_G),   i.e. does not increase KL(p || a p + (1 - a) q_G),

which is concave in G. Target: the maximiser of L_a. A fixed point has E[r_a | theta] constant on its
support; it is the maximiser if also E[r_a | theta] <= that constant off the support (KKT), which is what
the iteration from full support converges to.

- a -> 0: E_p log q_G, the NPMLE. For a > 0 the target differs from the NPMLE in general.
- Correct model (q_G* = p for some G*): r = 1 => r_a = 1, so G* is a fixed point for every a, and a global
  maximiser (KL = 0 iff q_G = p). The target is unchanged.
- Wrong model: the population that best covers the data once a fraction a of it is explained by the data
  itself (a contamination-type objective). Where p >> q, r_a saturates at 1/a instead of growing like p/q,
  so data the model cannot reach pull less.
- Finite samples: the empirical data have no density, so p is the classifier's smoothed version. As for the
  plain ratio, the statement describes the idealised update; the estimated one inherits classifier bias.

A unit test checks this on a discrete toy (update reaches the KKT point; no perturbation improves L_a; w* is
fixed under a correct model).

## Results

Runs (all 150 fits succeeded; `summarise` fails on subset configs, as expected): 46457986635 (commit
060495d; cancelled part-way, 33 fits kept), 46492473478 (da43366; the 90 alpha fits), 46513272040 (da43366;
the other 27). In the first run every alpha job that started failed at once, because PyYAML reads `1.0e9` as a
string (fixed by `1.0e+9` and a cast in fit.py); no fit kept from that run used the setting.
Full table, with run time and simulator calls per method: `results_ratio/report/report.md`.

Reading the tables. First number: data ED, median over the second half of the sweeps (median of 3 seeds). In
brackets: range over seeds of the final data ED. The final value of an unsettled run is luck (plain eGFP: final
0.026-0.075, but median 0.193 and maximum 3.65), so compare medians. SA methods return pooled sweeps. "Exact":
earlier exact-likelihood fits (iter_exact in `results_tfdiag`: 2nd-half median; NPMLE in `results_misspec`:
final range). Minutes are from shared GitHub runners (same method and example varies up to 2x).

Reproduction: of the 21 default-setting fits that repeat committed ones and were compared, 7 match bit for bit in
every sweep; the other 14 differ by about 1e-15 already at sweep 1 (a different CPU would do this; not
checked) and then drift apart. So the code's defaults are unchanged. A rounding-size difference growing into
different swings also means single plain runs on these examples are not reproducible across machines.

### Item 2: bounded ratio

| example | exact | plain (clip 8) | a=0.05 | a=0.1 | a=0.2 |
|---|---|---|---|---|---|
| tf_sim | 0.004 | 0.069 (0.013-0.309) | 0.058 (0.128-0.167) | 0.058 (0.011-0.160) | 0.050 (0.020-0.124) |
| tf_egfp | 0.010 | 0.193 (0.026-0.075) | 0.223 (0.115-0.597) | 0.226 (0.134-0.496) | 0.202 (0.145-0.262) |
| tf_d2egfp | 0.041 | 0.602 (0.244-0.787) | 0.391 (0.211-0.737) | 0.465 (0.162-0.727) | 0.438 (0.409-1.611) |
| growth_d005 | (0.278-0.287) | 0.322 (0.309-0.345) | 0.317 (0.297-0.322) | 0.314 (0.312-0.380) | 0.312 (0.296-0.322) |
| bd_b4 | (0.118-0.139) | 0.194 (0.082-0.236) | 0.142 (0.151-0.178) | 0.162 (0.094-0.244) | 0.180 (0.139-0.218) |

| example | SA alone (tfdiag5; final = mean) | SA + c=0.1 | SA + a=0.05 | SA + a=0.1 | SA + a=0.2 |
|---|---|---|---|---|---|
| tf_sim | 0.034 (0.027) | 0.037 (0.021-0.045) | 0.032 (0.018-0.031) | 0.032 (0.024-0.037) | 0.028 (0.016-0.030) |
| tf_egfp | 0.123 (0.127) | 0.030 (0.019-0.026) | 0.129 (0.102-0.151) | 0.131 (0.053-0.215) | 0.137 (0.083-0.295) |
| tf_d2egfp | 0.230 (0.182) | 0.117 (0.081-0.105) | 0.241 (0.200-0.275) | 0.251 (0.194-0.282) | 0.254 (0.173-0.237) |
| growth_d005 | not run | 0.310 (0.298-0.312) | 0.312 (0.294-0.306) | 0.308 (0.295-0.304) | 0.306 (0.290-0.324) |
| bd_b4 | not run | 0.112 (0.068-0.088) | 0.159 (0.115-0.151) | 0.163 (0.145-0.171) | 0.172 (0.155-0.202) |

Cost (simulator calls in millions / minutes, range over seeds and, for a, over its three values):

| example | plain | a | SA + c=0.1 | SA + a |
|---|---|---|---|---|
| tf_sim | 12.1 / 4-6 | 12.1 / 4-8 | 24.1 / 11-13 | 24.1 / 6-15 |
| tf_egfp | 12.1 / 14-20 | 12.1 / 11-24 | 24.1 / 15-23 | 24.1 / 23-49 |
| tf_d2egfp | 12.1 / 17-19 | 12.1 / 10-22 | 24.1 / 23-35 | 24.1 / 30-46 |
| growth_d005 | 19.3 / 7-8 | 19.3 / 5-10 | 38.5 / 14-16 | 38.5 / 10-21 |
| bd_b4 | 9.0 / 34-49 | 9.0 / 32-56 | 17.9 / 54-79 | 17.9 / 63-109 |

Exact references: iter_exact 12.1M calls, 22-56 min; NPMLE 7-8 min (growth_d005), 93-250 min (bd_b4), calls not
recorded.

1. Without SA the bounded ratio does not settle the transfection fits (sd log ED 0.91-1.08 on eGFP, 0.66-0.79 on
   d2eGFP); eGFP's median does not improve. d2eGFP's and bd_b4's medians are lower than plain's, but the
   ranges of the final values overlap.
2. With SA it is indistinguishable from SA alone on the three transfection examples and clearly worse than SA +
   c = 0.1 on eGFP (about 4x), d2eGFP (2x) and bd_b4 (1.4-1.5x); equal on growth_d005 and tf_sim. No value of a is
   consistently best. SA alone was not run on growth_d005 and bd_b4, so there a and SA cannot be separated.
3. ESS after reweighting rises (eGFP 0.007 to 0.26-0.46 and bd_b4 0.003 to 0.17-0.36, no SA) as the multiplier is
   capped, without a matching gain in fit. Clipping is 0 by construction. So the flag's ESS and clip criteria lose
   their meaning with a > 0. Raw extreme ratios stay at 0.11-0.25 of all ratios on d2eGFP.
4. Untested interpretation: the bound limits how far an update moves but not where the classifier is wrong; misfit
   points saturate near 1/a, so their ranking is lost. Coarsening instead makes data and simulations overlap.
5. Only the plug-in version was tested (r_a from an estimated r). Fitting r_a directly (data against a mixture of
   data and simulations, or RuLSIF) would regularise the estimate itself and may behave differently.

### Item 3: warm start and ensemble

| example | method | data ED: median [min, max] | final data ED | final θ ED | sd log ED | ESS fraction | clipped | minutes |
|---|---|---|---|---|---|---|---|---|
| tf_sim | plain | 0.069 [0.003, 0.751] | 0.013-0.309 | 0.019-0.074 | 0.93-1.10 | 0.87-0.88 | 0 | 4-6 |
| tf_sim | warm start | 0.022 [0.004, 0.184] | 0.016-0.041 | 0.012-0.021 | 0.73-0.83 | 0.34-0.66 | 0.004-0.060 | 3-8 |
| tf_sim | ensemble 5 | 0.037 [0.007, 0.174] | 0.012-0.143 | 0.026-0.069 | 0.65-0.72 | 0.95-0.96 | 0 | 13-27 |
| tf_sim | SA + c=0.1 | 0.037 [0.008, 0.141] | 0.021-0.045 | 0.030-0.072 | 0.50-0.52 | 0.99 | 0 | 11-13 |
| tf_sim | exact | 0.004 [0.002, 0.016] | 0.003-0.009 | 0.022-0.037 | 0.43-0.45 | 0.07-0.08 | 0 | 44-45 |
| tf_egfp | plain | 0.193 [0.014, 3.652] | 0.026-0.075 | -- | 0.94-1.15 | 0.007-0.008 | 0.07-0.10 | 14-20 |
| tf_egfp | warm start | 0.307 [0.028, 4.854] | 0.078-0.208 | -- | 0.95-1.09 | 0.002 | 0.45-0.55 | 3-5 |
| tf_egfp | ensemble 5 | 0.178 [0.010, 2.638] | 0.106-0.258 | -- | 0.91-1.26 | 0.009-0.014 | 0.01-0.02 | 74-82 |
| linear | plain | 0.018 [0.009, 0.024] | 0.017-0.023 | 0.021-0.027 | 0.16-0.21 | 0.74-0.77 | 0 | 21-23 |
| linear | warm start | 0.003 [0.002, 0.006] | 0.002-0.004 | 0.001-0.002 | 0.19-0.28 | 0.98 | 0 | 12-18 |
| linear | ensemble 5 | 0.017 [0.012, 0.023] | 0.019-0.020 | 0.025-0.030 | 0.11-0.14 | 0.85-0.88 | 0 | 46-101 |
| growth_snapshot | plain | 0.020 [0.006, 0.038] | 0.012-0.024 | 0.230-0.276 | 0.36-0.41 | 0.71-0.73 | 0 | 13-14 |
| growth_snapshot | warm start | 0.004 [0.002, 0.015] | 0.003 | 0.233-0.310 | 0.30-0.58 | 0.96-0.97 | 0 | 8-13 |
| growth_snapshot | ensemble 5 | 0.022 [0.011, 0.032] | 0.016-0.020 | 0.217-0.267 | 0.21-0.29 | 0.87-0.88 | 0 | 44-59 |

Simulator calls: plain, warm start and ensemble are equal on each example (tf 12.1M, linear 64.1M,
growth_snapshot 38.5M); tf_sim SA + c 24.1M. Floors: linear and growth_snapshot 0.002-0.0025, tf_sim 0.006-0.008.

1. Warm start on `linear` and `growth_snapshot`: data ED falls 5x, to the floor, in no more time. The linear gain
   was surprising and was checked. Held-out blocks improve too (0.021-0.024 to 0.002-0.0045, floor 0.002-0.003), so
   it is not fitting the fixed cells. It matches the v3 references (iter_logistic 0.002, NPMLE on linear_bayes
   0.002-0.003). Plain CMC's population is too narrow (seed 1 sds 0.40, 0.64, 0.38, 0.29, 0.49; truth 0.65, 0.86,
   0.62, 0.49, 0.76; warm start 0.64, 0.83, 0.60, 0.50, 0.77). v3's iter_mlp has the same data ED, and the
   ensemble leaves it unchanged, so it is a systematic error of the cold fit, not fit-to-fit variance.
   On growth_snapshot θ ED does not improve (0.233-0.310 against 0.230-0.276; v3 NPMLE 0.70-1.16), so data ED
   says little about θ there.
2. tf_sim: warm start has the lowest median and θ ED of the CMC variants (3 seeds), but the swing is only reduced
   (sd log ED 0.73-0.83; SA + c 0.50) and ESS falls with up to 6% clipped, so the flag could fire on a
   well-specified example. The ensemble reduces the swing (0.65-0.72) at 3-5x the time, with θ ED as plain's on
   every seed. Averaging five fits does not remove the swing, so the hypothesis (optimisation variance passed
   through a full EM step) is only partly supported.
3. tf_egfp: neither helps. Warm start is worse (ESS 0.002, 45-55% clipped). Warm start with SA and coarsening
   was not run.
4. "Warm start" changes three things at once: the initial weights, the input scaler (data only, frozen) and the
   total training the network receives over the sweeps. Which one matters was not tested.
5. Transfection θ ED per sweep in `history` is not usable: two rates are exchangeable and fit.py applies the
   canonical labels only to the final score (some runs show about 5 at the last sweep and 0.01-0.07 final).

### Caveat: early stopping on accuracy (from branch feat-traj, commit db19a32; not reproduced here)
sklearn's early stopping uses validation accuracy. With 1:8-1:16 class imbalance it is reported never to beat
"always simulation", so a cold fit stops at about 12 epochs with near-initial weights; stopping on validation
log-loss (`stop: loss`) reportedly brings CMC within about 2x of the NPMLE on bd_ssa_tracked, growth_tracked and
tf_sim, against about 5x. All results here use accuracy stopping and could change under `stop: loss`.
In particular the classifier variance may partly be that of an undertrained net, and a better-trained net may give
more extreme ratios, which is where a bound could matter more. The warm-start gain (training accumulates over
sweeps), the bias shared by the cold fit and the ensemble, and the exact update's low ESS on tf_sim (0.07 against
0.87 for the MLP) are consistent with undertraining, but do not prove it.

## Recommendation

- The plug-in bounded ratio should not replace coarsening in the fallback: it adds nothing over SA alone on the
  transfection data, is 2-4x worse than SA + c = 0.1 on the real data, and makes the ESS/clip flag
  uninformative. Keep SA + c = 0.1.
- Keep `ratio_alpha` as an off-by-default option; a fair retest would fit r_a directly under `stop: loss`.
- Warm start looks promising for well-specified problems but test it (and its scaler) against `stop: loss`
  first. Not for misspecified data as it stands. The ensemble is not worth its cost.
