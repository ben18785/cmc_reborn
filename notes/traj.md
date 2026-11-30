# Trajectory features and the classifier's early stopping (branch `feat-traj`, `config/traj.yaml`)

## Question
On tracked data plain CMC under-fits the spread between cells. In v3, bd_ssa_tracked gave a data ED of
0.025-0.049 against 0.004-0.008 for the NPMLE, and a Fano factor of X1 of about 12 against 18 in the
data. The hypothesis was that the raw time points are highly correlated, so the MLP learns the mean
difference but not the spread difference. Two injective feature maps were tested (`features` option,
cmc/ratio.py `traj_features`):
- `incr`: first value and increments per series. This is an invertible linear map.
- `raw+summ`: raw plus per-series summaries (mean level, mean and variance of the increments, mean log
  ratio to series 1).

## Code
- `cmc/ratio.py`: `traj_features`, `incr_inverse`, and the `features`/`layout` arguments of
  `ClassifierRatio` and `make_ratio`. The map is applied after log1p and before coarsening, identically
  to data, simulations and evaluation points.
  - New `stop` option for the mlp: `acc` is sklearn's default and the old behaviour; `loss` stops early
    on validation log-loss and keeps the best epoch.
- `cmc/models.py`: `Model.series_layout(cols)` returns `(n_times, n_series)`, read time-major. The
  default is a single time, which falls back to raw.
  - SSAModel: `n_obs` series.
  - GrowthFactor: (log R, log P) for one dose; otherwise a single time.
  - Transfection: one series.
- `cmc/infer.py` `Settings`:
  - `features`: `raw` is the default, and `""` still works; `pcaK` is unchanged; `incr`, `raw+summ`.
  - `stop`: `acc` is the default.
  - Both are threaded through `workflow/scripts/fit.py`.
- `tests/test_traj_features.py` covers:
  - `incr` is invertible and linear.
  - Summaries, and the fallback to raw for a single time.
  - `raw` is bit-identical to the old classifier and the old iteration.
  - Layouts.
  - `stop=loss` learns a spread difference.

  54 tests pass on Actions.
- Classifier-only check:
  - `workflow/scripts/classcheck.py`, rule `classcheck` (Snakefile).
  - `experiments.yml` `task=classcheck`.
  - Report: `workflow/scripts/traj_report.py`, rule `traj_report` (workflow/diagnostics.smk).
- A CNN was not built: the classifier check shows that training, not the representation, is the
  bottleneck. Once training is fixed, raw features match the quadratic-logistic reference (see below).

Runs:
- 46456622903 and 46459469726: classcheck.
- 46456954809: fits for raw, incr, raw+summ and npmle; 48 jobs, all succeeded.
- 46484725941: `iter_mlp_loss`; 12 jobs, all succeeded. Its `summarise` job failed as expected on a
  subset config.

Results are in `results_traj/`. The report is `results_traj/report/report.md`, with figures
`results_traj/report/traces.png` and `results_traj/report/fit_vs_data.png`.

## 1. Classifier only (no CMC)
Setup:
- Data: 2000 (tf: 2565) cells from the true population.
- Pushforward: n_fit cells (bd 16000, others 32000) from the same population, with log-parameter
  deviations shrunk by a factor (1 - s).
- Scores: held-out AUC and the Jeffreys estimate E_data[log r] - E_push[log r], mean of 3 reps.
- Optimum for reference: for a 1-d Gaussian, the best possible AUC is about 0.57 at s = 0.2 and 0.61
  at s = 0.3.

AUC; Jeffreys in brackets. For growth, block 1 (dose 10) is shown; block 0 is similar.

| example | s | raw | incr | raw+summ | raw, stop loss | raw+summ, stop loss | logistic2 |
|---|---|---|---|---|---|---|---|
| bd_ssa_tracked | 0.2 | 0.531 (0.08) | 0.482 (-0.03) | 0.518 (0.04) | 0.588 (0.18) | 0.587 (0.18) | 0.593 (0.20) |
| bd_ssa_tracked | 0.3 | 0.646 (0.45) | 0.612 (0.33) | 0.640 (0.40) | 0.649 (0.46) | 0.648 (0.46) | 0.649 (0.48) |
| growth_tracked | 0.2 | 0.452 (-0.08) | 0.479 (-0.04) | 0.540 (0.08) | 0.583 (0.15) | 0.579 (0.15) | 0.586 (0.16) |
| growth_tracked | 0.3 | 0.644 (0.43) | 0.577 (0.26) | 0.643 (0.46) | 0.646 (0.44) | 0.642 (0.45) | 0.650 (0.45) |
| tf_sim | 0.2 | 0.570 (0.14) | 0.537 (0.07) | 0.517 (0.05) | 0.610 (0.21) | 0.609 (0.21) | 0.597 (0.19) |
| tf_sim | 0.3 | 0.641 (0.46) | 0.602 (0.29) | 0.675 (0.55) | 0.676 (0.57) | 0.676 (0.56) | 0.666 (0.55) |

The s = 0 controls give AUC 0.49-0.51 everywhere.

What this shows:
- The feature maps do not help. `incr` is worse everywhere, and `raw+summ` is about the same as raw.
- With the v3 MLP (sklearn early stopping), a 20% shrink of the spread is often invisible. AUC is
  0.44-0.53, below chance on growth, and the estimated ratio is anti-informative.
- The cause is early stopping on validation accuracy:
  - With classes 1:8 to 1:16, accuracy never beats "always predict simulation".
  - So training stops at the minimum of about 12 epochs and keeps the epoch-1 weights. Most fits
    report exactly 12 epochs.
- Stopping on validation log-loss (`stop: loss`) recovers the quadratic-logistic reference at
  s = 0.2 (AUC 0.58-0.61) on all three examples.

## 2. CMC (v3 settings, 3 seeds)
Data ED ranges are over seeds. "Median" is the median over the second half of the sweeps, which is
more robust than the final sweep because the ED swings from sweep to sweep. Spread is time-averaged:
- bd: Fano factor of X1.
- growth: sd of log P at dose 10.
- tf: sd across cells.

| example | method | final data ED | median data ED | spread fit / data | flag |
|---|---|---|---|---|---|
| bd_ssa_tracked | raw | 0.025-0.049 | 0.042-0.047 | 7.0-10.0 / 10.1-10.6 | 0/3 |
| | incr | 0.023-0.087 | 0.045-0.047 | 6.6-8.1 | 0/3 |
| | raw+summ | 0.026-0.052 | 0.039-0.043 | 6.9-10.4 | 0/3 |
| | raw, stop loss | 0.004-0.024 | 0.010-0.012 | 8.9-10.2 | 0/3 |
| | NPMLE | 0.004-0.014 (floor 0.004-0.011) | | 9.6-10.5 | |
| growth_tracked | raw | 0.016-0.072 | 0.034-0.046 | 0.14-0.18 / 0.18 | 0/3 |
| | incr | 0.005-0.046 | 0.025-0.026 | 0.16-0.19 | 0/3 |
| | raw+summ | 0.032-0.064 | 0.041-0.043 | 0.16-0.18 | 0/3 |
| | raw, stop loss | 0.006-0.013 | 0.010-0.014 | 0.18 | 0/3 |
| | NPMLE | 0.005-0.007 (floor 0.004-0.006) | | 0.19 | |
| tf_sim | raw | 0.044-0.551 | 0.056-0.074 | 0.89-1.22 / 1.02-1.06 | 3/3 |
| | incr | 0.094-0.107 | 0.045-0.074 | 0.81-1.14 | 0/3 |
| | raw+summ | 0.025-0.066 | 0.056-0.083 | 0.94-1.07 | 2/3 |
| | raw, stop loss | 0.005-0.010 | 0.012-0.019 | 0.96-1.09 | 2/3 |
| | NPMLE | 0.006-0.011 (floor 0.006-0.008) | | 1.02-1.11 | |
| bd_b4 (misspecified) | raw | 0.082-0.236 | 0.189-0.199 | 11.1-21.6 / 12.5-13.0 | 3/3 |
| | incr | 0.319-0.667 | 0.511-0.556 | 35.7-40.9 | 3/3 |
| | raw+summ | 0.236-0.450 | 0.148-0.181 | 12.8-15.8 | 3/3 |
| | raw, stop loss | 0.125-0.244 | 0.204-0.298 | 12.4-14.1 | 3/3 |
| | NPMLE | 0.118-0.125 | | 10.7-12.7 | |

Notes on the table:
- raw reproduces v3 exactly (bd_ssa_tracked 0.025-0.049), so the default is unchanged.
- The ESS fraction rises from 0.64-0.90 (raw) to 0.95-0.97 with `stop: loss`.
- tf_sim's flag comes from sd log ED (0.84-0.95), as in 4.9. The sweep-to-sweep swing remains even
  though the median fit is now near the NPMLE.

Figure `results_traj/report/fit_vs_data.png` (seed 1):
- With `stop: loss`, the Fano factor of X1 at t = 12 is about 15.5. That compares with raw 12.7,
  incr 13.7, raw+summ 12.0, data 19 and NPMLE 18.5. This is better but not fully closed for this seed.
- `stop: loss` matches the tf_sim quantiles and the growth sd more closely.

## Conclusion
- The feature hypothesis does not hold. Neither `incr` nor `raw+summ` closes the gap, in the
  classifier check or in CMC. `incr` is consistently worse; it is linear-invertible, but the MLP with
  a fixed budget finds it harder.
- The under-spreading comes from the classifier's training. sklearn's early stopping on validation
  accuracy, with imbalanced classes, stops after about 12 epochs. As a result the classifier cannot
  see spread differences of about 20%, and EM stops widening the population once the remaining
  shortfall drops below that threshold.
- Stopping on validation log-loss (`stop: loss`, raw features) brings the median data ED on all three
  well-specified tracked examples to 0.010-0.019, from 0.034-0.074. That is within about 2x of the
  NPMLE and the floor.
- `stop: loss` does not help under misspecification (bd_b4).
- Fits take about 1.5-2x longer: bd 33-42 min against about 29 min.
- Suggested next steps:
  - Make `stop: loss` the default.
  - Rerun the v3 CMC examples, including snapshot ones, to check it does no harm.
  - Check whether it reduces the transfection swing together with SA + coarsening.
