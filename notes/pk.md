# Population PK with sparse, irregular designs and covariates (branch `feat-pk`)

Item 5 of the plan: CMC for individuals that each have their own design (dose, sampling times,
covariates), on simulated data with known truth and on the public warfarin PK data.

## Design-conditioned CMC by pairing (`cmc.infer.iterate_designs`)

`iterate_blocks` assumes every individual of a block is measured at the same outputs. With
per-individual designs there are no such blocks, so there is a separate path, `iterate_designs`
(the old path is untouched; one new `Settings` field, `balance`, default off, used only here; the
matching `ClassifierRatio(balance=...)` defaults to the old behaviour).

- Every simulation borrows the design d_j = (dose, covariates, sampling times) of a uniformly drawn
  real individual j. The classifier separates data from simulations on (design, observations)
  jointly: log dose, log(WT/70), then for each of the K sample slots (time-sorted, padded to the
  largest number of samples): a mask, log1p(time), asinh(concentration per 100 mg) (zeros where
  padded) (`PKModel.design_features`).
- Data and simulations then share the same (empirical) design distribution, so the joint ratio is
  p_data(d, y) / p_sim(d, y) = p_data(y | d) / p_sim(y | d), the per-design EM ratio, at every observed
  design. This requires designs that do not depend on the parameters: fixed or covariate-driven
  dosing and sampling (warfarin: 1.5 mg/kg, a fixed protocol), not response-adaptive dosing or
  sampling (e.g. therapeutic drug monitoring, where later doses depend on earlier concentrations).
- The EM multiplier of particle k is the average of the estimated ratio over M = `n_reps`
  simulations of k at independently drawn designs, an unbiased estimate of
  (1/n) sum_j E[r(d_j, y) | eta_k, d_j], whose exact counterpart is the EM multiplier
  (1/n) sum_i p(y_i | eta_k, d_i) / p_w(y_i | d_i).
- Each design typically appears once in the data, so the classifier learns p_data(y | d) only through
  its smoothness across designs (the dose normalisation and the explicit times help).
- `ratio: exact` replaces the classifier by that exact EM multiplier (an oracle with the same particle
  machinery: Liu-West resample-move after every update).

Files: `cmc/pk.py` (model, designs, closed form, exact likelihoods, energy score, VPC helpers, NPMLE
adapter), `cmc/infer.py` (`iterate_designs`), `workflow/pk.smk` (rules, included by the Snakefile;
examples `pk_*`), `workflow/scripts/{make_data_pk,fit_pk,pk_nlme_csv,fit_nlmixr2_pk.R,pk_score,pk_report,warfarin_csv.R}`,
`config/pk.yaml`, `tests/test_pk.py`.

## Model

One-compartment, first-order absorption with lag, single oral dose; closed form (stable symmetric
form for ka ~ k and flip-flop). eta = log(ka, CL, V, tlag) of a 70 kg individual, nonparametric
population Q; log CL_i = eta_CL + beta_CL log(WT_i/70), log V_i = eta_V + beta_V log(WT_i/70).
Combined error y = C + sqrt(a^2 + b^2 C^2) eps. p = 4: the lag is needed for warfarin (concentrations
of 0 at 0.5 h in 4 subjects, 0.6 mg/L at 1.5 h in another while 13.8 at 6 h).

## Covariate effects: estimating beta

beta enters every individual's parameters, so it is a population-level parameter outside the
nonparametric Q. It is estimated by an outer profile over a 5 x 5 grid
(beta_CL in {0, 0.4, 0.8, 1.2, 1.6}, beta_V in {0.2, 0.6, 1.0, 1.4, 1.8}; truth 0.75 / 1 is off grid
for beta_CL):

- CMC: one run at (0.75, 1), then a warm-started run at each grid point, scored by the energy score
  (Gneiting & Raftery 2007) of the fitted predictive distribution at each individual's own design,
  averaged over individuals (asinh scale). Why this objective: it is simulation-only (no
  likelihood), strictly proper (the true (Q, beta) minimises its expectation), and it is computed per
  design, so it needs no repeated designs and no extra classifier; common random numbers across grid
  points. A held-out classifier log-loss was the alternative; with 32 individuals and unique designs a
  classifier trained on half of them is far noisier than a per-individual score. The score is
  in-sample (Q was fitted to the same individuals), like a profile likelihood; with beta 2-d the
  optimism is small. beta-hat = minimum of a quadratic surface fitted to the 25 scores (grid
  minimum if not convex or outside the grid); final run there.
- NPMLE: profile log-likelihood on the same grid, then Nelder-Mead.
- Standard-practice baseline: beta fixed at (0.75, 1) (`cmc_allo`, `npmle_allo`).

Residual error (a, b): on synthetic data every method is given the truth (nlmixr2 with `fix()`). On
the real data the exact NPMLE estimates it (profiled with beta), CMC uses the NPMLE's estimate (a
stated shortcut: CMC alone has no likelihood for a, b; it could be profiled like beta), nlmixr2
estimates its own.

## Data

`data/warfarin/` (README: URL, pinned commit, SHA-256, GPL >= 3 licence): PK rows of
nlmixr2data::warfarin, fetched and converted by rule `warfarin_csv` (committed CSV).

## Runs (GitHub Actions, `experiments.yml`, config/pk.yaml)

| run | what |
|---|---|
| 46458015810 | first subset (pk_sparse_n32, pk_warfarin, seed 1): plain CMC failed (below); superseded |
| 46462807733 | tuning round, CMC variants `v_*` (beta fixed) on pk_sparse_n32/n100, pk_warfarin, 2 seeds |
| 46492625733 | full run: 9 examples x main methods x 2 seeds (one nlmixr2 failure, rerun below) |
| 46532915575 | rerun of pk_sparse_n32 / nlmixr2 / seed 2 after a branch-free rewrite of the relaxation term (rxode2 error "parameter(s) required for solving: rel"; the other nlmixr2 fits used the version with the if-branch, numerically identical away from tau = 0) |
| 46533048005 | `cmc_allo_sharp` on the bimodal examples |

Results: `results_pk/` (fits, data, external); report `results_pk/report/` (rule `pk_report` in
workflow/diagnostics.smk): report.md, vpc_warfarin.png, vpc_sim.png, profiles.png, pop_warfarin.png,
bimodal.png, traces.png. Tests: tests/test_pk.py (design pairing shapes/padding, closed form vs ODE incl.
ka = k and flip-flop, per-individual and matrix likelihoods, warfarin CSV, energy score, VPC helper,
iterate_designs exact/MLP/balanced paths, EM monotonicity of the exact path, NPMLE adapter, balanced
classifier offset); they pass on the `tests` workflow.

**Caveat (classifier training).** Every CMC fit here uses scikit-learn's MLP early stopping on
*validation accuracy* (stop=acc, the default in `ratio.ClassifierRatio`). With strong class imbalance
the accuracy plateaus at once and training stops after about a dozen epochs, so the net is undertrained
(found on branch feat-traj, which adds `stop: loss`, validation log-loss). The design-paired classifier
on (design, y) with 32-300 data rows is where undertraining should hurt most; the class balancing below
probably helps partly through this (balanced classes make accuracy informative). Rerunning with
`stop: loss` is the obvious next step.

## What it took to make CMC work here (tuning round, beta fixed)

Plain design-paired CMC (v3-style: MLP, 8000 training sims against n data rows, rejuvenation after every
update) failed badly: pk_sparse_n32 theta ED 4.6 (exact-EM oracle 0.21), warfarin energy score 0.91-1.08
(oracle 0.54), the population drifting sweep by sweep (log CL mean -2.25 -> -2.86, sd of log V
0.89 -> 0.15) with ESS ~ 0.9 and nothing clipped: a slow, systematic drift, not collapse. Variants
(theta ED, pk_sparse_n32 / pk_sparse_n100, seeds 1/2; warfarin energy score):

| variant | sparse_n32 | sparse_n100 | warfarin ES |
|---|---|---|---|
| SA only | 4.72 / 5.35 | 2.32 / 2.14 | 1.15 / 1.10 |
| SA + residual features | 2.27 / 0.21 | 0.47 / 1.02 | 0.64 / 0.65 |
| SA + balanced classes | 1.00 / 0.41 | 0.23 / 0.26 | 0.54 / 0.55 |
| SA + balanced + residual | 0.31 / 0.09 | 0.09 / 0.12 | 0.56 / 0.57 |
| SA + balanced + residual + coarsening 0.1 (**chosen**) | 0.30 / 0.06 | 0.08 / 0.10 | 0.54 / 0.56 |
| same, small net (16 units, alpha 0.1) | 1.52 / 1.53 | 1.15 / 1.13 | 0.61 / 0.61 |
| exact-EM oracle (no SA) | 0.21 / 0.05 | - | 0.54 / 0.54 |

Class balance (data rows weighted n_sim / n_data, offset 0; `Settings.balance`) is the decisive change;
residual features (asinh concentration minus that of a reference curve for the same design: a fixed
function of the design, so still a bijection, `PKModel(features="resid")`) are the second. SA = step
(50 / sweep)^0.7 after 50 sweeps, last 100 of 200 sweeps pooled.

## Results: synthetic data (2 seeds each; means over seeds; per-seed table in report.md)

theta ED = energy distance between fitted and true populations of individual log(ka, CL, V, tlag) over
the data's weights (beta and eta together), scaled by the true sd; CL,V ED the same for (log CL, log V).

| example | CMC beta fixed | CMC beta profiled | CMC exact oracle | NPMLE fixed | NPMLE profiled | nlmixr2 SAEM |
|---|---|---|---|---|---|---|
| shared n32 | 0.093 | 0.094 | 0.050 | 0.060 | 0.057 | 0.021 |
| shared n100 | 0.018 | 0.024 | | 0.030 | 0.027 | 0.019 |
| shared n300 | 0.016 | 0.020 | | 0.014 | 0.016 | 0.015 |
| sparse n32 | 0.176 | 0.187 | 0.132 | 1.507 | 0.785 | 0.152 |
| sparse n100 | 0.089 | 0.094 | | 0.187 | 0.135 | 0.104 |
| sparse n300 | 0.037 | 0.033 | | 0.066 | 0.149 | 0.033 |
| bimodal n100 | 0.071 | 0.093 | | 0.204 | 0.385 | 0.141 |
| bimodal n300 | 0.029 | 0.038 | | 0.109 | 0.083 | 0.016 |

(CL,V) ED is 0.003-0.04 for every method and setting (report.md). The NPMLE's large 4-d ED on sparse
designs is its discreteness: with most warfarin-like designs sampled only from 24 h, ka and tlag are
barely identified and the NPMLE puts atoms at extreme ka / tlag (seed 1 of sparse_n32: 2.8). CMC's
Liu-West jitter and pooling smooth the population, which this metric rewards; at the data level (energy
score relative to the truth's, VPC error) all methods are within noise of each other (dES -0.02 to
+0.04; VPC coverage of the observed 10/50/90% quantiles 0.6-1.0).

beta (truth 0.75, 1.0), RMSE over the 16 synthetic fits per method (bias in brackets):

| | beta_CL | beta_V |
|---|---|---|
| CMC, energy-score profile | 0.12 (+0.00) | 0.13 (+0.02) |
| NPMLE, profile likelihood | 0.24 (-0.02) | 0.28 (-0.03) |
| nlmixr2 SAEM (Gaussian NLME) | 0.11 (-0.03) | 0.08 (+0.02) |

By n (CMC / nlmixr2): beta_CL RMSE 0.13 / 0.16 (n 32), 0.14 / 0.10 (100), 0.10 / 0.09 (300); beta_V
0.25 / 0.14, 0.06 / 0.05, 0.03 / 0.03. The NPMLE profile is the noisiest: its profile likelihood over
beta is flat and the adaptive grid's randomness moves its maximum (shared_n32: (0.39, 0.60) and
(0.80, 0.20); warfarin, same data, two grid seeds: (1.10, 1.10) and (1.29, 1.62)). The CMC
energy-score surface is smooth enough for the quadratic fit (profiles.png), at a cost: 25 warm runs
make profiled CMC take 17-77 min against 1-7 min with beta fixed (NPMLE 0.1-40 min, nlmixr2 < 1 min).

**Bimodal CL** (poor / extensive metabolisers, modes at log CL -2.45 / -1.55, sd 0.12, 50/50). Share of
the fitted population below log CL = -2 (truth 0.5) and in the gap |log CL + 2| < 0.15 (truth 0.01),
seeds 1 / 2:

| | n = 100: low share | gap | n = 300: low share | gap |
|---|---|---|---|---|
| CMC (chosen settings) | 0.54 / 0.39 | 0.16 / 0.21 | 0.48 / 0.52 | 0.13 / 0.15 |
| CMC sharp (shrink 0.99, resample at low ESS, no coarsening) | 0.41 / 0.49 | 0.03 / 0.06 | 0.27 / 0.67 | 0.01 / 0.02 |
| NPMLE, beta profiled | 0.50 / 0.41 | 0.01 / 0.02 | 0.43 / 0.54 | 0.00 / 0.01 |
| nlmixr2 SAEM | 0.48 / 0.40 | 0.27 / 0.26 | 0.47 / 0.49 | 0.27 / 0.26 |

The NPMLE resolves the two modes; Gaussian NLME cannot (one broad mode); the chosen CMC shows two bumps
but fills the gap (jitter after every update, coarsening and pooling all blur); sharp CMC separates the
modes but its mode weights wander (0.27 / 0.67 at n = 300) and its theta ED is worse (0.05-0.23). The
4-d energy distance hardly sees bimodality (nlmixr2 has the best theta ED at n = 300, 0.016), nor do
concentration VPCs (all methods fit the data equally well, vpc_sim.png): a CL mixture of this
separation is a weak signal in the concentrations of 100-300 individuals when ka, V, tlag vary too.

## Results: warfarin (32 subjects, 251 concentrations; seed 1 median [10%, 90%] / seed 2 median)

| method | CL (L/h) | V (L) | ka (1/h) | tlag (h) | beta_CL | beta_V | a (mg/L), b |
|---|---|---|---|---|---|---|---|
| CMC, beta 0.75 / 1 | 0.124 [0.101, 0.158] / 0.125 | 8.13 [7.01, 9.47] / 8.22 | 1.68 [0.63, 5.2] / 1.95 | 0.50 [0.14, 1.75] / 0.51 | 0.75 | 1.00 | from NPMLE |
| CMC, beta profiled | 0.124 [0.102, 0.155] / 0.125 | 8.16 [7.11, 9.28] / 8.26 | 1.65 [0.69, 3.6] / 1.82 | 0.51 [0.13, 1.83] / 0.51 | 0.74 / 0.65 | 0.70 / 0.70 | from NPMLE |
| exact-EM oracle, beta 0.75 / 1 | 0.125 [0.101, 0.193] / 0.126 | 8.07 [6.68, 9.98] / 8.10 | 1.18 [0.46, 3.1] / 1.16 | 0.59 [0.23, 1.61] / 0.65 | 0.75 | 1.00 | from NPMLE |
| NPMLE, beta 0.75 / 1 | 0.120 [0.107, 0.201] / 0.119 | 7.93 [6.77, 10.3] / 7.98 | 1.29 [0.26, 2.5] / 1.10 | 0.68 [0.06, 1.83] / 0.51 | 0.75 | 1.00 | 0.27-0.30, 0.065 |
| NPMLE, beta profiled | 0.118 [0.106, 0.209] / 0.119 | 8.11 [6.44, 10.2] / 7.59 | 0.81 [0.26, 5.9] / 0.99 | 0.23 [0.12, 2.38] / 0.33 | 1.10 / 1.29 | 1.10 / 1.62 | 0.28-0.33, 0.064-0.067 |
| nlmixr2 SAEM | 0.133 [0.097, 0.183] / 0.131 | 8.06 [7.00, 9.28] / 8.03 | 1.45 [0.61, 3.3] / 1.98 | 0.79 [0.34, 1.90] / 0.92 | 0.61 / 0.61 | 0.86 / 0.85 | 0.38-0.39, 0.098-0.102 |

All methods agree on typical CL (0.12-0.13 L/h at 70 kg) and V (about 8 L), in line with published
warfarin analyses; ka and tlag are uncertain (most subjects have no absorption-phase samples). The
data-level fit is similar (energy score 0.536-0.56; the profiled NPMLE, whose beta is extreme,
0.59-0.61). VPC coverage of the observed quantiles: oracle / NPMLE 0.92-1.00, nlmixr2 0.83, CMC
0.75-0.83 (CMC's simulated quantile bands are slightly wide at early times; vpc_warfarin.png). beta on
32 subjects is poorly determined (CMC 0.65-0.74 / 0.70, nlmixr2 0.61 / 0.86, NPMLE profile 1.1-1.3 /
1.1-1.6), all compatible with the allometric 0.75 / 1 given the RMSEs above. CMC's diagnostics are
healthy on warfarin (ESS after reweighting 0.99 N, no clipping): no sign of the misspecification that
destabilised transfection.

## Where it struggles

- Small n with unique designs: at n = 32 the ratio is learned from 32 points, one per design. Plain CMC
  drifted away; with balance + residual features + SA it matches the oracle and nlmixr2 on sparse
  designs (theta ED 0.18 vs 0.13 / 0.15) but is worse on the rich shared design (0.09 vs 0.05 / 0.02),
  where the exact likelihood uses 13 samples per individual that a classifier trained on 32 rows cannot
  exploit. Seed-to-seed variation at n = 32 is large for every method.
- The classifier and stabilisation choices matter a lot (tuning table); a small net was bad, and
  stop=acc (above) is a likely remaining handicap.
- Sharp multimodal populations: the smoothing that stabilises CMC blurs the modes; less smoothing
  separates them but makes the mode weights unstable.
- Profiling beta costs ~25 CMC runs; the residual error (a, b) was not estimated by CMC (taken from the
  NPMLE on real data).
- NPAG (Pmetrics/PMcore) was not run: the repo's PMcore program is specific to transfection, a PK
  version would need new Rust code, and the exact adaptive-grid NPMLE here is the same estimator.
