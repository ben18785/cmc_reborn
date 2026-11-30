# Population PK with sparse, irregular designs and covariates (branch `feat-pk`)

Item 5 of the plan: CMC for individuals that each have their own design (dose, sampling times,
covariates), on simulated data with known truth and on the public warfarin PK data.

## Design-conditioned CMC by pairing (`cmc.infer.iterate_designs`)

`iterate_blocks` assumes every individual of a block is measured at the same outputs. With
per-individual designs there are no such blocks, so there is a separate path, `iterate_designs`
(the old path is untouched; new `Settings` fields: none).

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
