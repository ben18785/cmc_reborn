# Scaling studies: individuals (n), parameters (p), outputs (d)

Branch `feat-scale`, `config/scale.yaml`, run 46457599046 (150 fits, 150 succeeded; only the expected
`summarise` job failed). Full tables, figures: `results_scale/report/` (rule `scale_report`,
`workflow/diagnostics.smk`; locally `snakemake results_scale/report/report.md -s workflow/diagnostics.smk
--cores 1 -f --config python=<venv python>`). Values below are means over 3 seeds; ranges are in the report.

**Read first: every CMC fit here uses `stop=acc`**, sklearn's MLP early stopping on validation *accuracy*.
The feat-traj agent (branch feat-traj, db19a32) reports that with class imbalance this stops training after
about 12 epochs, and that `stop: loss` brings CMC to within about 2x of the NPMLE on the tracked examples.
Degradation of the MLP fits below may therefore partly be undertraining. It was not tested here. The imbalance
is worst at small n (50 cells against 32,000 simulations). The fish fits use logistic bins and are unaffected.

## Design
- CMC settings are v3's, unchanged (80k particles, 32k training simulations, 40 sweeps). Anchors (gene n = 2000,
  p = 5 / 6, full fish) are read from results_v3. For the CMC anchors, v3 and the later results_stability rerun
  (gene_n2000, linear_bayes, fish_sim, fish_real) agree exactly, so v3 numbers stand for the current code.
- n: gene with 50-1000 cells per block (8 blocks); fish real 25% / 50% (a different subset per seed); fish_sim
  24 / 48 per block. Bayes was not rerun on fish (Gaussian population misspecified).
- p: linear, 24 blocks, d = 2p/5 outputs. The map from population mean and covariance to block moments has full
  rank (15, 55, 210) and condition number 7-9 at every p, so both are identified. Gene with 6 genes: p = 12.
- d: 10 / 30 / 100 genes driven by 2 modules, p = 4 throughout.
- 150 fits: 84 (n) + 30 (p) + 36 (d).
- Small code change needed for `iter_mlp_pca8`: PCA features on counts are now computed on log1p counts
  (previously log1p was applied to the component scores, giving NaN). Everything else defaults to old behaviour.

## Metrics
theta ED is prior-scaled and not comparable across p. marg. ED is the mean 1-d ED of the marginals in true sds,
which is comparable. Sampling floors: theta ED 0.0004-0.002, marg. ED 0.001-0.003. The data ED is in-sample and is
a V-statistic, biased upward by order 1/n, so compare it with the floor at the same n, not across n; overfitting
puts it below the floor.

## Item 6: few individuals
Gene, theta ED / coverage of population means and sds (of 18 = 6 parameters x 3 seeds, not independent):

| n per block | CMC | CMC bootstrap | NPMLE | Gaussian Bayes | boot. means, sds | Bayes means, sds | width boot. / Bayes |
|---|---|---|---|---|---|---|---|
| 50 | 0.411 | 0.392 | 0.243 | 0.044 | 8, 6 | 15, 18 | 1.01 / 1.01 |
| 100 | 0.227 | 0.233 | 0.185 | 0.017 | 8, 3 | 15, 16 | 0.80 / 0.72 |
| 300 | 0.057 | 0.055 | 0.150 | 0.014 | 8, 7 | 16, 13 | 0.53 / 0.45 |
| 1000 | 0.015 | 0.009 | 0.077 | 0.005 | 17, 5 | 18, 15 | 0.35 / 0.28 |
| 2000 (v3) | 0.010 | 0.008 | 0.039 | 0.008 | 17, 0 | 18, 9 | 0.28 / 0.23 |

- CMC breaks down below about 300 cells per block: theta ED 0.06 at 300, 0.2-0.4 at 100 and 50, data ED 4-10x its
  floor at every n (NPMLE and Bayes fit to or below the floor). It is far worse than correctly specified Bayes
  (9-13x at n = 50-100, 4x at 300), similar to it at 2000.
- It beats the NPMLE in theta ED from n = 300 up (the NPMLE overfits: sds 2.5x too large at n = 50) and loses below.
- CMC's sds are too small: mean fitted / true sd 0.43, 0.52, 0.67, 0.89 at n = 50, 100, 300, 1000.
- The bootstrap does widen as it should (width of the population mean matches Bayes within 25%) but is centred on
  a biased fit, so means are covered only 8/18 at n = 50-300 and 17/18 from 1000; sds under-cover at every n.
- The stability flag (4.9) is a false positive at small n: ESS fraction 0.10, 0.11, 0.27 at n = 50, 100, 300, so it
  fires 9/9 on correctly specified fits (threshold 0.3), against 0/3 at 1000. It says "unreliable" rather than
  "misspecified", consistently with the above. The flag does not fire on fish at any n.

Fish, theta ED (fish_sim to the truth; fish_real to the full-data NPMLE, which favours the NPMLE):

| fish per block | sim CMC | sim bootstrap | sim NPMLE | real CMC | real bootstrap | real NPMLE |
|---|---|---|---|---|---|---|
| 24 | 0.345 | 0.245 | 0.208 | 0.451 | 0.357 | 0.106 |
| 48 | 0.163 | 0.152 | 0.191 | 0.295 | 0.250 | 0.052 |
| 95 (v3) | 0.111 | 0.104 | 0.158 | 0.215 | 0.226 | 0.004 (self) |

- Degradation is graceful, about 3x over a 4x cut on fish_sim for CMC. CMC's mean is
  below the NPMLE's at 48 and 95 and above it at 24, but the seed ranges overlap at all three, so no ranking. On fish_real part of the distance is the difference between
  the two estimators (0.215 already at full data). Voracious fraction: sim (truth 0.90) CMC
  0.80, 0.88, 0.85 at 24, 48, 95; real 0.72, 0.82, 0.85. Bootstrap intervals widen from [0.76, 0.91] to [0.64, 0.93] (sim).
  Coverage of means is 3/6 at every n on fish_sim. Bins imbalance is not the MLP issue above.
- Cost: CMC takes 4-9 minutes and 1.1e8 simulated block outputs (fish: 9.9e7 full simulations) at every n; it
  does not get cheaper with less data. Bayes takes seconds at n = 50. Bootstrap minutes are summed over replicates
  run 4 at a time (wall about a quarter).

## Item 7: number of parameters

| p | CMC marg. ED | CMC 200k | NPMLE | Bayes | CMC data ED / floor | minutes CMC / 200k / NPMLE / Bayes |
|---|---|---|---|---|---|---|
| linear 5 (v3) | 0.047 | | 0.006 | 0.002 | 0.019 / 0.002 | 18 / - / 129 / 12 |
| linear 10 | 0.030 | | 0.027 | 0.002 | 0.021 / 0.003 | 21 / - / 194 / 19 |
| linear 20 | 0.016 | 0.014 | 0.663 | 0.002 | 0.022 / 0.005 | 27 / 43 / 211 / 42 |
| gene 6 (v3) | 0.033 | | 0.069 | 0.012 | 0.020 / 0.003 | 6 / - / 35 / 4 |
| gene 12 | 0.032 | | 1.161 | 0.027 | 0.024 / 0.005 | 9 / - / 86 / 4 |

- No breakdown of CMC up to p = 20 (linear) or 12 (gene). The plateau above the exact answer stays
  (marg. ED 8-25x Bayes on linear; equal within seeds on gene p = 12). The *fall* with p on linear is not evidence that
  CMC improves with p: the true correlations shrink with p (rms 0.20, 0.15, 0.10; fresh population each p) and each
  cell reports more outputs (d = 2, 4, 8) at a fixed number of blocks. The shortfall is a spread bias:
  fitted / true sd 0.66, 0.73, 0.80 at p = 5, 10, 20. Same remark for the correlation error.
- 200k against 80k particles at p = 20: no clear gain (theta ED 0.016 against 0.019; ranges 0.015-0.018 and
  0.014-0.024 overlap). Particle number is not the limit. Neither are sweeps: theta ED is flat from the first few
  sweeps (traces.png) and, if anything, rises (about 0.01 at sweep 1 to 0.02). Sweep-to-sweep noise there is 2-3x, as
  large as the differences between p, so single final-sweep values should not be over-read.
- The NPMLE reference fails at p >= 12 (data ED 0.593 at p = 20, 0.071 on gene p = 12, with fitted sds about 3x too
  large): its adaptive grid, seeded with 4000 prior draws, does not cover the space. max D = 1.000 only certifies
  optimality *on the current grid*. 2/3 runs at p = 10 and 1/3 at p = 20 hit the 240 min limit. So treat it as intractable at p = 20 at
  this grid size; correctly specified Gaussian Bayes is the only valid reference from p = 12 up, and it is a best case.
- Gaussian Bayes covers 30/30 and 60/60 means at p = 10 and 20 (sds 30/30, 58/60), but 29/36 means and 15/36 sds on
  gene p = 12. That chain may not have mixed; not investigated, so do not read gene p = 12 as CMC matching an exact answer.

## Item 8: number of outputs

| d | CMC theta ED | CMC 8 PCs | NPMLE | Bayes | CMC data ED / floor (ratio) | minutes CMC / NPMLE / Bayes |
|---|---|---|---|---|---|---|
| 10 | 0.006 | 0.005 | 0.010 | 0.001 | 0.026 / 0.006 (4.4) | 9 / 106 / 5 |
| 30 | 0.008 | 0.003 | 0.006 | 0.001 | 0.047 / 0.010 (4.7) | 13 / 109 / 10 |
| 100 | 0.006 | 0.004 | 0.002 | 0.001 | 0.070 / 0.017 (4.2) | 31 / 55 / 19 |

- CMC's theta ED does not degrade from d = 10 to 100 (0.006, 0.008, 0.006; seed ranges 0.004-0.009), and the ratio
  of data ED to floor is constant (about 4). But the exact methods improve (NPMLE 0.010 to 0.002) while CMC does not:
  it does not turn extra outputs into accuracy. Its sds are still about 0.84 of the truth at d = 100.
- 8 principal components help or tie on means: theta ED 0.005 / 0.003 / 0.004, about the same at d = 10, ahead at 30
  (ranges 0.002-0.004 against 0.007-0.009) and with touching ranges at 100. The correlation error is worse at 100
  (0.21 against 0.07). No other summary-based competitor exists in the pipeline.
- One NPMLE run at each of d = 10 and 30 hit the 240 min limit.
- Runtime grows only 3.6x for a 10x larger d. Simulated block outputs are the same at each d (1.1e8 blocks).

## Cost
CMC: forward runs (gene 2.6e7, linear 7.7e7, 200k 1.9e8, fish 9.9e7) and simulated block outputs (1.1e8, 3.4e8,
8.0e8, 9.9e7). Bootstrap: 20x. Bayes: likelihood evaluations 1e7 (n = 50) to 4e8 (gene n = 2000), 1.2e9 linear, with
exact likelihoods. NPMLE: 2.2e4-2.8e4 candidate solves and 1e7-1.2e9 likelihood evaluations. These units are not
interchangeable; minutes are the comparable cost (GitHub runners, noisy). In minutes CMC is slower than Gaussian
Bayes everywhere on gene and gene modules and on linear at p <= 10 (21 against 19 at p = 10), and faster than it on linear at p = 20 (27
against 42). The NPMLE cost of the v3 anchors is not in this checkout, so it shows "--". Bayes needs the exact
likelihood, which CMC does not.

## Limits of these results
Three seeds; a single final-sweep snapshot per fit; `stop=acc` throughout; correctly specified data and an exactly
Gaussian population, i.e. the best case for Bayes; linear p trend confounded as above.
