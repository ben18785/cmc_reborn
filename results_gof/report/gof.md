# Goodness-of-fit test of plain CMC fits (config/gof.yaml)

Statistic: held-out classifier AUC between the data and simulations of the fitted population (mean over
fitted blocks; cmc/gof.py). Null: B parametric-bootstrap data sets from the fitted population, each (and
the observed data) refitted by a few warm-started CMC sweeps (`refit`), or not refitted (`norefit`).
p = (1 + #{null >= observed}) / (B + 1); for ESS the lower tail.

| group | example | seed | AUC obs | refit null median [5%, 95%] | p AUC refit | p AUC norefit | p ESS refit | p ESS norefit | p score sd refit | p DV refit | ESS obs | flag | fit min | gof min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| well specified | linear | 1 | 0.563 | 0.528 [0.506, 0.542] | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.836 | no | 15 | 74 |
| well specified | linear | 2 | 0.532 | 0.531 [0.521, 0.542] | 0.450 | 0.025 | 0.800 | 0.025 | 0.975 | 0.575 | 0.876 | no | 21 | 106 |
| well specified | linear | 3 | 0.531 | 0.527 [0.515, 0.545] | 0.400 | 0.025 | 0.550 | 0.025 | 0.750 | 0.300 | 0.872 | no | 10 | 47 |
| well specified | growth_tracked | 1 | 0.514 | 0.566 [0.484, 0.650] | 0.750 | 1.000 | 0.600 | 0.775 | 0.350 | 0.775 | 0.835 | no | 6 | 9 |
| well specified | growth_tracked | 2 | 0.608 | 0.567 [0.479, 0.670] | 0.325 | 0.025 | 0.325 | 0.400 | 0.325 | 0.325 | 0.677 | no | 4 | 7 |
| well specified | growth_tracked | 3 | 0.498 | 0.534 [0.484, 0.628] | 0.750 | 0.025 | 0.650 | 0.025 | 0.450 | 0.875 | 0.852 | no | 5 | 9 |
| well specified | gene | 1 | 0.490 | 0.540 [0.474, 0.602] | 0.850 | 1.000 | 0.725 | 0.425 | 0.725 | 0.875 | 0.895 | no | 7 | 35 |
| well specified | gene | 2 | 0.562 | 0.559 [0.486, 0.582] | 0.450 | 0.025 | 0.500 | 0.025 | 0.475 | 0.425 | 0.828 | no | 3 | 16 |
| well specified | gene | 3 | 0.528 | 0.537 [0.492, 0.589] | 0.550 | 0.025 | 0.525 | 0.025 | 0.525 | 0.575 | 0.872 | no | 6 | 31 |
| well specified | bd_ssa_tracked | 1 | 0.492 | 0.544 [0.482, 0.594] | 0.750 | 0.025 | 0.825 | 0.025 | 0.500 | 0.900 | 0.873 | no | 41 | 39 |
| well specified | bd_ssa_tracked | 2 | 0.535 | 0.528 [0.477, 0.618] | 0.425 | 0.025 | 0.400 | 0.075 | 0.500 | 0.575 | 0.824 | no | 29 | 27 |
| well specified | bd_ssa_tracked | 3 | 0.488 | 0.563 [0.474, 0.642] | 0.800 | 0.175 | 0.825 | 0.475 | 0.675 | 0.800 | 0.865 | no | 41 | 43 |
| well specified | tf_sim | 1 | 0.522 | 0.556 [0.488, 0.646] | 0.750 | 0.025 | 0.750 | 0.425 | 0.575 | 0.700 | 0.892 | yes | 6 | 7 |
| well specified | tf_sim | 2 | 0.553 | 0.548 [0.477, 0.645] | 0.500 | 0.025 | 0.825 | 0.025 | 1.000 | 0.375 | 0.904 | yes | 6 | 7 |
| well specified | tf_sim | 3 | 0.557 | 0.530 [0.497, 0.646] | 0.375 | 0.025 | 0.525 | 0.025 | 0.975 | 0.300 | 0.867 | yes | 3 | 3 |
| misspecified | growth_d005 | 1 | 0.957 | 0.576 [0.483, 0.675] | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.023 | yes | 10 | 13 |
| misspecified | growth_d005 | 2 | 0.955 | 0.553 [0.482, 0.654] | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | yes | 11 | 13 |
| misspecified | growth_d005 | 3 | 0.956 | 0.563 [0.483, 0.658] | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.026 | yes | 11 | 13 |
| misspecified | growth_d02 | 1 | 1.000 | 0.502 [0.491, 0.514] | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.136 | yes | 4 | 5 |
| misspecified | growth_d02 | 2 | 1.000 | 0.498 [0.489, 0.508] | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.195 | yes | 7 | 11 |
| misspecified | growth_d02 | 3 | 1.000 | 0.500 [0.489, 0.509] | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.154 | yes | 5 | 7 |
| misspecified | bd_b2 | 1 | 0.684 | 0.522 [0.476, 0.652] | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.191 | yes | 46 | 44 |
| misspecified | bd_b2 | 2 | 0.686 | 0.567 [0.479, 0.618] | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.322 | yes | 45 | 43 |
| misspecified | bd_b2 | 3 | 0.712 | 0.548 [0.483, 0.609] | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.230 | yes | 44 | 43 |
| misspecified | bd_b4 | 1 | 0.933 | 0.543 [0.482, 0.646] | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.002 | yes | 38 | 36 |
| misspecified | bd_b4 | 2 | 0.929 | 0.571 [0.493, 0.649] | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.002 | yes | 35 | 29 |
| misspecified | bd_b4 | 3 | 0.934 | 0.544 [0.479, 0.620] | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.002 | yes | 50 | 44 |
| real | tf_egfp | 1 | 0.946 | 0.554 [0.480, 0.657] | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.022 | yes | 19 | 8 |
| real | tf_egfp | 2 | 0.928 | 0.542 [0.486, 0.673] | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.013 | yes | 14 | 5 |
| real | tf_egfp | 3 | 0.952 | 0.539 [0.501, 0.635] | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.020 | yes | 20 | 8 |
| real | tf_d2egfp | 1 | 0.994 | 0.584 [0.506, 0.668] | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.000 | yes | 18 | 8 |
| real | tf_d2egfp | 2 | 0.993 | 0.546 [0.497, 0.635] | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.001 | yes | 9 | 4 |
| real | tf_d2egfp | 3 | 0.995 | 0.604 [0.511, 0.709] | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.001 | yes | 9 | 4 |

Rejections at 5% (fits rejected / fits tested):

| group | auc refit | ess refit | score_sd refit | dv refit | auc norefit | ess norefit | score_sd norefit | dv norefit |
|---|---|---|---|---|---|---|---|---|
| well specified | 1/15 | 1/15 | 1/15 | 1/15 | 12/15 | 9/15 | 8/15 | 10/15 |
| misspecified | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| real | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 |

Refit null against no-refit null (AUC; mean over seeds): the shift of the null's median, and the
observed statistic before and after the warm-started refit.

| example | null median refit | null median norefit | obs refit | obs norefit |
|---|---|---|---|---|
| linear | 0.529 | 0.500 | 0.542 | 0.561 |
| growth_tracked | 0.556 | 0.500 | 0.540 | 0.548 |
| gene | 0.546 | 0.500 | 0.526 | 0.561 |
| bd_ssa_tracked | 0.545 | 0.501 | 0.505 | 0.551 |
| tf_sim | 0.544 | 0.501 | 0.544 | 0.560 |
| growth_d005 | 0.564 | 0.500 | 0.956 | 0.954 |
| growth_d02 | 0.500 | 0.500 | 1.000 | 1.000 |
| bd_b2 | 0.545 | 0.499 | 0.694 | 0.705 |
| bd_b4 | 0.553 | 0.501 | 0.932 | 0.930 |
| tf_egfp | 0.545 | 0.499 | 0.942 | 0.930 |
| tf_d2egfp | 0.578 | 0.500 | 0.994 | 0.990 |

Well-specified AUC p-values (refit null):

| fits | mean | median | min | KS p against U(0,1) |
|---|---|---|---|---|
| 15 | 0.54 | 0.50 | 0.025 | 0.227 |

Run time (minutes, range over seeds; 4 worker processes, one BLAS thread each). one refit / one statistic:
mean time of a single data set's refit plus its statistic, and of the statistic alone.

| example | fit | test | fit + test | one refit | one statistic |
|---|---|---|---|---|---|
| linear | 10-21 | 47-106 | 57-127 | 6.9 | 0.58 |
| growth_tracked | 4-6 | 7-9 | 11-15 | 0.7 | 0.05 |
| gene | 3-7 | 16-35 | 20-42 | 2.5 | 0.19 |
| bd_ssa_tracked | 29-41 | 27-43 | 56-84 | 3.5 | 0.09 |
| tf_sim | 3-6 | 3-7 | 6-13 | 0.5 | 0.05 |
| growth_d005 | 10-11 | 13-13 | 23-24 | 1.2 | 0.09 |
| growth_d02 | 4-7 | 5-11 | 9-18 | 0.7 | 0.06 |
| bd_b2 | 44-46 | 43-44 | 87-90 | 4.1 | 0.11 |
| bd_b4 | 35-50 | 29-44 | 64-94 | 3.5 | 0.09 |
| tf_egfp | 14-20 | 5-8 | 20-27 | 0.6 | 0.06 |
| tf_d2egfp | 9-18 | 4-8 | 13-26 | 0.5 | 0.05 |
