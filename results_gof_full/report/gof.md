# Goodness-of-fit test of plain CMC fits (config/gof.yaml)

Statistic: held-out classifier AUC between the data and simulations of the fitted population (mean over
fitted blocks; cmc/gof.py). Null: B parametric-bootstrap data sets from the fitted population, each (and
the observed data) refitted by a few warm-started CMC sweeps (`refit`), or not refitted (`norefit`).
p = (1 + #{null >= observed}) / (B + 1); for ESS the lower tail.

| group | example | seed | AUC obs | refit null median [5%, 95%] | p AUC refit | p AUC norefit | p ESS refit | p ESS norefit | p score sd refit | p DV refit | ESS obs | flag | fit min | gof min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| well specified | growth_tracked | 1 | 0.510 | 0.589 [0.489, 0.669] | 0.800 | 1.000 | 0.775 | 0.775 | 0.700 | 0.925 | 0.852 | no | 6 | 92 |
| well specified | growth_tracked | 2 | 0.494 | 0.594 [0.479, 0.662] | 0.775 | 0.025 | 0.750 | 0.400 | 0.625 | 0.900 | 0.857 | no | 6 | 93 |
| well specified | growth_tracked | 3 | 0.507 | 0.543 [0.485, 0.633] | 0.700 | 0.025 | 0.700 | 0.025 | 0.500 | 0.825 | 0.857 | no | 6 | 94 |
| well specified | gene | 1 | 0.474 | 0.560 [0.482, 0.596] | 0.975 | 1.000 | 0.975 | 0.425 | 0.750 | 0.975 | 0.903 | no | 6 | 99 |
| well specified | gene | 2 | 0.590 | 0.544 [0.489, 0.593] | 0.100 | 0.025 | 0.175 | 0.025 | 0.175 | 0.125 | 0.794 | no | 7 | 119 |
| well specified | gene | 3 | 0.558 | 0.551 [0.496, 0.584] | 0.350 | 0.025 | 0.350 | 0.025 | 0.425 | 0.425 | 0.828 | no | 4 | 55 |
| well specified | tf_sim | 1 | 0.544 | 0.583 [0.488, 0.661] | 0.700 | 0.275 | 0.625 | 0.425 | 0.775 | 0.725 | 0.853 | yes | 5 | 66 |
| well specified | tf_sim | 2 | 0.510 | 0.566 [0.489, 0.642] | 0.775 | 0.025 | 0.625 | 0.025 | 0.800 | 0.725 | 0.865 | yes | 6 | 92 |
| well specified | tf_sim | 3 | 0.512 | 0.539 [0.484, 0.635] | 0.775 | 0.025 | 0.725 | 0.025 | 0.425 | 0.725 | 0.878 | yes | 7 | 109 |
| misspecified | growth_d005 | 1 | 0.955 | 0.609 [0.485, 0.663] | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.022 | yes | 8 | 110 |
| misspecified | growth_d005 | 2 | 0.954 | 0.589 [0.484, 0.677] | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.027 | yes | 10 | 132 |
| misspecified | growth_d005 | 3 | 0.955 | 0.601 [0.481, 0.664] | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.014 | yes | 5 | 63 |

Rejections at 5% (fits rejected / fits tested):

| group | auc refit | ess refit | score_sd refit | dv refit | auc norefit | ess norefit | score_sd norefit | dv norefit |
|---|---|---|---|---|---|---|---|---|
| well specified | 0/9 | 0/9 | 0/9 | 0/9 | 6/9 | 5/9 | 5/9 | 5/9 |
| misspecified | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |

Refit null against no-refit null (AUC; mean over seeds): the shift of the null's median, and the
observed statistic before and after the warm-started refit.

| example | null median refit | null median norefit | obs refit | obs norefit |
|---|---|---|---|---|
| growth_tracked | 0.576 | 0.500 | 0.504 | 0.548 |
| gene | 0.551 | 0.500 | 0.541 | 0.561 |
| tf_sim | 0.563 | 0.500 | 0.522 | 0.555 |
| growth_d005 | 0.600 | 0.500 | 0.955 | 0.954 |

Well-specified AUC p-values (refit null):

| fits | mean | median | min | KS p against U(0,1) |
|---|---|---|---|---|
| 9 | 0.66 | 0.78 | 0.100 | 0.021 |

The fit as reported (statistic of the original fit, no refit) against the full-refit null, AUC:

| example | p, seeds in order | rejected |
|---|---|---|
| growth_tracked | 0.975, 0.675, 0.025 | 1/3 |
| gene | 0.925, 0.100, 0.025 | 1/3 |
| tf_sim | 0.825, 0.450, 0.225 | 0/3 |
| growth_d005 | 0.025, 0.025, 0.025 | 3/3 |

Run time (minutes, range over seeds; 4 worker processes, one BLAS thread each). one refit / one statistic:
mean time of a single data set's refit plus its statistic, and of the statistic alone.

| example | fit | test | fit + test | one refit | one statistic |
|---|---|---|---|---|---|
| growth_tracked | 6-6 | 92-94 | 98-100 | 9.2 | 0.06 |
| gene | 4-7 | 55-119 | 59-126 | 8.9 | 0.18 |
| tf_sim | 5-7 | 66-109 | 71-117 | 8.8 | 0.05 |
| growth_d005 | 5-10 | 63-132 | 68-142 | 9.9 | 0.07 |
