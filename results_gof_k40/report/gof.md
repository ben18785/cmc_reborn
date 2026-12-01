# Goodness-of-fit test of plain CMC fits (config/gof.yaml)

Statistic: held-out classifier AUC between the data and simulations of the fitted population (mean over
fitted blocks; cmc/gof.py). Null: B parametric-bootstrap data sets from the fitted population, each (and
the observed data) refitted by a few warm-started CMC sweeps (`refit`), or not refitted (`norefit`).
p = (1 + #{null >= observed}) / (B + 1); for ESS the lower tail.

| group | example | seed | AUC obs | refit null median [5%, 95%] | p AUC refit | p AUC norefit | p ESS refit | p ESS norefit | p score sd refit | p DV refit | ESS obs | flag | fit min | gof min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| well specified | growth_tracked | 1 | 0.669 | 0.561 [0.487, 0.649] | 0.075 | 1.000 | 0.025 | 0.775 | 0.025 | 0.025 | 0.339 | no | 6 | 31 |
| well specified | growth_tracked | 2 | 0.601 | 0.595 [0.483, 0.654] | 0.500 | 0.025 | 0.475 | 0.400 | 0.475 | 0.475 | 0.689 | no | 4 | 22 |
| well specified | growth_tracked | 3 | 0.585 | 0.525 [0.478, 0.634] | 0.325 | 0.025 | 0.350 | 0.025 | 0.375 | 0.325 | 0.754 | no | 4 | 22 |
| well specified | gene | 1 | 0.621 | 0.567 [0.478, 0.603] | 0.025 | 1.000 | 0.050 | 0.425 | 0.050 | 0.050 | 0.693 | no | 7 | 125 |
| well specified | gene | 2 | 0.609 | 0.542 [0.493, 0.584] | 0.025 | 0.025 | 0.050 | 0.025 | 0.050 | 0.025 | 0.756 | no | 5 | 84 |
| well specified | gene | 3 | 0.598 | 0.570 [0.509, 0.593] | 0.025 | 0.025 | 0.200 | 0.025 | 0.225 | 0.100 | 0.763 | no | 5 | 83 |
| well specified | bd_ssa_tracked | 1 | 0.504 | 0.535 [0.475, 0.622] | 0.675 | 0.025 | 0.850 | 0.025 | 0.800 | 0.725 | 0.870 | no | 40 | 148 |
| well specified | bd_ssa_tracked | 2 | 0.524 | 0.524 [0.473, 0.633] | 0.525 | 0.025 | 0.550 | 0.075 | 0.650 | 0.550 | 0.840 | no | 29 | 104 |
| well specified | bd_ssa_tracked | 3 | 0.591 | 0.525 [0.463, 0.635] | 0.275 | 0.175 | 0.250 | 0.475 | 0.350 | 0.250 | 0.754 | no | 38 | 188 |
| well specified | tf_sim | 1 | 0.603 | 0.568 [0.485, 0.638] | 0.375 | 0.500 | 0.125 | 0.225 | 0.500 | 0.350 | 0.690 | yes | 6 | 22 |
| well specified | tf_sim | 2 | 0.602 | 0.586 [0.483, 0.648] | 0.325 | 0.025 | 0.175 | 0.025 | 0.475 | 0.300 | 0.707 | yes | 6 | 24 |
| well specified | tf_sim | 3 | 0.533 | 0.555 [0.495, 0.632] | 0.650 | 0.025 | 0.925 | 0.025 | 0.950 | 0.575 | 0.905 | yes | 6 | 24 |
| misspecified | bd_b2 | 1 | 0.687 | 0.541 [0.480, 0.619] | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.222 | yes | 47 | 167 |
| misspecified | bd_b2 | 2 | 0.688 | 0.503 [0.474, 0.600] | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.085 | yes | 36 | 122 |
| misspecified | bd_b2 | 3 | 0.682 | 0.503 [0.482, 0.609] | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.156 | yes | 45 | 162 |

Rejections at 5% (fits rejected / fits tested):

| group | auc refit | ess refit | score_sd refit | dv refit | auc norefit | ess norefit | score_sd norefit | dv norefit |
|---|---|---|---|---|---|---|---|---|
| well specified | 3/12 | 3/12 | 3/12 | 3/12 | 8/12 | 6/12 | 5/12 | 7/12 |
| misspecified | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |

Refit null against no-refit null (AUC; mean over seeds): the shift of the null's median, and the
observed statistic before and after the warm-started refit.

| example | null median refit | null median norefit | obs refit | obs norefit |
|---|---|---|---|---|
| growth_tracked | 0.560 | 0.500 | 0.618 | 0.548 |
| gene | 0.560 | 0.500 | 0.609 | 0.561 |
| bd_ssa_tracked | 0.528 | 0.501 | 0.539 | 0.551 |
| tf_sim | 0.570 | 0.500 | 0.579 | 0.553 |
| bd_b2 | 0.516 | 0.499 | 0.686 | 0.705 |

Well-specified AUC p-values (refit null):

| fits | mean | median | min | KS p against U(0,1) |
|---|---|---|---|---|
| 12 | 0.32 | 0.33 | 0.025 | 0.125 |

Run time (minutes, range over seeds; 4 worker processes, one BLAS thread each). one refit / one statistic:
mean time of a single data set's refit plus its statistic, and of the statistic alone.

| example | fit | test | fit + test | one refit | one statistic |
|---|---|---|---|---|---|
| growth_tracked | 4-6 | 22-31 | 26-36 | 2.4 | 0.05 |
| gene | 5-7 | 83-125 | 89-132 | 9.5 | 0.20 |
| bd_ssa_tracked | 29-40 | 104-188 | 133-227 | 14.5 | 0.09 |
| tf_sim | 6-6 | 22-24 | 28-30 | 2.2 | 0.05 |
| bd_b2 | 36-47 | 122-167 | 158-214 | 14.8 | 0.10 |
