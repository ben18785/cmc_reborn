# `stop: loss` on the v3 examples (config/stoploss.yaml, run 46615527341; results_stoploss/report/report.md)

171 fits (19 examples, 3 seeds, arms mlp_loss, mlp_loss_bal, mlp_loss_warm), against the iter_mlp reruns in
results_stability (same seeds; data equal to within floating-point rounding, 2e-15 relative, checked for all 57 files). Second-half median data ED unless said.

- Synthetic examples: every arm lowers data ED (median) on every one whose plain fit was off the floor, typically
  3-10x; gene_n8000 and gene_n32000 were already at the floor. ESS after reweighting rises to 0.95-0.99
  (mlp_loss, mlp_loss_bal). Plain CMC was too narrow on linear (fitted/true sd 0.63-0.69); now 0.92-1.00.
- Balance: best or tied on most tracked examples (growth, bd_ssa, tf_ssa_sim), and the steadiest of the three arms on
  them; no extra cost on the recorded times.
- theta ED gets worse on gene, gene_n2000 and bd_ssa although data ED improves: gene 0.006-0.010 to 0.041-0.059,
  fitted/true sd 0.95-1.09 to 1.44-1.58, concentrated in parameters 4-6. Plain iter_mlp reaches the same place at
  n = 32000 (0.037-0.041, 1.46-1.48), as do bb_mlp and, with wider spread, npmle. So the plain n <= 2000 fit's good
  theta ED looks like under-fitting offsetting a population that the data do not pin down (interpretation).
- Warm start: mixed. Best theta ED on feedback_ssa_tracked (0.063-0.108) and feedback_ssa; lower ESS on
  tracked examples (0.67-0.85) and worse on real data.
- Real transfection: all arms are worse or no better than plain on the second-half median (egfp 0.19-0.23 plain, 0.30-0.46
  balanced; d2egfp 0.49-0.58 vs 0.68-0.88; ssa_egfp 0.035-0.065 vs 0.073-0.096). The flag fires for all of them
  already, plain included, and final-sweep values swing widely (3 seeds).
- Minutes include runner noise.
