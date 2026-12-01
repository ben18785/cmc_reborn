# Why plain CMC fails at small n: exact-ratio oracle (config/smalln.yaml, run 46643080832; results_smalln/report/report.md)

48 fits, gene snapshots, n per block 50-1000, 3 seeds, 40 sweeps. Arms iter_exact, iter_mlp, mlp_loss, mlp_loss_bal.
Same particles, kernel and sweeps in all; only the ratio changes.

- The classifier's training is the failure. Exact ratios: no collapse at any n (data ED 0.029-0.042 at n = 50, plain
  0.267-0.404). `stop: loss` gives 0.039-0.073 at n = 50, at or below the replicate floor (0.062-0.108).
- The classifier-free target is too wide: exact sd ratio 1.75-1.94 (n = 50) to 1.45-1.53 (n = 1000), theta ED
  0.112-0.155 to 0.032-0.051. Its data ED at n = 50 is below the floor, i.e. it overfits. Same at n = 32000 in notes/stoploss.md.
- At n = 50-100 the loss-stopped arms have lower theta ED than exact (0.036-0.145 and 0.023-0.136 vs 0.112-0.155 at
  n = 50; overlap across seeds) and sd ratio 1.11-1.39: classifier regularisation acts as smoothing. By n = 1000 they
  match exact (balanced) or sit slightly below (unbalanced).
- Gaussian Bayes (results_scale, feat-scale) is still better: theta ED 0.044 (n = 50), 0.005 (n = 1000), sd ratio near 1.
- Plain CMC's lower theta ED at n = 1000 (0.010-0.023) comes with data ED 0.030-0.043, above the floor: its sd
  passes down through the truth and was about 0.9 when the run stopped.
- Balance: ESS slightly higher, data ED similar; no clear winner here.
- Not fully converged: exact sd still falling at sweep 40 for n = 1000 (1.55 at sweep 30, 1.49 at 40).
