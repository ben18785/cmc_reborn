"""Goodness-of-fit test for a converged CMC fit (classifier two-sample statistic, parametric bootstrap).

At the true population of a correctly specified model the data and simulations of the fitted
population have the same distribution, so no classifier can tell them apart. Under misspecification
no population reproduces the data and a classifier separates them (HANDOFF 4.9, 4.10). The test makes
this a calibrated check.

Statistic. Given data blocks y_j (n_j cells each) and a fitted population P (weighted particles):
for each fitted block j, draw m_j = sim_mult * n_j cells i.i.d. from P and simulate their block-j
outputs q_j (one noise draw each). Split data and simulations each into K folds; for each fold, fit
a fresh classifier (the same kind, features and coarsening as the CMC fit) to the other K-1 folds
and score the held-out fold by its estimated log ratio s = log p_data/p_sim, clipped to [-clip, clip].
Every point thus gets an out-of-fold score. Per block:
  auc       the held-out AUC, P(s(y) > s(q)) (ties count 1/2); 0.5 when indistinguishable
  ess       the effective sample size, as a fraction of m_j, of the weights exp(s(q_i)) on the
            simulated cells: one CMC reweighting step at the fitted population, out of sample
  score_sd  the sd of the held-out scores s(y) of the observed cells
  dv        the Donsker-Varadhan bound mean_i s(y_i) - log mean_i exp(s(q_i)) (estimates a lower
            bound on KL(data || fitted pushforward))
The statistic of a fit is the mean of each over the fitted blocks. auc is the primary statistic;
large auc, dv, score_sd and small ess indicate misfit.

Null distribution (parametric bootstrap, `bootstrap_test`). Simulate B replicate data sets of the
observed sizes (each block's cells drawn i.i.d. from P, as the data are assumed i.i.d. from the
population). Each data set z (observed and replicates alike) goes through the same procedure:
  refit null:    P_z = `refit_sweeps` further sweeps of iterated CMC on z, started at P (same
                 settings as the fit, fresh seed); T(z) = statistic(z, P_z). With refit_init="prior"
                 the refit starts from the prior instead, like the fit (full parametric bootstrap)
  no-refit null: T(z) = statistic(z, P) (cheap; ignores that P was fitted to y but not to z, and
                 ignores CMC's own error and Monte Carlo noise)
p-value = (1 + #{b : T(z_b) >= T(y)}) / (B + 1) (lower tail for ess).
"""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
from scipy.special import logsumexp
from scipy.stats import rankdata

from .infer import Settings, iterate_blocks, normalise
from .ratio import ClassifierRatio

STATS = ("auc", "ess", "score_sd", "dv")
LOWER_TAIL = {"ess"}  # small values indicate misfit


def draw_cells(theta, logw, n, rng):
    """n i.i.d. draws from the weighted particles (multinomial, as data cells are i.i.d.)."""
    if logw is None:
        return theta[rng.integers(len(theta), size=n)]
    w = np.exp(normalise(logw))
    return theta[rng.choice(len(theta), size=n, p=w)]


def simulate_replicate(model, theta, logw, data, fit_blocks, rng):
    """A replicate data set: every fitted block gets as many cells as the data, drawn i.i.d. from the
    population and simulated with noise (fresh cells per block, as in make_snapshot_data). Blocks
    not fitted are kept as observed (they are not used)."""
    out = list(data)
    for j in fit_blocks:
        th = draw_cells(theta, logw, len(data[j]), rng)
        out[j] = np.asarray(model.simulate_cols(th, model.blocks[j], rng), float)
    return out


def auc_from_scores(s1, s0):
    """Mann-Whitney AUC: P(s1 > s0) + P(s1 = s0) / 2."""
    r = rankdata(np.r_[s1, s0])
    n1, n0 = len(s1), len(s0)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def block_statistics(y, q, discrete, rng, kind="mlp", n_folds=5, clip=8.0, hidden=(64, 64), alpha=1e-3,
                     coarsen=0.0):
    """Cross-fitted classifier statistics for one block: data y (n x d) against simulations q (m x d)."""
    fy = rng.integers(n_folds, size=len(y))
    fq = rng.integers(n_folds, size=len(q))
    sy, sq = np.empty(len(y)), np.empty(len(q))
    for k in range(n_folds):
        est = ClassifierRatio(kind=kind, discrete=discrete, seed=int(rng.integers(1 << 31)), hidden=tuple(hidden),
                              alpha=alpha, coarsen=coarsen)
        est.fit(y[fy != k], q[fq != k])
        sy[fy == k] = est.log_ratio(y[fy == k])
        sq[fq == k] = est.log_ratio(q[fq == k])
    sy, sq = np.clip(sy, -clip, clip), np.clip(sq, -clip, clip)
    lw = normalise(sq)
    return dict(auc=auc_from_scores(sy, sq), ess=float(1.0 / np.sum(np.exp(2 * lw)) / len(sq)),
                score_sd=float(np.std(sy)), dv=float(np.mean(sy) - (logsumexp(sq) - np.log(len(sq)))))


def gof_statistics(model, data, fit_blocks, theta, logw=None, rng=None, s: Settings | None = None,
                   sim_mult=4, n_folds=5):
    """The statistics of a fit: per fitted block (lists) and their means over blocks.
    theta, logw: the fitted population (particles; logw None = equal weights). s: the fit's settings
    (classifier kind, hidden layers, L2 penalty, relative coarsening, clip)."""
    rng = rng or np.random.default_rng()
    s = s or Settings(ratio="mlp")
    if s.features or s.coarsen > 0:
        raise NotImplementedError("gof: features / absolute coarsening are not supported")
    kind = s.ratio if s.ratio in ("logistic2", "logistic_bins", "mlp") else "mlp"
    per = {k: [] for k in STATS}
    for j in fit_blocks:
        y = np.asarray(data[j], float)
        th = draw_cells(theta, logw, sim_mult * len(y), rng)
        q = np.asarray(model.simulate_cols(th, model.blocks[j], rng), float)
        b = block_statistics(y, q, model.discrete, rng, kind=kind, n_folds=n_folds, clip=s.clip,
                             hidden=s.hidden, alpha=s.alpha, coarsen=s.coarsen_rel)
        for k in STATS:
            per[k].append(b[k])
    out = {k: float(np.mean(v)) for k, v in per.items()}
    out["blocks"] = per
    return out


def p_value(t_obs, t_null, stat):
    """Monte Carlo p-value counting the observed data set as one of B + 1 (Davison & Hinkley 1997)."""
    t_null = np.asarray(t_null, float)
    hit = t_null <= t_obs if stat in LOWER_TAIL else t_null >= t_obs
    return float((1 + np.sum(hit)) / (len(t_null) + 1))


# ---- the bootstrap: one task per data set (index 0 = observed), run in forked worker processes
_G: dict = {}


def _one(i):
    g = _G
    from threadpoolctl import threadpool_limits

    t0 = time.time()
    rng = np.random.default_rng([g["seed"], 7919, i])
    z = g["datasets"][i]
    with threadpool_limits(g["threads"]):
        out = dict(index=i, norefit=gof_statistics(g["model"], z, g["fit_blocks"], g["theta"], g["logw"], rng,
                                                   g["s"], g["sim_mult"], g["n_folds"]))
        out["seconds_norefit"] = time.time() - t0
        if g["refit_sweeps"] > 0:
            t1 = time.time()
            s_i = replace(g["s"], n_sweeps=g["refit_sweeps"], seed=int(rng.integers(1 << 31)), avg_last=0,
                          step_decay=0.0)
            r = iterate_blocks(g["model"], z, g["fit_blocks"], s_i, init_theta=g["theta_init"] if g["refit_init"] == "fit" else None)
            out["refit"] = gof_statistics(g["model"], z, g["fit_blocks"], r["theta"], r["logw"], rng, g["s"],
                                          g["sim_mult"], g["n_folds"])
            N = s_i.n_particles
            out["refit_history"] = [dict(sweep=h["sweep"], mean=h["mean"], sd=h["sd"],
                                         ess_pre=h["ess_pre_min"] / N, frac_clip=h["frac_clip"])
                                    for h in r["history"]]
            out["seconds_refit"] = time.time() - t1
    return out


def bootstrap_test(model, data, fit_blocks, theta, logw=None, s: Settings | None = None, B=39, refit_sweeps=10,
                   sim_mult=4, n_folds=5, seed=0, workers=1, threads=1, refit_init="fit"):
    """Parametric-bootstrap goodness-of-fit test of the fitted population (theta, logw) to `data`.
    Returns the observed statistics, the B replicate statistics and p-values for each null
    ("norefit" always; "refit" when refit_sweeps > 0). s: the fit's Settings (used by the classifier
    and, with n_sweeps = refit_sweeps, by the refits). refit_init: "fit" (warm start at the fitted particles)
    or "prior" (a full refit from the prior, as the fit itself: the exact parametric bootstrap when
    refit_sweeps equals the fit's sweeps)."""
    s = s or Settings(ratio="mlp")
    rng = np.random.default_rng([seed, 104729])
    theta = np.asarray(theta, float)
    # the refits start from the fitted particles (resampled to equal weights)
    theta_init = theta if logw is None else draw_cells(theta, logw, len(theta), rng)
    datasets = [list(data)] + [simulate_replicate(model, theta, logw, data, fit_blocks, rng) for _ in range(B)]
    _G.clear()
    _G.update(model=model, datasets=datasets, fit_blocks=list(fit_blocks), theta=theta, logw=logw,
              theta_init=theta_init, s=s, refit_sweeps=int(refit_sweeps), sim_mult=sim_mult, n_folds=n_folds,
              seed=seed, threads=threads, refit_init=refit_init)
    if workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
            res = list(pool.map(_one, range(B + 1)))
    else:
        res = [_one(i) for i in range(B + 1)]
    _G.clear()
    nulls = ["norefit"] + (["refit"] if refit_sweeps > 0 else [])
    out = dict(B=B, refit_sweeps=int(refit_sweeps), refit_init=refit_init, sim_mult=sim_mult, n_folds=n_folds, observed={}, null={},
               p={}, runs=res)
    for nl in nulls:
        out["observed"][nl] = {k: res[0][nl][k] for k in STATS}
        out["null"][nl] = {k: [r[nl][k] for r in res[1:]] for k in STATS}
        out["p"][nl] = {k: p_value(res[0][nl][k], out["null"][nl][k], k) for k in STATS}
    return out
