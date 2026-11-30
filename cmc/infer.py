"""Weighted-particle samplers.

iterate_blocks
    Iterated CMC: block-wise Richardson-Lucy / iterative proportional fitting.
    Particles theta_i (from the prior) carry log weights. Each update picks one
    snapshot block j and

      1. draws n_fit particles by weight, simulates their block-j outputs and
         fits a ratio estimator r_j = target_j / pushforward_j;
      2. simulates `n_reps` fresh noisy outputs for every particle and
         multiplies its weight by the average ratio (1/M) sum_m r_j(q_im),
         an unbiased estimate of E[r_j(q) | theta_i] under the noise;
      3. if the effective sample size drops below ess_frac * N, resamples and
         jitters (Liu-West shrinkage kernel, which keeps mean and covariance).

    The training sample (step 1) and the evaluation sample (step 2) are
    independent simulations. Blocks are visited in a random order each sweep.
    With a deterministic map and one block, one update is exactly CMC.

one_step_joint
    The original CMC (or, with noise=True, the augmented update of Butler et
    al. 2020): one importance reweighting of prior draws by
    prod_j target_j(q_j) / pushforward(q) over all fitted blocks jointly.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import logsumexp

from .ratio import VineJointRatio, make_ratio


@dataclass
class Settings:
    ratio: str = "kde"  # kde | logistic2 | mlp
    n_particles: int = 20000
    n_reps: int = 4
    n_fit: int = 4000
    n_sweeps: int = 20
    ess_frac: float = 0.5
    shrink: float = 0.95  # Liu-West a
    clip: float = 8.0  # |log r| cap per update
    step: float = 1.0  # exponent on the multiplier: < 1 damps, > 1 over-relaxes (accelerated EM)
    step_frac: float = 1.0  # use `step` for this fraction of the sweeps, then plain EM (step 1)
    rejuv: str = "ess"  # "ess": resample-move when ESS < ess_frac * N; "always": after every update
    noise: bool = True
    seed: int = 0
    trunc_lvl: int | None = None  # vine baseline only
    threads: int = 1
    avg_last: int = 0  # > 0: return the particles of the last `avg_last` sweeps pooled (iterate averaging)
    features: str = ""  # "pcaK": the classifier sees the K leading principal components of each block
                        # (computed from the observed data, applied identically to data and simulations)
    step_decay: float = 0.0  # > 0: stochastic approximation, step (step_burn / sweep)^step_decay after
    step_burn: int = 30      # the first step_burn sweeps (which use `step`)
    jitter_step: bool = False  # True: the Liu-West jitter variance scales with the step,
                               # 1 - a^2 = (1 - shrink^2) * step, so the move vanishes as the step does
    hidden: tuple = (64, 64)  # mlp classifier: hidden layers and L2 penalty
    alpha: float = 1e-3
    coarsen: float = 0.0  # > 0: the classifier sees data and simulations plus fresh N(0, coarsen^2) noise
                          # (matching up to a tolerance; the target becomes the NPMLE of the coarsened model)
    coarsen_rel: float = 0.0  # > 0: the same, inside the classifier, with sd coarsen_rel x the data's sd of
                              # each feature (dimensionless; see ratio.ClassifierRatio)
    balance: bool = False  # iterate_designs only: equal total class weight for data and simulations

    def to_dict(self):
        return asdict(self)


def normalise(logw):
    return logw - logsumexp(logw)


def ess(logw):
    w = np.exp(normalise(logw))
    return 1.0 / np.sum(w * w)


def weighted_moments(theta, logw):
    w = np.exp(normalise(logw))
    m = w @ theta
    c = (theta - m).T @ ((theta - m) * w[:, None])
    return m, c


def systematic_resample(logw, n, rng):
    w = np.exp(normalise(logw))
    u = (rng.uniform() + np.arange(n)) / n
    idx = np.searchsorted(np.cumsum(w), u)
    return np.minimum(idx, len(w) - 1)


def rejuvenate(model, theta, logw, shrink, rng):
    m, C = weighted_moments(theta, logw)
    idx = systematic_resample(logw, len(theta), rng)
    t = theta[idx]
    Lc = np.linalg.cholesky(C + 1e-10 * np.eye(len(m)))
    z = rng.standard_normal(t.shape) @ Lc.T
    t = shrink * t + (1 - shrink) * m + np.sqrt(1 - shrink**2) * z
    return model.project_to_support(t)


def exact_log_mult(model, theta, logw, cols, y, v=None, chunk=4000):
    """Oracle update: the exact EM (Richardson-Lucy) multiplier of each particle,
        log sum_c v_c p(y_c | theta_i) / p_w(y_c),   p_w(y_c) = sum_k w_k p(y_c | theta_k),
    from the model's cross log-likelihood (particles x cells). Also returns log p_w(y_c), each
    cell's log marginal likelihood under the current weighted particles. v: cell weights (mean 1)."""
    n = len(y)
    lv = np.full(n, -np.log(n)) if v is None else np.log(v / v.sum())
    parts = []
    for a in range(0, len(theta), chunk):
        parts.append(logsumexp(model.cross_log_lik(theta[a:a + chunk], cols, y)
                               + logw[a:a + chunk, None], axis=0))
    logpw = logsumexp(np.array(parts), axis=0)
    mult = np.concatenate([logsumexp(model.cross_log_lik(theta[a:a + chunk], cols, y) - logpw + lv, axis=1)
                           for a in range(0, len(theta), chunk)])
    return mult, logpw


def iterate_blocks(model, data, fit_blocks, s: Settings, callback=None, data_weights=None, init_theta=None):
    """data_weights: optional per-block arrays of per-cell weights (Bayesian bootstrap).
    init_theta: optional starting particles (default: draws from the prior).
    ratio "exact": the classifier is replaced by the exact EM multiplier (exact_log_mult), an oracle
    that keeps everything else (particles, resampling, jitter) the same.
    Diagnostics per sweep: the smallest ESS straight after a reweighting (before resampling), the
    fraction of clipped log ratios, and quantiles of the cells' scores (classifier: estimated log
    ratio target/pushforward at the observed cells; exact: their log marginal likelihood). The
    cells' scores averaged over the last 10 sweeps are returned as `cell_score` (per block)."""
    rng = np.random.default_rng(s.seed)
    N = s.n_particles
    if init_theta is None:
        theta = model.sample_prior(N, rng)
    else:
        theta = np.asarray(init_theta, float)[rng.integers(len(init_theta), size=N)]
    lat = model.latent(theta)
    # forward-model evaluations: one per particle created (deterministic latent), or one per
    # simulated output (stochastic simulators); scoring not counted
    n_solves = 0 if model.stochastic_sim else N
    logw = np.full(N, -np.log(N))
    targets = {}
    history = []
    n_rejuv = 0
    t0 = time.time()
    pool = []
    cell_acc = {j: [] for j in fit_blocks}
    feat = {}
    for j in fit_blocks:
        if s.features.startswith("pca"):
            k = int(s.features[3:])
            mu_j = data[j].mean(0)
            V = np.linalg.svd(data[j] - mu_j, full_matrices=False)[2][:k]
            feat[j] = (lambda Y, mu_j=mu_j, V=V: (Y - mu_j) @ V.T)
        elif s.features:
            raise ValueError(s.features)
        else:
            feat[j] = lambda Y: Y
        if s.coarsen > 0:
            feat[j] = (lambda Y, g=feat[j]: g(Y + s.coarsen * rng.standard_normal(Y.shape)))
    for sweep in range(s.n_sweeps):
        step = s.step if sweep < s.step_frac * s.n_sweeps else 1.0
        if s.step_decay > 0 and sweep >= s.step_burn:
            step = s.step * (s.step_burn / (sweep + 1)) ** s.step_decay
        ess_pre, frac_clip, cq = [], [], []
        for j in rng.permutation(fit_blocks):
            cols = model.blocks[j]
            if s.ratio == "exact":
                mult, score_c = exact_log_mult(model, theta, logw, cols, data[j],
                                               None if data_weights is None else data_weights[j])
                frac_clip.append(0.0)
            else:
                est = targets.get(j)
                if est is None or s.ratio != "kde":
                    est = make_ratio(s.ratio, model.discrete, rng, seed=int(rng.integers(1 << 31)),
                                     hidden=tuple(s.hidden), alpha=s.alpha, coarsen=s.coarsen_rel)
                    targets[j] = est
                idx = systematic_resample(logw, s.n_fit, rng)
                q_train = model.observe_cols(lat[idx], cols, rng) if s.noise else lat[idx][:, cols]
                f = feat[j]
                if data_weights is None:
                    est.fit(f(data[j]), f(q_train))
                else:
                    est.fit(f(data[j]), f(q_train), weight=data_weights[j])
                reps = 1 if not s.noise else s.n_reps
                lat_rep = np.repeat(lat, reps, axis=0)
                q_eval = model.observe_cols(lat_rep, cols, rng) if s.noise else lat_rep[:, cols]
                if s.noise and model.stochastic_sim:  # every noise draw is a full simulation
                    n_solves += len(idx) + len(lat_rep)
                lr_raw = est.log_ratio(f(q_eval))
                frac_clip.append(float(np.mean(np.abs(lr_raw) >= s.clip)))
                lr = np.clip(lr_raw, -s.clip, s.clip).reshape(N, reps)
                mult = logsumexp(lr, axis=1) - np.log(reps)
                score_c = np.asarray(est.log_ratio(f(data[j])), float)
            logw = normalise(logw + step * mult)
            ess_pre.append(ess(logw))
            cq.append(np.quantile(score_c, [0.01, 0.5, 0.99]))
            if sweep >= s.n_sweeps - 10:
                cell_acc[j].append(score_c)
            if s.rejuv == "always" or ess(logw) < s.ess_frac * N:
                a_k = np.sqrt(1 - (1 - s.shrink ** 2) * min(step, 1.0)) if s.jitter_step else s.shrink
                theta = rejuvenate(model, theta, logw, a_k, rng)
                lat = model.latent(theta)
                n_solves += 0 if model.stochastic_sim else N
                logw = np.full(N, -np.log(N))
                n_rejuv += 1
        if s.avg_last and sweep >= s.n_sweeps - s.avg_last:
            pool.append(theta[systematic_resample(logw, max(1, N // s.avg_last), rng)])
        m, C = weighted_moments(theta, logw)
        rec = dict(sweep=sweep + 1, mean=m.tolist(), sd=np.sqrt(np.diag(C)).tolist(),
                   ess=float(ess(logw)), n_rejuv=n_rejuv, n_solves=n_solves, seconds=time.time() - t0,
                   ess_pre_min=float(min(ess_pre)), frac_clip=float(np.mean(frac_clip)),
                   cell_score_q=np.mean(cq, axis=0).tolist())
        if callback is not None:
            rec.update(callback(theta, logw, rng))
        history.append(rec)
    cell_score = {j: np.mean(v, axis=0) for j, v in cell_acc.items() if v}
    if pool:
        theta = np.concatenate(pool)
        logw = np.full(len(theta), -np.log(len(theta)))
    return dict(theta=theta, logw=logw, history=history, cell_score=cell_score)


def one_step_joint(model, data, fit_blocks, s: Settings):
    rng = np.random.default_rng(s.seed)
    N = s.n_particles
    theta = model.sample_prior(N, rng)
    lat = model.latent(theta)
    cols = np.concatenate([model.blocks[j] for j in fit_blocks])
    q = model.observe_cols(lat, cols, rng) if s.noise else lat[:, cols]
    est = VineJointRatio([model.blocks[j] for j in fit_blocks], model.discrete, rng,
                         trunc_lvl=s.trunc_lvl, threads=s.threads)
    t0 = time.time()
    sub = rng.choice(N, size=min(s.n_fit, N), replace=False)
    est.fit([data[j] for j in fit_blocks], q[sub])
    logw = normalise(est.log_ratio(q))
    m, C = weighted_moments(theta, logw)
    history = [dict(sweep=1, mean=m.tolist(), sd=np.sqrt(np.diag(C)).tolist(),
                    ess=float(ess(logw)), n_rejuv=0, seconds=time.time() - t0)]
    return dict(theta=theta, logw=logw, history=history)


def iterate_designs(model, designs, s: Settings, callback=None, init_theta=None):
    """Design-conditioned iterated CMC (individuals with their own designs: dose, covariates,
    sampling times; e.g. population PK, cmc.pk). A separate path from iterate_blocks, which assumes
    every individual of a block is measured at the same outputs.

    Pairing. Every simulation borrows the design of a uniformly drawn real individual j, and the
    classifier sees (design, observations) jointly (model.design_features). Data and simulations then
    have the same design marginal (the empirical one), so the joint ratio is
        p_data(d, y) / p_sim(d, y) = p_data(y | d) / p_sim(y | d)
    at every observed design: the per-design EM ratio. This needs designs that do not depend on theta
    (fixed or covariate-driven dosing and sampling; not response-adaptive dosing, e.g. therapeutic
    drug monitoring). The EM multiplier of particle k averages the estimated ratio over n_reps
    simulations of k at independently drawn designs,
        (1/M) sum_m r(d_{j_m}, y_m),  y_m ~ p(y | eta_k, d_{j_m}),  j_m ~ U{1..n},
    an unbiased estimate of (1/n) sum_j E[r(d_j, y) | eta_k, d_j], whose exact counterpart is the EM
    multiplier (1/n) sum_i p(y_i | eta_k, d_i) / p_w(y_i | d_i). Each design typically occurs once in
    the data, so learning p_data(y | d) relies on the classifier's smoothness across designs.

    ratio "exact": the exact EM multiplier from model.loglik_matrix (oracle; same particle machinery).
    Diagnostics per sweep as in iterate_blocks (ESS straight after the reweighting, clipped fraction,
    quantiles of the classifier's log ratio at the observed individuals)."""
    rng = np.random.default_rng(s.seed)
    N, n = s.n_particles, designs.n
    if init_theta is None:
        theta = model.sample_prior(N, rng)
    else:
        theta = np.asarray(init_theta, float)[rng.integers(len(init_theta), size=N)]
    logw = np.full(N, -np.log(N))
    x_data = model.design_features(designs, np.arange(n), designs.y)
    history, n_rejuv, n_solves, pool = [], 0, 0, []
    t0 = time.time()
    for sweep in range(s.n_sweeps):
        step = s.step if sweep < s.step_frac * s.n_sweeps else 1.0
        if s.step_decay > 0 and sweep >= s.step_burn:
            step = s.step * (s.step_burn / (sweep + 1)) ** s.step_decay
        if s.ratio == "exact":
            ll = model.loglik_matrix(theta, designs)  # (n, N)
            logpw = logsumexp(ll + logw[None, :], axis=1)
            mult = logsumexp(ll - logpw[:, None], axis=0) - np.log(n)
            score_c, clip_frac = logpw, 0.0
        else:
            est = make_ratio(s.ratio, False, rng, seed=int(rng.integers(1 << 31)), hidden=tuple(s.hidden),
                             alpha=s.alpha, coarsen=s.coarsen_rel, balance=s.balance)
            idx = systematic_resample(logw, s.n_fit, rng)
            d_tr = rng.integers(n, size=s.n_fit)
            y_tr = model.simulate_designs(theta[idx], designs, d_tr, rng)
            est.fit(x_data, model.design_features(designs, d_tr, y_tr))
            M = s.n_reps
            d_ev = rng.integers(n, size=N * M)
            y_ev = model.simulate_designs(np.repeat(theta, M, axis=0), designs, d_ev, rng)
            lr_raw = est.log_ratio(model.design_features(designs, d_ev, y_ev))
            clip_frac = float(np.mean(np.abs(lr_raw) >= s.clip))
            mult = logsumexp(np.clip(lr_raw, -s.clip, s.clip).reshape(N, M), axis=1) - np.log(M)
            score_c = np.asarray(est.log_ratio(x_data), float)
            n_solves += s.n_fit + N * M
        logw = normalise(logw + step * mult)
        ess_pre = float(ess(logw))
        if s.rejuv == "always" or ess_pre < s.ess_frac * N:
            a_k = np.sqrt(1 - (1 - s.shrink ** 2) * min(step, 1.0)) if s.jitter_step else s.shrink
            theta = rejuvenate(model, theta, logw, a_k, rng)
            logw = np.full(N, -np.log(N))
            n_rejuv += 1
        if s.avg_last and sweep >= s.n_sweeps - s.avg_last:
            pool.append(theta[systematic_resample(logw, max(1, N // s.avg_last), rng)])
        m, C = weighted_moments(theta, logw)
        rec = dict(sweep=sweep + 1, mean=m.tolist(), sd=np.sqrt(np.diag(C)).tolist(), ess=float(ess(logw)),
                   n_rejuv=n_rejuv, n_solves=n_solves, seconds=time.time() - t0, ess_pre_min=ess_pre,
                   frac_clip=clip_frac, cell_score_q=np.quantile(score_c, [0.01, 0.5, 0.99]).tolist())
        if callback is not None:
            rec.update(callback(theta, logw, rng))
        history.append(rec)
    if pool:
        theta = np.concatenate(pool)
        logw = np.full(len(theta), -np.log(len(theta)))
    return dict(theta=theta, logw=logw, history=history)
