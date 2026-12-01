"""Density-ratio estimators r(q) = target(q) / pushforward(q).

All estimators are fitted to two samples: `data` (observed cells of one block,
the target) and `sim` (unweighted simulated outputs of the current population,
already resampled according to the particle weights). `log_ratio(q)` evaluates
log r at new points.

KdeRatio        two Gaussian KDEs (the original CMC choice, per block)
ClassifierRatio probabilistic classifier, data = 1 vs simulations = 0:
                log r = logit c(q) + log(n_sim / n_data)
VineJointRatio  baseline for the joint one-step CMC: target = product of block
                KDEs (independence across snapshots), pushforward = vine copula
                KDE over all fitted output dimensions (kdevine equivalent).

Counts (model.discrete) are dequantised for KDEs: q -> log1p(q + U(0,1)).
Adding the same U(0,1) jitter to both samples leaves the ratio of the pmfs
unchanged, and log1p is a bijection, so the ratio is preserved. Classifiers
use log1p(q) directly.

Trajectory features (`traj_features`, option `features` of infer.Settings): a classifier may see a
fixed map of each sample instead of the raw outputs. A block of a tracked design holds n_times x
n_series outputs, time-major (series 1..S at time 1, then at time 2, ...; Model.series_layout).
    raw       the outputs themselves (after log1p for counts): the old behaviour
    incr      per series (x_1, x_2 - x_1, ..., x_T - x_{T-1}): an invertible linear map, so the
              density ratio at corresponding points, and hence CMC's fixed point, is unchanged
    raw+summ  raw plus per-series summaries: mean level, mean and variance of the increments, and the
              mean difference to series 1 (a log ratio, the features being logs) when S > 1. Keeps
              raw, so the map is injective and again leaves the ratio unchanged
A block with a single time has no series: every map falls back to raw.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import gaussian_kde


def _features(q, discrete, rng=None, dequantise=False):
    q = np.asarray(q, float)
    if not discrete:
        return q
    if dequantise:
        q = q + rng.uniform(size=q.shape)
    return np.log1p(q)


TRAJ_FEATURES = ("raw", "incr", "raw+summ")


def traj_features(x, kind="raw", layout=None):
    """Map the (feature-space) samples x (n x n_times*n_series, time-major) to the classifier's
    inputs; layout = (n_times, n_series). See the module docstring."""
    if kind in ("", "raw"):
        return x
    if kind not in TRAJ_FEATURES:
        raise ValueError(f"unknown features {kind!r}")
    nt, ns = layout
    assert x.shape[1] == nt * ns, (x.shape, layout)
    if nt < 2:  # a snapshot block: no time series, nothing to difference or summarise
        return x
    X = x.reshape(len(x), nt, ns)
    d = np.diff(X, axis=1)
    if kind == "incr":
        return np.concatenate([X[:, :1], d], axis=1).reshape(len(x), -1)
    summ = [X.mean(1), d.mean(1), d.var(1)]
    if ns > 1:
        summ.append((X[:, :, 1:] - X[:, :, :1]).mean(1))
    return np.hstack([x] + summ)


def incr_inverse(z, layout):
    """Inverse of traj_features(., 'incr', layout) (cumulative sums per series)."""
    nt, ns = layout
    if nt < 2:
        return z
    return np.cumsum(z.reshape(len(z), nt, ns), axis=1).reshape(len(z), -1)


class KdeRatio:
    def __init__(self, discrete=False, rng=None, bw=None):
        self.discrete = discrete
        self.rng = rng or np.random.default_rng()
        self.bw = bw
        self._target = None

    def fit_target(self, data):
        x = _features(data, self.discrete, self.rng, dequantise=True)
        self._target = gaussian_kde(x.T, bw_method=self.bw)
        return self

    def fit(self, data, sim):
        if self._target is None:
            self.fit_target(data)
        x = _features(sim, self.discrete, self.rng, dequantise=True)
        self._push = gaussian_kde(x.T, bw_method=self.bw)
        return self

    def log_ratio(self, q):
        x = _features(q, self.discrete, self.rng, dequantise=True)
        return self._target.logpdf(x.T) - self._push.logpdf(x.T)


class ClassifierRatio:
    """kind: 'logistic2' (logistic regression on quadratic features; exact for
    Gaussian blocks) or 'mlp' (two hidden layers, early stopping)."""

    def __init__(self, kind="mlp", discrete=False, seed=0, hidden=(64, 64), alpha=1e-3, coarsen=0.0,
                 features="raw", layout=None, stop="acc", balance=False, warm_start=False):
        self.kind, self.discrete, self.seed = kind, discrete, seed
        # balance: data rows weighted by n_sim / n_data, so both classes carry equal total weight; the
        # classifier's odds are then the density ratio itself (offset 0).
        # warm_start (stop "loss" only): a refit continues from the previous network; the input scaler is
        # fitted once, on the data of the first fit, and frozen so that the weights keep their meaning.
        if warm_start and (kind != "mlp" or stop != "loss"):
            raise ValueError("warm_start needs kind='mlp' and stop='loss'")
        self.balance, self.warm_start = balance, warm_start
        self._n_fit = 0
        # mlp early stopping. "acc": sklearn's, on validation accuracy (old behaviour). With the classes
        # 1:8 to 1:16 (data : simulations) and a subtle difference, accuracy never beats predicting
        # "simulation", so training stops after the minimum 11-12 epochs whatever the difference.
        # "loss": the same split (20% validation, patience 10), stopping on the validation log-loss, a
        # proper scoring rule that improves as soon as the probabilities do; the best epoch is kept.
        if stop not in ("acc", "loss"):
            raise ValueError(stop)
        self.stop = stop
        # trajectory feature map (traj_features), applied after log1p and before any coarsening,
        # identically to data, simulations and evaluation points
        if features not in ("", "raw") and kind == "logistic_bins":
            raise ValueError("trajectory features need a continuous classifier (mlp, logistic2)")
        self.features, self.layout = features or "raw", layout
        self.hidden, self.alpha = hidden, alpha
        # coarsen > 0: matching up to a tolerance. Every sample the classifier sees (data, simulations,
        # evaluation points) gets fresh Gaussian noise with sd coarsen x the data's sd of that feature
        # (in feature space, i.e. after log1p for counts). The same Gaussian blur on both
        # distributions is injective, so a population that reproduces the data is still a fixed point.
        self.coarsen = coarsen
        self._rng = np.random.default_rng(seed + 1)

    def _map(self, q):
        return traj_features(_features(q, self.discrete), self.features, self.layout)

    def _blur(self, x):
        return x + self._h * self._rng.standard_normal(x.shape) if self.coarsen > 0 else x

    def _make(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import PolynomialFeatures, StandardScaler

        if self.kind == "logistic2":
            return make_pipeline(
                StandardScaler(),
                PolynomialFeatures(2, include_bias=False),
                StandardScaler(),
                LogisticRegression(C=100.0, max_iter=2000),
            )
        if self.kind == "logistic_bins":  # one indicator per count value: matches the whole pmf
            from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

            return make_pipeline(
                FunctionTransformer(lambda x: np.rint(np.expm1(x)).astype(int) if self.discrete else x),
                OneHotEncoder(handle_unknown="ignore"),
                LogisticRegression(C=10.0, max_iter=2000),
            )
        if self.kind == "mlp":
            return make_pipeline(
                StandardScaler(),
                MLPClassifier(
                    hidden_layer_sizes=self.hidden,
                    alpha=self.alpha,
                    early_stopping=True,
                    validation_fraction=0.2,
                    n_iter_no_change=10,
                    max_iter=300,
                    random_state=self.seed,
                ),
            )
        raise ValueError(self.kind)

    def fit(self, data, sim, weight=None):
        """`weight`: optional per-cell weights on the data (mean 1), e.g. Bayesian bootstrap."""
        x1 = self._map(data)
        x0 = self._map(sim)
        if self.coarsen > 0:
            self._h = self.coarsen * x1.std(0)
        x1, x0 = self._blur(x1), self._blur(x0)
        X = np.vstack([x1, x0])
        y = np.r_[np.ones(len(x1)), np.zeros(len(x0))]
        sw = None  # sample weights: data-cell weights (mean 1) times the class balance
        if weight is not None:
            w = np.asarray(weight, float)
            sw = np.r_[w * len(w) / w.sum(), np.ones(len(x0))]
        if self.balance:
            sw = np.ones(len(y)) if sw is None else sw
            sw[:len(x1)] *= len(x0) / len(x1)
        self.offset = 0.0 if self.balance else np.log(len(x0) / len(x1))
        if self.kind == "mlp" and self.stop == "loss":
            self.clf = self._fit_mlp_loss(X, y, sw, x1)
            return self
        clf = self._make()
        kw = {} if sw is None else {clf.steps[-1][0] + "__sample_weight": sw}
        self.clf = clf.fit(X, y, **kw)
        return self

    def _fit_mlp_loss(self, X, y, sw, x1, val_frac=0.2, patience=10, max_iter=300):
        """MLP with early stopping on the validation log-loss (stop='loss'); returns a fitted pipeline."""
        import copy

        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        r = np.random.default_rng(self.seed if self._n_fit == 0 else [self.seed, self._n_fit])  # new split per refit
        self._n_fit += 1
        val = np.zeros(len(y), bool)
        for c in (0, 1):  # stratified split
            i = np.flatnonzero(y == c)
            val[r.choice(i, size=max(1, int(round(val_frac * len(i)))), replace=False)] = True
        if self.warm_start and hasattr(self, "clf"):  # continue the previous network, frozen scaler
            sc, mlp = self.clf.steps[0][1], copy.deepcopy(self.clf.steps[-1][1])
        else:
            sc = StandardScaler().fit(x1 if self.warm_start else X)
            mlp = MLPClassifier(hidden_layer_sizes=self.hidden, alpha=self.alpha, random_state=self.seed)
        Xs = sc.transform(X)
        swt = None if sw is None else sw[~val]
        wv = np.ones(val.sum()) if sw is None else sw[val]
        best, best_m, bad = np.inf, None, 0
        for epoch in range(1, max_iter + 1):
            mlp.partial_fit(Xs[~val], y[~val], sample_weight=swt, classes=np.array([0.0, 1.0]))
            p = np.clip(mlp.predict_proba(Xs[val])[:, 1], 1e-12, 1 - 1e-12)
            loss = -np.average(y[val] * np.log(p) + (1 - y[val]) * np.log1p(-p), weights=wv)
            if loss < best - 1e-4:
                best, best_m, bad = loss, copy.deepcopy(mlp), 0
            else:
                bad += 1
                if bad >= patience:
                    break
        best_m.n_iter_ = epoch  # epochs run (partial_fit resets sklearn's own count)
        best_m.best_val_loss_ = best
        return make_pipeline(sc, best_m)

    def log_ratio(self, q):
        x = self._blur(self._map(q))
        p = self.clf.predict_proba(x)[:, 1]
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return np.log(p) - np.log1p(-p) + self.offset


class VineJointRatio:
    """Original CMC baseline over all fitted blocks at once (one step)."""

    def __init__(self, blocks, discrete=False, rng=None, trunc_lvl=None, threads=1):
        self.blocks, self.discrete = blocks, discrete
        self.rng = rng or np.random.default_rng()
        self.trunc_lvl, self.threads = trunc_lvl, threads

    def fit(self, data_blocks, sim):
        import pyvinecopulib as pv

        self.targets = [KdeRatio(self.discrete, self.rng).fit_target(d)._target for d in data_blocks]
        x = _features(sim, self.discrete, self.rng, dequantise=True)
        kw = dict(family_set=[pv.BicopFamily.tll], num_threads=self.threads)
        if self.trunc_lvl is not None:
            kw["trunc_lvl"] = int(self.trunc_lvl)
        self.push = pv.Vinedist.from_data(x, controls=pv.FitControlsVinecop(**kw))
        return self

    def log_ratio(self, q):
        x = _features(q, self.discrete, self.rng, dequantise=True)
        lt = np.zeros(len(q))
        start = 0
        for kde, b in zip(self.targets, self.blocks):
            lt += kde.logpdf(x[:, start:start + len(b)].T)
            start += len(b)
        lp = np.asarray(self.push.logpdf(x))
        return lt - lp


def make_ratio(kind, discrete, rng, seed=0, hidden=(64, 64), alpha=1e-3, coarsen=0.0, features="raw", layout=None,
               stop="acc", balance=False, warm_start=False):
    if kind == "kde":
        if features not in ("", "raw"):
            raise ValueError("trajectory features are for the classifiers only")
        return KdeRatio(discrete=discrete, rng=rng)
    if kind in ("logistic2", "logistic_bins", "mlp"):
        return ClassifierRatio(kind=kind, discrete=discrete, seed=seed, hidden=hidden, alpha=alpha, coarsen=coarsen,
                               features=features, layout=layout, stop=stop, balance=balance,
                               warm_start=warm_start)
    raise ValueError(kind)
