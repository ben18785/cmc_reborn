"""Bounded (alpha-relative) ratio, warm-started and ensembled classifiers (branch feat-ratio)."""
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

from cmc.infer import Settings, iterate_blocks
from cmc.models import ScalarGaussian, make_snapshot_data
from cmc.ratio import ClassifierRatio, EnsembleRatio, make_ratio, relative_log_ratio


def test_alpha_zero_is_identity():
    lr = np.random.default_rng(0).normal(0, 10, 1000)
    assert relative_log_ratio(lr, 0.0) is lr
    assert relative_log_ratio(lr, 0) is lr


def test_relative_ratio_formula_and_bound():
    lr = np.linspace(-40, 40, 801)
    for a in (0.05, 0.1, 0.2, 0.5):
        la = relative_log_ratio(lr, a)
        r = np.exp(np.clip(lr, -30, 30))
        ok = np.abs(lr) < 30
        assert np.allclose(np.exp(la[ok]), (r / (a * r + 1 - a))[ok], rtol=1e-10)
        assert np.all(la <= -np.log(a) + 1e-12)  # r_a <= 1 / alpha
        assert np.all(np.diff(la) >= 0) and np.all(np.diff(la[lr < 10]) > 0)  # increasing in r
        assert abs(relative_log_ratio(np.array([0.0]), a)[0]) < 1e-14  # r = 1 <=> r_a = 1
        assert np.isclose(la[-1], -np.log(a), atol=1e-8)
        assert np.isclose(la[0], lr[0] - np.log1p(-a))  # r_a ~ r / (1 - a) as r -> 0


def test_settings_default_reproduces_plain_em():
    """ratio_alpha = 0, warm_start False and n_ensemble 1 are the old behaviour exactly."""
    model = ScalarGaussian()
    data = make_snapshot_data(model, 1500, np.random.default_rng(1))
    kw = dict(ratio="logistic2", n_particles=3000, n_sweeps=2, n_fit=1500, seed=4)
    a = iterate_blocks(model, data, [0], Settings(**kw))
    b = iterate_blocks(model, data, [0], Settings(**kw, ratio_alpha=0.0, warm_start=False, n_ensemble=1))
    assert np.array_equal(a["theta"], b["theta"]) and np.array_equal(a["logw"], b["logw"])
    c = iterate_blocks(model, data, [0], Settings(**kw, ratio_alpha=0.1, clip=1e9))
    assert not np.array_equal(a["logw"], c["logw"])


def test_relative_em_fixed_point_maximises_skewed_likelihood():
    """Exact discrete check of the stated target: the multiplicative update w <- w E_i[r_a] converges to
    the maximiser of L_a(w) = sum_y p(y) log(a p(y) + (1 - a) (K w)(y)), i.e. KKT: E_i[r_a] equal on the
    support and not larger off it; and a = 0 is the NPMLE update."""
    rng = np.random.default_rng(0)
    ny, nk = 40, 25
    y = np.linspace(-4, 4, ny)
    mu = np.linspace(-2, 2, nk)
    K = norm.pdf(y[:, None], mu[None, :], 0.7)
    K /= K.sum(0)  # columns: pmf of y given theta_i
    p = np.exp(-0.5 * ((np.abs(y) - 2.5) / 0.4) ** 2)  # bimodal, outside the model's reach
    p /= p.sum()
    for a in (0.0, 0.1, 0.3):
        w = np.full(nk, 1 / nk)
        for _ in range(20000):
            q = K @ w
            ra = p / (a * p + (1 - a) * q)
            m = K.T @ ra  # E_i[r_a]
            w = w * m / (w @ m)
        q = K @ w
        ra = p / (a * p + (1 - a) * q)
        m = K.T @ ra
        sup = w > 1e-3
        assert np.ptp(m[sup]) < 1e-2 * m[sup].mean()
        assert np.all(m[~sup] <= m[sup].mean() * (1 + 1e-2))

        def La(v):
            return p @ np.log(a * p + (1 - a) * (K @ v))
        for _ in range(50):  # no feasible perturbation does better
            v = np.abs(w + 0.01 * rng.standard_normal(nk) * w.max())
            v /= v.sum()
            assert La(v) <= La(w) + 1e-7
        if a > 0:
            assert m.max() <= 1 / a + 1e-9


def test_relative_em_unchanged_target_when_model_correct():
    """If p = K w* for some w*, then r = 1 => r_a = 1: w* is a fixed point for every alpha."""
    y = np.linspace(-4, 4, 40)
    mu = np.linspace(-2, 2, 25)
    K = norm.pdf(y[:, None], mu[None, :], 0.7)
    K /= K.sum(0)
    w = np.random.default_rng(1).dirichlet(np.ones(25))
    p = K @ w
    for a in (0.05, 0.2):
        m = K.T @ (p / (a * p + (1 - a) * (K @ w)))
        assert np.allclose(m, 1.0)


def _gauss(n, seed, m0=0.0):
    rng = np.random.default_rng(seed)
    return rng.normal(1.0, 1.0, (n, 1)), rng.normal(m0, 2.0, (n, 1))


def test_warm_start_refits_to_new_samples():
    """A warm refit must learn the new pushforward (not keep the old fit's weights via sklearn's stale
    early-stopping state)."""
    grid = np.linspace(-1, 3, 9)[:, None]
    est = ClassifierRatio("mlp", seed=3, warm_start=True)
    d, s = _gauss(4000, 0, m0=-3.0)
    est.fit(d, s)
    first = est.log_ratio(grid)
    d, s = _gauss(4000, 1, m0=0.0)
    est.fit(d, s)
    truth = norm.logpdf(grid[:, 0], 1, 1) - norm.logpdf(grid[:, 0], 0, 2)
    lr = est.log_ratio(grid)
    assert np.max(np.abs(lr - truth)) < 0.5
    assert np.max(np.abs(lr - first)) > 0.5


def test_ensemble_averages_members():
    d, s = _gauss(3000, 2)
    grid = np.linspace(-1, 3, 9)[:, None]
    ens = make_ratio("logistic2", False, None, seed=5, n_ensemble=3)
    assert isinstance(ens, EnsembleRatio) and len({m.seed for m in ens.members}) == 3
    ens.fit(d, s)
    lr = ens.log_ratio(grid)
    assert np.allclose(lr, np.mean([m.log_ratio(grid) for m in ens.members], axis=0))
    truth = norm.logpdf(grid[:, 0], 1, 1) - norm.logpdf(grid[:, 0], 0, 2)
    assert np.max(np.abs(lr - truth)) < 0.25
    assert isinstance(make_ratio("mlp", False, None, seed=5), ClassifierRatio)


def test_bounded_multiplier():
    """the per-particle log multiplier with r_a is at most log(1/alpha)"""
    lr = np.random.default_rng(0).normal(0, 20, (500, 4))
    mult = logsumexp(relative_log_ratio(lr, 0.1), axis=1) - np.log(4)
    assert mult.max() <= np.log(10) + 1e-12
