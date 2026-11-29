import numpy as np
import pytest
from scipy.stats import norm

from cmc.gaussian import scalar_rl_path
from cmc.infer import Settings, iterate_blocks, weighted_moments
from cmc.models import ScalarGaussian, make_snapshot_data
from cmc.ratio import ClassifierRatio, KdeRatio


def _two_gaussians(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    data = rng.normal(1.0, 1.0, (n, 1))
    sim = rng.normal(0.0, 2.0, (n, 1))
    grid = np.linspace(-1, 3, 9)[:, None]
    truth = norm.logpdf(grid[:, 0], 1, 1) - norm.logpdf(grid[:, 0], 0, 2)
    return data, sim, grid, truth


@pytest.mark.parametrize("est", [KdeRatio(), ClassifierRatio("logistic2")])
def test_ratio_estimators_recover_gaussian_log_ratio(est):
    data, sim, grid, truth = _two_gaussians()
    lr = est.fit(data, sim).log_ratio(grid)
    assert np.max(np.abs(lr - truth)) < 0.25


def test_discrete_kde_ratio_preserves_pmf_ratio():
    rng = np.random.default_rng(1)
    data = rng.poisson(5, (6000, 1)).astype(float)
    sim = rng.poisson(8, (6000, 1)).astype(float)
    k = np.array([[3.0], [5.0], [8.0]])
    truth = (np.log(5) - np.log(8)) * k[:, 0] - 5 + 8
    lr = KdeRatio(discrete=True, rng=rng).fit(data, sim).log_ratio(k)
    assert np.max(np.abs(lr - truth)) < 0.35


def test_one_update_is_cmc_for_deterministic_map():
    """noise=False, one block, one update: weights = target / prior pushforward."""
    model = ScalarGaussian()
    rng = np.random.default_rng(2)
    data = make_snapshot_data(model, 3000, rng)
    s = Settings(ratio="logistic2", n_particles=8000, n_sweeps=1, noise=False, ess_frac=0.0, seed=3)
    out = iterate_blocks(model, data, [0], s)
    m, C = weighted_moments(out["theta"], out["logw"])
    tv = model.pop_sd**2 + model.sigma**2  # noise ignored: CMC reproduces the noisy spread
    assert abs(m[0] - model.pop_mean) < 0.1 and abs(C[0, 0] - tv) < 0.3


@pytest.mark.slow
def test_iterated_scalar_tracks_closed_form():
    model = ScalarGaussian()
    rng = np.random.default_rng(4)
    data = make_snapshot_data(model, 4000, rng)
    s = Settings(ratio="logistic2", n_particles=10000, n_sweeps=15, n_fit=4000, seed=5)
    out = iterate_blocks(model, data, [0], s)
    path = scalar_rl_path(0.0, model.meta["prior_var"], model.sigma**2, model.pop_mean,
                          model.pop_sd**2 + model.sigma**2, 15)
    sd_hat = np.array([h["sd"][0] for h in out["history"]])
    assert np.allclose(sd_hat[[0, 4, 14]], np.sqrt(path[[0, 4, 14], 1]), atol=0.12)


def test_exact_log_mult_matches_brute_force():
    """the oracle EM multiplier equals log mean_c p(y_c|theta_i) / sum_k w_k p(y_c|theta_k)"""
    import numpy as np
    from scipy.special import logsumexp
    from cmc.infer import exact_log_mult
    from cmc.models import make_model
    m = make_model("transfection")
    r = np.random.default_rng(1)
    th = m.sample_prior(50, r)
    y = m.simulate(m.sample_population(7, r), r, noise=True)
    lw = np.log(r.dirichlet(np.ones(50)))
    L = np.array([[m.block_log_lik(th[i:i + 1], m.blocks[0], y[c:c + 1])[0] for c in range(7)] for i in range(50)])
    lp = logsumexp(L + lw[:, None], axis=0)
    ref = logsumexp(L - lp, axis=1) - np.log(7)
    mult, logpw = exact_log_mult(m, th, lw, m.blocks[0], y, chunk=16)
    assert np.allclose(mult, ref) and np.allclose(logpw, lp)
    # the EM update keeps the weights normalised: sum_i w_i * mult_i = 1
    assert np.isclose(np.exp(logsumexp(lw + mult)), 1.0)


def test_transfection_split_blocks():
    from cmc.models import make_model
    m = make_model("transfection", n_split=3)
    assert [len(b) for b in m.blocks] == [10, 10, 10]


def test_transfection_ar_likelihood():
    """AR(1) noise: the whitened likelihood matches the multivariate normal density, and the cross
    likelihood matches the per-particle one."""
    from scipy.stats import multivariate_normal
    from cmc.models import make_model
    rho = 0.9
    m = make_model("transfection", noise_rho=rho)
    rng = np.random.default_rng(3)
    th = m.sample_population(5, rng)
    th[:, 5] = np.log(0.2)
    y = m.simulate_cols(th, np.arange(30), rng)
    cols = np.arange(4, 20)
    i = np.arange(len(cols))
    C = 0.04 * rho ** np.abs(i[:, None] - i[None, :])
    mu = m.mean(th)[:, cols]
    ref = np.array([multivariate_normal(mu[k], C).logpdf(y[k, cols]) for k in range(5)])
    assert np.allclose(m.block_log_lik(th, cols, y[:, cols]), ref, atol=1e-8)
    cross = m.cross_log_lik(th, cols, y[:, cols])
    assert np.allclose(np.diag(cross), ref, atol=1e-6)
    # simulated noise has the stated lag-1 correlation and marginal sd
    big = np.repeat(th[:1], 20000, 0)
    e = (m.simulate_cols(big, np.arange(30), rng) - m.mean(big)) / 0.2
    assert abs(e.std() - 1) < 0.02 and abs(np.corrcoef(e[:, 10], e[:, 11])[0, 1] - rho) < 0.02


def test_coarsened_classifier_blurs_in_feature_space():
    """Relative coarsening: noise sd = coarsen x the data's feature sd; counts stay finite (log1p first)."""
    from cmc.ratio import ClassifierRatio
    rng = np.random.default_rng(0)
    d = rng.poisson(3, (400, 2)).astype(float)
    s = rng.poisson(3, (400, 2)).astype(float)
    c = ClassifierRatio(kind="logistic2", discrete=True, coarsen=0.1).fit(d, s)
    assert np.allclose(c._h, 0.1 * np.log1p(d).std(0))
    lr = c.log_ratio(s)
    assert np.all(np.isfinite(lr)) and abs(np.mean(lr)) < 0.5
