"""Population PK with per-individual designs (cmc.pk, cmc.infer.iterate_designs)."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.stats import norm

from cmc.infer import Settings, iterate_designs
from cmc.npmle import npmle
from cmc.pk import (Designs, PKModel, PKObservations, conc_1cpt, energy_score, read_warfarin_csv,
                    vpc_quantiles)


def small_designs(rng, n=12):
    times = [sorted(rng.choice([0.5, 1, 2, 3, 6, 9, 12, 24, 36, 48, 72, 96, 120], size=rng.integers(2, 9),
                               replace=False), reverse=bool(i % 2)) for i in range(n)]  # some unsorted
    wt = rng.uniform(45, 100, n)
    return Designs.from_lists(1.5 * wt, wt, times)


def test_designs_padding_and_sorting():
    d = Designs.from_lists([100, 80], [70, 60], [[24, 1, 6], [3]], y=[[5.0, 2.0, 9.0], [7.0]])
    assert d.times.shape == (2, 3) and d.K == 3 and d.n == 2 and d.n_obs == 4
    np.testing.assert_array_equal(d.times[0], [1, 6, 24])
    np.testing.assert_array_equal(d.y[0], [2.0, 9.0, 5.0])  # observations move with their times
    np.testing.assert_array_equal(d.mask[1], [True, False, False])
    assert d.times[1, 1] == 0 and d.y[1, 2] == 0
    s = d.subset([1])
    assert s.n == 1 and s.y[0, 0] == 7.0


def test_pairing_shapes_and_masks():
    rng = np.random.default_rng(0)
    d = small_designs(rng)
    m = PKModel()
    eta = m.sample_prior(50, rng)
    idx = rng.integers(d.n, size=50)
    y = m.simulate_designs(eta, d, idx, rng)
    assert y.shape == (50, d.K)
    assert np.all(y[~d.mask[idx]] == 0)  # padding stays zero
    X = m.design_features(d, idx, y)
    assert X.shape == (50, 2 + 3 * d.K)
    K = d.K
    mask_f, t_f, y_f = X[:, 2:2 + K], X[:, 2 + K:2 + 2 * K], X[:, 2 + 2 * K:]
    np.testing.assert_array_equal(mask_f, d.mask[idx].astype(float))
    assert np.all(t_f[~d.mask[idx]] == 0) and np.all(y_f[~d.mask[idx]] == 0)
    np.testing.assert_allclose(X[:, 0], np.log(d.dose[idx]))
    # the features of a design depend only on that individual's row
    X2 = m.design_features(d, idx[:5], y[:5])
    np.testing.assert_allclose(X2, X[:5])


@pytest.mark.parametrize("ka,cl,v,tlag", [(1.0, 0.13, 8.0, 0.8), (0.01625, 0.13, 8.0, 0.0),
                                          (0.01, 0.5, 5.0, 0.3), (5.0, 0.2, 10.0, 1.5)])
def test_closed_form_matches_ode(ka, cl, v, tlag):
    """ka = k = CL / V (the removable singularity); ka = 0.01 < k (flip-flop)"""
    dose = 100.0
    times = np.array([0.25, 0.5, 1, 2, 3, 6, 12, 24, 48, 96, 120])

    def rhs(t, x):  # time since the lag ends
        depot, cent = x
        return [-ka * depot, ka * depot - cl / v * cent]

    tau = times - tlag
    sol = solve_ivp(rhs, (0, 120), [dose, 0.0], t_eval=tau[tau > 0], rtol=1e-11, atol=1e-12, method="LSODA")
    ode = np.zeros(len(times))
    ode[tau > 0] = sol.y[1] / v
    th = np.log([[ka, cl, v, max(tlag, 1e-12)]])
    cf = conc_1cpt(th, np.array([dose]), times[None])[0]
    np.testing.assert_allclose(cf, ode, rtol=1e-5, atol=1e-8)


def test_individual_and_matrix_likelihood():
    rng = np.random.default_rng(1)
    d = small_designs(rng, n=6)
    m = PKModel(beta=(0.7, 0.9), err=(0.2, 0.15))
    eta_true = m.sample_population(d.n, rng)
    d = d.with_y(m.simulate_designs(eta_true, d, np.arange(d.n), rng))
    eta = m.sample_prior(7, rng)
    L = m.loglik_matrix(eta, d)
    assert L.shape == (d.n, 7)
    for i in range(d.n):
        for k in range(7):
            th = m.individual(eta[k:k + 1], d.wt[i:i + 1])
            c = conc_1cpt(th, d.dose[i:i + 1], d.times[i:i + 1])[0][d.mask[i]]
            ref = norm.logpdf(d.y[i][d.mask[i]], c, np.sqrt(0.2 ** 2 + (0.15 * c) ** 2)).sum()
            assert L[i, k] == pytest.approx(ref, rel=1e-10, abs=1e-8)
    # covariate shift: log CL_i = eta_CL + beta_CL log(WT_i / 70)
    th = m.individual(np.zeros((1, 4)), [140.0])
    np.testing.assert_allclose(th[0], [0, 0.7 * np.log(2), 0.9 * np.log(2), 0])


def test_warfarin_csv():
    ids, d, times = read_warfarin_csv("data/warfarin/warfarin_pk.csv")
    assert d.n == 32 and d.n_obs == 251 and len(ids) == 32
    np.testing.assert_allclose(d.dose, 1.5 * d.wt, rtol=0.02)  # 1.5 mg/kg
    assert d.K == max(len(t) for t in times) == 17
    for i in range(d.n):
        assert np.all(np.diff(d.times[i][d.mask[i]]) >= 0)


def test_energy_score_prefers_truth():
    rng = np.random.default_rng(2)
    d = small_designs(rng, n=60)
    m = PKModel()
    d = d.with_y(m.simulate_designs(m.sample_population(d.n, rng), d, np.arange(d.n), rng))
    pop = m.sample_population(2000, rng)
    off = pop.copy()
    off[:, 1] += 0.6
    s_true = energy_score(m, pop, d, np.random.default_rng(3), R=60)
    s_off = energy_score(m, off, d, np.random.default_rng(3), R=60)
    s_beta = energy_score(m.with_beta((-1.0, 3.0)), pop, d, np.random.default_rng(3), R=60)
    assert s_true < s_off and s_true < s_beta


def test_vpc_quantiles_shapes():
    rng = np.random.default_rng(4)
    d = small_designs(rng, n=40)
    m = PKModel()
    y = m.simulate_designs(m.sample_population(d.n, rng), d, np.arange(d.n), rng)
    q = vpc_quantiles(d, y)
    reps = np.array([y, y])
    Q = vpc_quantiles(d, reps)
    assert q.shape[1] == 3 and Q.shape == (2,) + q.shape
    np.testing.assert_allclose(Q[0], q)


def test_iterate_designs_runs_exact_and_mlp():
    rng = np.random.default_rng(5)
    d = small_designs(rng, n=20)
    m = PKModel()
    d = d.with_y(m.simulate_designs(m.sample_population(d.n, rng), d, np.arange(d.n), rng))
    mr = PKModel(features="resid")
    for ratio, bal, mod in (("exact", False, m), ("mlp", False, m), ("mlp", True, mr)):
        s = Settings(ratio=ratio, n_particles=400, n_fit=400, n_reps=2, n_sweeps=2, rejuv="always", seed=1,
                     hidden=(8,), alpha=1e-2, balance=bal, step_decay=0.7, step_burn=1, avg_last=1)
        res = iterate_designs(mod, d, s)
        assert res["theta"].shape == (400, 4) and len(res["history"]) == 2
        assert np.isfinite(res["logw"]).all()


def test_exact_em_increases_marginal_likelihood():
    """the oracle path is EM: the log marginal likelihood of the individuals under the weighted particles
    rises from sweep to sweep without resampling"""
    rng = np.random.default_rng(6)
    d = small_designs(rng, n=25)
    m = PKModel()
    d = d.with_y(m.simulate_designs(m.sample_population(d.n, rng), d, np.arange(d.n), rng))
    from scipy.special import logsumexp

    lls = []

    def cb(theta, logw, r):
        lls.append(float(np.sum(logsumexp(m.loglik_matrix(theta, d) + logw[None], axis=1))))
        return {}

    s = Settings(ratio="exact", n_particles=1000, n_sweeps=5, rejuv="ess", ess_frac=0.0, seed=2)
    iterate_designs(m, d, s, callback=cb)
    assert np.all(np.diff(lls) >= -1e-8)


def test_npmle_adapter_runs():
    rng = np.random.default_rng(7)
    d = small_designs(rng, n=15)
    m = PKModel()
    d = d.with_y(m.simulate_designs(m.sample_population(d.n, rng), d, np.arange(d.n), rng))
    th, w, logL, hist, _ = npmle(PKObservations(m, d), rng, n_grid=300, n_new=200, n_rounds=2, log=lambda s: None)
    assert logL.shape[0] == d.n and np.isclose(w.sum(), 1) and hist[-1]["loglik"] >= hist[0]["loglik"] - 1e-6


def test_resid_features_are_design_shifts():
    rng = np.random.default_rng(8)
    d = small_designs(rng, n=10)
    raw, res = PKModel(), PKModel(features="resid")
    y = raw.simulate_designs(raw.sample_population(10, rng), d, np.arange(10), rng)
    Xr, Xs = raw.design_features(d, np.arange(10), y), res.design_features(d, np.arange(10), y)
    assert Xr.shape == Xs.shape
    np.testing.assert_array_equal(Xr[:, :2 + 2 * d.K], Xs[:, :2 + 2 * d.K])
    # the shift depends on the design only: same for any observations
    y2 = y + 1.0
    D1 = Xs[:, 2 + 2 * d.K:] - Xr[:, 2 + 2 * d.K:]
    D2 = res.design_features(d, np.arange(10), y2)[:, 2 + 2 * d.K:] - raw.design_features(d, np.arange(10), y2)[:, 2 + 2 * d.K:]
    np.testing.assert_allclose(D1, D2)


def test_balanced_classifier_ratio():
    """balanced weights: log ratio of two Gaussians recovered without the class-size offset"""
    from cmc.ratio import ClassifierRatio
    rng = np.random.default_rng(9)
    x1 = rng.normal(0.5, 1, (300, 1))
    x0 = rng.normal(0.0, 1, (6000, 1))
    c = ClassifierRatio(kind="logistic2", balance=True).fit(x1, x0)
    q = np.array([[-1.0], [0.0], [1.0]])
    np.testing.assert_allclose(c.log_ratio(q), 0.5 * q[:, 0] - 0.125, atol=0.15)
