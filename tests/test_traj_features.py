"""Trajectory features of the classifier (ratio.traj_features, Settings.features)."""
import numpy as np
import pytest

from cmc.infer import Settings, iterate_blocks
from cmc.models import make_model, make_snapshot_data
from cmc.ratio import ClassifierRatio, _features, incr_inverse, traj_features


def test_incr_is_invertible_and_linear():
    rng = np.random.default_rng(0)
    for layout in [(8, 2), (30, 1), (6, 2), (2, 3)]:
        x = rng.standard_normal((50, layout[0] * layout[1]))
        z = traj_features(x, "incr", layout)
        assert z.shape == x.shape
        assert np.allclose(incr_inverse(z, layout), x)
        # linear: z = x A with A invertible
        A = traj_features(np.eye(x.shape[1]), "incr", layout)
        assert np.allclose(x @ A, z) and abs(np.linalg.det(A)) > 0.5


def test_incr_differences_each_series():
    x = np.array([[1.0, 10.0, 3.0, 11.0, 6.0, 15.0]])  # 3 times x 2 series, time-major
    z = traj_features(x, "incr", (3, 2))
    assert np.allclose(z, [[1, 10, 2, 1, 3, 4]])


def test_summ_keeps_raw_and_appends_summaries():
    x = np.array([[1.0, 10.0, 3.0, 11.0, 6.0, 15.0]])
    z = traj_features(x, "raw+summ", (3, 2))
    assert np.allclose(z[:, :6], x)
    mean, dmean, dvar, lr = z[0, 6:8], z[0, 8:10], z[0, 10:12], z[0, 12:]
    assert np.allclose(mean, [10 / 3, 12]) and np.allclose(dmean, [2.5, 2.5])
    assert np.allclose(dvar, [0.25, 2.25]) and np.allclose(lr, [(9 + 8 + 9) / 3])
    z1 = traj_features(np.ones((4, 5)), "raw+summ", (5, 1))  # one series: no between-series term
    assert z1.shape == (4, 5 + 3)


@pytest.mark.parametrize("kind", ["incr", "raw+summ"])
def test_single_time_falls_back_to_raw(kind):
    x = np.random.default_rng(1).standard_normal((20, 3))
    assert traj_features(x, kind, (1, 3)) is x


def test_raw_reproduces_old_features():
    rng = np.random.default_rng(2)
    data = rng.poisson(5, (600, 4)).astype(float)
    sim = rng.poisson(6, (600, 4)).astype(float)
    q = rng.poisson(5, (50, 4)).astype(float)
    assert np.array_equal(traj_features(_features(q, True), "raw", (2, 2)), np.log1p(q))
    old = ClassifierRatio("mlp", discrete=True, seed=3).fit(data, sim).log_ratio(q)
    for f in ("raw", ""):
        new = ClassifierRatio("mlp", discrete=True, seed=3, features=f, layout=(2, 2)).fit(data, sim).log_ratio(q)
        assert np.array_equal(old, new)


def test_model_layouts():
    bd = make_model("bd_ssa", design="tracked")
    assert bd.series_layout(bd.blocks[0]) == (8, 2)
    assert make_model("bd_ssa").series_layout(make_model("bd_ssa").blocks[0]) == (1, 2)
    g = make_model("growth", design="tracked")
    assert [g.series_layout(b) for b in g.blocks] == [(6, 2), (6, 2)]
    gs = make_model("growth")
    assert gs.series_layout(gs.blocks[0]) == (1, 2)
    tf = make_model("transfection")
    assert tf.series_layout(tf.blocks[0]) == (30, 1)
    gene = make_model("gene")
    assert gene.series_layout(gene.blocks[0]) == (1, 3)


@pytest.mark.parametrize("kind", ["incr", "raw+summ"])
def test_traj_features_in_iteration(kind):
    """A short iterated fit runs with each map (tracked growth: blocks of 6 times x 2 series)."""
    model = make_model("growth", design="tracked")
    data = make_snapshot_data(model, 300, np.random.default_rng(4))
    s = Settings(ratio="mlp", n_particles=600, n_fit=600, n_reps=1, n_sweeps=1, seed=5, features=kind)
    out = iterate_blocks(model, data, [0, 1], s)
    assert np.all(np.isfinite(out["logw"]))


def test_raw_iteration_matches_default():
    model = make_model("growth", design="tracked")
    data = make_snapshot_data(model, 300, np.random.default_rng(6))
    runs = [iterate_blocks(model, data, [0], Settings(ratio="mlp", n_particles=500, n_fit=500, n_reps=1,
                                                      n_sweeps=1, seed=7, features=f)) for f in ("raw", "")]
    assert np.array_equal(runs[0]["theta"], runs[1]["theta"]) and np.array_equal(runs[0]["logw"], runs[1]["logw"])


def test_mlp_stop_on_loss_learns_a_spread_difference():
    """Early stopping on validation log-loss trains past the first epochs and recovers the log ratio
    of two zero-mean Gaussians differing only in spread (1:8 classes, as in CMC)."""
    rng = np.random.default_rng(8)
    data = rng.normal(0, 1.0, (2000, 2))
    sim = rng.normal(0, 0.7, (16000, 2))
    grid = np.array([[0.0, 0.0], [1.0, 0.0], [1.5, 1.5]])
    r2 = (grid ** 2).sum(1)
    truth = -0.5 * r2 + 0.5 * r2 / 0.49 + 2 * np.log(0.7)
    est = ClassifierRatio("mlp", seed=1, stop="loss").fit(data, sim)
    assert est.clf.steps[-1][1].n_iter_ > 12
    assert np.max(np.abs(est.log_ratio(grid) - truth)) < 0.5


def _spread_example(n1=2000, n0=16000):
    rng = np.random.default_rng(8)
    grid = np.array([[0.0, 0.0], [1.0, 0.0], [1.5, 1.5]])
    r2 = (grid ** 2).sum(1)
    truth = -0.5 * r2 + 0.5 * r2 / 0.49 + 2 * np.log(0.7)
    return rng.normal(0, 1.0, (n1, 2)), rng.normal(0, 0.7, (n0, 2)), grid, truth


@pytest.mark.parametrize("kw", [{"balance": True}, {"warm_start": True}])
def test_mlp_stop_on_loss_balance_and_warm_start(kw):
    data, sim, grid, truth = _spread_example()
    est = ClassifierRatio("mlp", seed=1, stop="loss", **kw).fit(data, sim)
    assert np.max(np.abs(est.log_ratio(grid) - truth)) < 0.6
    first = est.log_ratio(grid)
    scaler = est.clf.steps[0][1]
    est.fit(data, sim)  # a refit stays close to the truth
    assert np.max(np.abs(est.log_ratio(grid) - truth)) < 0.6
    if "warm_start" in kw:
        assert est.clf.steps[0][1] is scaler
        assert not np.array_equal(est.log_ratio(grid), first)


def test_mlp_stop_on_loss_weights():
    """Unit data weights change nothing; weights concentrated on half the data tilt the ratio to it."""
    data, sim, grid, _ = _spread_example()
    a = ClassifierRatio("mlp", seed=1, stop="loss").fit(data, sim).log_ratio(grid)
    b = ClassifierRatio("mlp", seed=1, stop="loss").fit(data, sim, weight=np.ones(len(data))).log_ratio(grid)
    assert np.allclose(a, b, atol=0.05)
    w = np.where(data[:, 0] > 0, 1.9, 0.1)
    c = ClassifierRatio("mlp", seed=1, stop="loss").fit(data, sim, weight=w).log_ratio(np.array([[1.0, 0], [-1.0, 0]]))
    assert c[0] - c[1] > 1.0


def test_warm_start_needs_loss():
    with pytest.raises(ValueError):
        ClassifierRatio("mlp", warm_start=True)
