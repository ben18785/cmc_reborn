import numpy as np

from cmc.gof import auc_from_scores, bootstrap_test, gof_statistics, p_value, simulate_replicate
from cmc.infer import Settings
from cmc.models import LinearGaussian, ScalarGaussian, make_snapshot_data

S = Settings(ratio="logistic2")


def test_auc_and_p_value():
    assert auc_from_scores(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == 0.5
    assert auc_from_scores(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert p_value(0.9, [0.5, 0.6, 0.95], "auc") == 0.5  # (1 + 1) / 4
    assert p_value(0.1, [0.5, 0.6, 0.95], "ess") == 0.25  # lower tail: nothing below
    assert p_value(0.1, [0.05, 0.6, 0.95], "ess") == 0.5


def test_statistics_separate_right_from_wrong_population():
    model = ScalarGaussian()
    rng = np.random.default_rng(0)
    data = make_snapshot_data(model, 1500, rng)
    pop = model.sample_population(20000, rng)
    right = gof_statistics(model, data, [0], pop, rng=rng, s=S, sim_mult=2, n_folds=3)
    wrong = gof_statistics(model, data, [0], pop + 1.5, rng=rng, s=S, sim_mult=2, n_folds=3)
    assert abs(right["auc"] - 0.5) < 0.05 and right["ess"] > 0.9
    assert wrong["auc"] > 0.65 and wrong["ess"] < right["ess"] and wrong["dv"] > right["dv"]
    assert len(right["blocks"]["auc"]) == 1


def test_replicate_has_data_shape_and_keeps_unfitted_blocks():
    model = LinearGaussian(p=2, n_blocks=3, d=2)
    rng = np.random.default_rng(1)
    data = make_snapshot_data(model, 50, rng)
    rep = simulate_replicate(model, model.sample_population(100, rng), None, data, [0, 2], rng)
    assert all(r.shape == d.shape for r, d in zip(rep, data))
    assert rep[1] is data[1] and not np.array_equal(rep[0], data[0])


def test_bootstrap_test_runs_both_nulls():
    model = ScalarGaussian()
    rng = np.random.default_rng(2)
    data = make_snapshot_data(model, 300, rng)
    s = Settings(ratio="logistic2", n_particles=2000, n_fit=500, n_reps=1)
    out = bootstrap_test(model, data, [0], model.sample_population(2000, rng), None, s, B=3, refit_sweeps=1,
                         sim_mult=2, n_folds=2, seed=3)
    for nl in ("norefit", "refit"):
        assert len(out["null"][nl]["auc"]) == 3
        assert all(0.25 <= v <= 1.0 for v in out["p"][nl].values())
    assert len(out["runs"][0]["refit_history"]) == 1


def test_bootstrap_test_full_refit_from_prior():
    model = ScalarGaussian()
    rng = np.random.default_rng(4)
    data = make_snapshot_data(model, 300, rng)
    s = Settings(ratio="logistic2", n_particles=2000, n_fit=500, n_reps=1)
    out = bootstrap_test(model, data, [0], model.sample_population(2000, rng), None, s, B=2, refit_sweeps=2,
                         sim_mult=2, n_folds=2, seed=5, refit_init="prior")
    assert out["refit_init"] == "prior" and len(out["runs"][1]["refit_history"]) == 2
