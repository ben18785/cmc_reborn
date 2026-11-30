"""Options added for the scaling studies (config/scale.yaml): more genes, gene modules, subsampling
real data, principal-component features on counts. The defaults must give the original behaviour."""
import numpy as np
from scipy.stats import poisson

from cmc.models import GeneExpression, make_snapshot_data, subsample_blocks


def _legacy_gene_latent(theta, times, capture):
    k = np.exp(theta[:, :3])
    g = np.exp(theta[:, 3:])
    lam = (k / g)[:, None, :] * (1 - np.exp(-g[:, None, :] * times[None, :, None]))
    return (capture * lam).reshape(theta.shape[0], -1)


def test_gene_default_unchanged():
    m = GeneExpression()
    assert m.p == 6 and m.param_names == ["log_k1", "log_k2", "log_k3", "log_g1", "log_g2", "log_g3"]
    assert np.allclose(m.pop_mean, np.log([40.0, 20.0, 80.0, 0.3, 0.5, 0.2]))
    sds = np.array([0.3, 0.3, 0.3, 0.2, 0.2, 0.2])
    C = np.eye(6)
    C[:3, :3] = 0.6 + 0.4 * np.eye(3)
    assert np.array_equal(m.pop_cov, C * np.outer(sds, sds))
    assert np.allclose(m.lower, np.log([1, 1, 1, 0.05, 0.05, 0.05]))
    assert np.allclose(m.upper, np.log([300, 300, 300, 2, 2, 2]))
    assert [b.tolist() for b in m.blocks] == [[3 * k, 3 * k + 1, 3 * k + 2] for k in range(8)]
    assert "n_genes" not in m.meta
    th = m.sample_prior(50, np.random.default_rng(0))
    assert np.array_equal(m.latent(th), _legacy_gene_latent(th, m.times, m.capture))
    assert np.array_equal(m.latent_cols(th, m.blocks[4]), m.latent(th)[:, m.blocks[4]])


def test_gene_more_genes():
    m = GeneExpression(n_genes=6)
    assert m.p == 12 and m.n_out == 48 and all(len(b) == 6 for b in m.blocks)
    d = GeneExpression()
    # the first three genes keep the original population
    assert np.allclose(m.pop_mean[:3], d.pop_mean[:3]) and np.allclose(m.pop_mean[6:9], d.pop_mean[3:])
    assert np.all(np.linalg.eigvalsh(m.pop_cov) > 0)
    th = m.sample_population(40, np.random.default_rng(1))
    lat = m.latent(th)
    assert lat.shape == (40, 48)
    k, g = np.exp(th[:, 4]), np.exp(th[:, 10])
    t = m.times[2]
    assert np.allclose(lat[:, 2 * 6 + 4], m.capture * k / g * (1 - np.exp(-g * t)))
    for b in (m.blocks[0], m.blocks[5], np.array([3, 17, 40])):
        assert np.allclose(m.latent_cols(th, b), lat[:, b])
    data = make_snapshot_data(m, 20, np.random.default_rng(2))
    assert all(x.shape == (20, 6) for x in data)


def test_gene_modules():
    m = GeneExpression(n_genes=30, n_modules=2)
    assert m.p == 4 and m.param_names == ["log_a1", "log_a2", "log_b1", "log_b2"]
    assert m.n_out == 8 * 30 and all(len(b) == 30 for b in m.blocks)
    rng = np.random.default_rng(3)
    th = m.sample_population(25, rng)
    lat = m.latent(th)
    i = 7  # gene 8, module 2 (index 1)
    assert m.module[i] == 1
    k = np.exp(th[:, 1] + m.u[i])
    g = np.exp(th[:, 3] + m.v[i])
    t = m.times[5]
    assert np.allclose(lat[:, 5 * 30 + i], m.capture * k / g * (1 - np.exp(-g * t)))
    assert np.allclose(m.latent_cols(th, m.blocks[5]), lat[:, m.blocks[5]])
    q = m.observe(lat[:, m.blocks[5]], rng)
    assert np.allclose(m.log_lik(lat[:, m.blocks[5]], q), poisson.logpmf(q, lat[:, m.blocks[5]]).sum(1))
    # more genes share the same module parameters: p stays 4
    assert GeneExpression(n_genes=100, n_modules=2).p == 4


def test_subsample_blocks():
    rng = np.random.default_rng(0)
    blocks = [np.arange(95)[:, None].astype(float), np.arange(40)[:, None].astype(float)]
    sub = subsample_blocks(blocks, 0.25, np.random.default_rng([0, 1]))
    assert [len(s) for s in sub] == [24, 10]
    assert all(np.all(np.diff(s[:, 0]) > 0) and set(s[:, 0]) <= set(b[:, 0]) for s, b in zip(sub, blocks))
    again = subsample_blocks(blocks, 0.25, np.random.default_rng([0, 1]))
    assert all(np.array_equal(a, b) for a, b in zip(sub, again))
    other = subsample_blocks(blocks, 0.25, np.random.default_rng([0, 2]))
    assert not np.array_equal(sub[0], other[0])
    assert [len(s) for s in subsample_blocks(blocks, 1.0, rng)] == [95, 40]


def test_pca_features_on_counts_run():
    from cmc.infer import Settings, iterate_blocks

    m = GeneExpression(n_genes=10, n_modules=2, times=(1, 4))
    rng = np.random.default_rng(4)
    data = make_snapshot_data(m, 200, rng)
    s = Settings(ratio="mlp", n_particles=600, n_fit=400, n_reps=2, n_sweeps=2, features="pca3", seed=1,
                 rejuv="always")
    res = iterate_blocks(m, data, [0, 1], s)
    assert np.all(np.isfinite(res["theta"])) and np.all(np.isfinite(res["logw"]))
    assert res["history"][-1]["frac_clip"] < 1.0
