"""Shared helpers for the transfection diagnostics (branch tf-diagnose)."""
import numpy as np

from cmc.models import make_model


def best_curve_residuals(y, draws, n_jitter=5, jitter_sd=0.15, seed=0):
    """Each cell's residual from its best-fitting (least squares) ODE mean curve, searched over the
    given parameter draws and n_jitter jittered copies of them (sd jitter_sd on every log parameter)."""
    rng = np.random.default_rng(seed)
    th = np.vstack([draws] + [draws + rng.normal(0, jitter_sd, draws.shape) for _ in range(n_jitter)])
    mu = make_model("transfection").mean(th)
    best = np.empty_like(y)
    for s in range(0, len(y), 500):
        d2 = (y[s:s + 500] ** 2).sum(1)[None] - 2 * mu @ y[s:s + 500].T + (mu ** 2).sum(1)[:, None]
        best[s:s + 500] = mu[d2.argmin(0)]
    return y - best
