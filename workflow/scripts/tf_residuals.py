"""Residuals of the real transfection cells from their best-fitting ODE curve (diagnostic, branch
tf-diagnose), for the residual-transplant twins of config/tfdiag4.yaml.

    python workflow/scripts/tf_residuals.py --data results_tfdiag/data/tf_egfp_seed1.npz \
        --fits results_tfdiag/fits/tf_egfp/iter_exact_seed{1,2,3}.npz --out data/transfection/residuals_egfp.npz

Each cell's best curve is the closest (least squares) mean trajectory among the exact-likelihood fits'
atoms and jittered copies of them (sd 0.15 on every log parameter, 5 copies)."""
import argparse

import numpy as np

from cmc.models import make_model

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--fits", nargs="+", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
y = np.load(a.data)["block0"]
th = np.vstack([np.load(f)["draws"] for f in a.fits])
rng = np.random.default_rng(0)
th = np.vstack([th] + [th + rng.normal(0, 0.15, th.shape) for _ in range(5)])
mu = make_model("transfection").mean(th)
best = np.empty_like(y)
for s in range(0, len(y), 500):
    d2 = (y[s:s + 500] ** 2).sum(1)[None] - 2 * mu @ y[s:s + 500].T + (mu ** 2).sum(1)[:, None]
    best[s:s + 500] = mu[d2.argmin(0)]
np.savez_compressed(a.out, resid=y - best)
print(a.out, "rms", np.sqrt(((y - best) ** 2).mean()))
