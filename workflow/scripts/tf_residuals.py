"""Residuals of the real transfection cells from their best-fitting ODE curve (diagnostic, branch
tf-diagnose), for the residual-transplant twins of config/tfdiag4.yaml. Rule `tf_residuals` in
workflow/diagnostics.smk.

    python workflow/scripts/tf_residuals.py --data DATA.npz --fits FIT1.npz [...] --out OUT.npz

Each cell's best curve is the closest (least squares) mean trajectory among the exact-likelihood fits'
atoms and jittered copies of them (sd 0.15 on every log parameter, 5 copies)."""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from tf_common import best_curve_residuals  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--fits", nargs="+", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
y = np.load(a.data)["block0"]
r = best_curve_residuals(y, np.vstack([np.load(f)["draws"] for f in a.fits]))
np.savez_compressed(a.out, resid=r)
print(a.out, "rms", np.sqrt((r ** 2).mean()))
