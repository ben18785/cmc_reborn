"""Figure: the exact-likelihood fit (iter_exact, the NPMLE that CMC targets) against the real
transfection data. Rule `tf_fit_vs_data` in workflow/diagnostics.smk.

    python workflow/scripts/tf_fit_vs_data.py --res results_tfdiag --out FIG.png

Rows eGFP, d2eGFP. Columns: four cells and their best ODE curves; 10/50/90% across cells over time
(data and cells simulated from the fit); mean slope per hour, data minus fit (+-2 SE); mean residual
from each cell's best ODE curve, with the synthetic twin's for reference."""
import argparse
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from tf_common import best_curve_residuals  # noqa: E402

from cmc.models import make_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--res", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()


def load(ex):
    y = np.load(f"{a.res}/data/{ex}_seed1.npz")["block0"]
    th = [np.load(f"{a.res}/fits/{ex}/iter_exact_seed{k}.npz")["draws"] for k in (1, 2, 3)]
    return y, th


m = make_model("transfection")
t = np.arange(1, 31)
DATA, MOD, TW = "#222222", "#2a78b5", "#9a9a9a"
y_tw, th_tw = load("tf_sim")
r_tw = best_curve_residuals(y_tw, np.vstack(th_tw))
fig, ax = plt.subplots(2, 4, figsize=(15, 6.6))
for i, (ex, lab) in enumerate([("tf_egfp", "eGFP"), ("tf_d2egfp", "d2eGFP")]):
    y, th = load(ex)
    r = best_curve_residuals(y, np.vstack(th))
    best = y - r
    rng = np.random.default_rng(0)
    s = m.simulate_cols(th[0][rng.integers(0, len(th[0]), 20000)], np.arange(30), rng)
    a0 = ax[i, 0]
    for k, c in enumerate(rng.choice(len(y), 4, replace=False)):
        a0.plot(t, y[c], ".", ms=3.5, color=plt.cm.tab10(k))
        a0.plot(t, best[c], "-", lw=1.2, color=plt.cm.tab10(k))
    a0.set_title(f"{lab}: 4 cells (dots) and best ODE curve", fontsize=9)
    a1 = ax[i, 1]
    for q, ls in [(10, ":"), (50, "-"), (90, ":")]:
        a1.plot(t, np.percentile(y, q, 0), ls, color=DATA, lw=1.5, label="data" if q == 50 else None)
        a1.plot(t, np.percentile(s, q, 0), ls, color=MOD, lw=1.5, label="fit" if q == 50 else None)
    a1.set_title("10/50/90% across cells: agree", fontsize=9)
    a1.legend(fontsize=8, frameon=False)
    a2 = ax[i, 2]
    dy, ds = np.diff(y, axis=1), np.diff(s, axis=1)
    dif = dy.mean(0) - ds.mean(0)
    se = np.sqrt(dy.var(0) / len(dy) + ds.var(0) / len(ds))
    a2.plot(t[1:], dif, color=DATA, lw=1.5, label="data minus fit")
    a2.fill_between(t[1:], dif - 2 * se, dif + 2 * se, color=DATA, alpha=.25, lw=0)
    a2.axhline(0, color="#cccccc", lw=.8)
    a2.set_ylim(-0.32, 0.17)
    a2.set_title("mean slope (per hour), data minus fit, ±2 SE", fontsize=9)
    a2.legend(fontsize=8, frameon=False)
    a3 = ax[i, 3]
    for rr, col, l in [(r, DATA, f"{lab} data"), (r_tw, TW, "synthetic twin")]:
        mu, se = rr.mean(0), rr.std(0) / np.sqrt(len(rr))
        a3.plot(t, mu, color=col, lw=1.5, label=l)
        a3.fill_between(t, mu - 2 * se, mu + 2 * se, color=col, alpha=.25, lw=0)
    a3.axhline(0, color="#cccccc", lw=.8)
    a3.set_ylim(-0.16, 0.11)
    a3.set_title("mean residual from each cell's best ODE curve", fontsize=9)
    a3.legend(fontsize=8, frameon=False)
for a_ in ax.flat:
    a_.spines[["top", "right"]].set_visible(False)
    a_.tick_params(labelsize=8)
for a_ in ax[1]:
    a_.set_xlabel("time (h)", fontsize=9)
for i in range(2):
    ax[i, 0].set_ylabel("log fluorescence", fontsize=9)
fig.suptitle("Exact-likelihood fit (the NPMLE CMC targets) vs real data: "
             "the spread across cells matches, the time-course shape does not", fontsize=10)
fig.tight_layout()
fig.savefig(a.out, dpi=140)
