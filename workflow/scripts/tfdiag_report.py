"""Report of the transfection diagnostics (config/tfdiag.yaml, config/tfdiag2.yaml).

    python workflow/scripts/tfdiag_report.py --fits results_tfdiag/fits [results_tfdiag2/fits ...] --out DIR

Per example and method (means over seeds): the final data ED (fit.py's ed_fit, the full trajectory),
its median, minimum and maximum over the second half of the sweeps (how much the iteration swings),
the final theta ED (synthetic data), the smallest ESS straight after a reweighting as a fraction of
the particles, the fraction of clipped log ratios, and the fitted cell-to-cell sd of log offset and
log sigma. Writes report.md and traces.png (data ED per sweep, one panel per example)."""
import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--fits", nargs="+", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

runs = defaultdict(list)
for d in a.fits:
    for f in sorted(glob.glob(os.path.join(d, "*", "*_seed*.json"))):
        r = json.load(open(f))
        runs[(r["example"], r["method"])].append(r)

rows = ["| example | method | final data ED | 2nd-half median | 2nd-half min | 2nd-half max | final θ ED | "
        "min ESS after reweighting | clipped | sd log offset | sd log σ | minutes |",
        "|" + "---|" * 12]
examples = sorted({e for e, _ in runs})
fig, axes = plt.subplots(len(examples), 1, figsize=(9, 2.6 * len(examples)), squeeze=False)
for ax, e in zip(axes[:, 0], examples):
    for (e2, m), rs in sorted(runs.items()):
        if e2 != e:
            continue
        fin, med, lo, hi, th, essm, clip, sdo, sds, mins = ([] for _ in range(10))
        for k, r in enumerate(rs):
            h = [x for x in r["history"] if x.get("ed_fit_mean") is not None]
            v = np.array([x["ed_fit_mean"] for x in h])
            half = v[len(v) // 2:]
            fin.append(float(np.mean(r["final"]["ed_fit"])))
            med.append(np.median(half))
            lo.append(half.min())
            hi.append(half.max())
            if r["final"].get("ed_theta") is not None:
                th.append(r["final"]["ed_theta"])
            if "ess_pre_min" in h[-1]:
                N = r["settings"]["n_particles"]
                essm.append(np.median([x["ess_pre_min"] for x in h[len(h) // 2:]]) / N)
                clip.append(np.median([x["frac_clip"] for x in h[len(h) // 2:]]))
            sd = r["final"]["sd"]
            sdo.append(sd[4])
            sds.append(sd[5])
            mins.append(r["final"]["seconds"] / 60)
            ax.plot([x["sweep"] / len(h) for x in h], v, lw=0.7, alpha=0.8, label=m if k == 0 else None,
                     color=plt.cm.tab10(sorted({mm for ee, mm in runs if ee == e}).index(m) % 10))

        def f(x, p=3):
            return f"{np.mean(x):.{p}f}" if len(x) else "--"
        rows.append(f"| {e} | {m} | {f(fin)} | {f(med)} | {f(lo)} | {f(hi)} | {f(th)} | {f(essm)} | {f(clip)} | "
                    f"{f(sdo, 2)} | {f(sds, 2)} | {f(mins, 0)} |")
    ax.set_yscale("log")
    ax.set_title(e, fontsize=9)
    ax.set_ylabel("data ED")
    ax.legend(fontsize=6, ncol=4, frameon=False)
axes[-1, 0].set_xlabel("fraction of sweeps")
fig.tight_layout()
fig.savefig(os.path.join(a.out, "traces.png"), dpi=130)
open(os.path.join(a.out, "report.md"), "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
