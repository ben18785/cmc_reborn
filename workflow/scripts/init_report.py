"""Sensitivity to the initial distribution p(theta) (config/init.yaml; rule init_report in
workflow/diagnostics.smk).

    python workflow/scripts/init_report.py --res results_init --config config/init.yaml --out DIR

Per example and ratio (bal, exact), each start against the default start on the same data (range over seeds):
data ED, theta ED to the truth, energy distance between the two fitted populations (d_default; scaled by the
true sds, over the parameters that vary in the truth; d_all: all parameters, scaled by the prior as theta ED is), the largest |difference of means| in units of the true sd, and the sd ratio start / default (smallest and
largest over parameters), after half the sweeps and at the end. The start `rep` is the default start with another
algorithm seed: its d_default is the Monte Carlo noise level. spread.png: fitted mean and sd of each
parameter by start, seed 1, true values as lines."""
import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cmc.metrics import energy_distance  # noqa: E402
from cmc.models import make_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--res", required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
cfg = yaml.safe_load(open(a.config))
runs = {}
for f in sorted(glob.glob(os.path.join(a.res, "fits", "*", "*_seed*.json"))):
    r = json.load(open(f))
    r["pop"] = np.load(f.replace(".json", ".npz"))["pop_draws"][0].astype(float)
    runs[(r["example"], r["method"], r["seed"])] = r


def rng_(x, p=3):
    x = [z for z in x if z is not None and np.isfinite(z)]
    return "--" if not x else (f"{min(x):.{p}f}" if len(x) == 1 else f"{min(x):.{p}f}-{max(x):.{p}f}")


rows = ["| example | ratio | start | seeds | data ED | floor | theta ED | d_default | d_all | max mean shift / true sd (half) | (end) | "
        "sd ratio to default (half) | (end) |", "|" + "---|" * 13]
panels = []
for e, ex in cfg["examples"].items():
    mod = make_model(ex.get("kind", e), **ex["model"])
    pscale = (mod.upper - mod.lower) / np.sqrt(12) if mod.lower is not None else mod.prior_sd
    for pre in ("exact", "bal"):
        meths = [m for m in ex["methods"] if m.startswith(pre + "_")]
        if not meths:
            continue
        for m in meths:
            q = defaultdict(list)
            for s in cfg["seeds"]:
                r, d = runs.get((e, m, s)), runs.get((e, pre + "_default", s))
                if r is None or d is None:
                    continue
                F = r["final"]
                t = np.array(F["truth_sd"] if F["truth_sd"] else d["final"]["sd"])  # real data: the default fit's sds
                k = t > 1e-3
                q["ed"].append(float(np.mean(F["ed_fit"])))
                q["fl"].append(F["floor_fit"])
                q["th"].append(F.get("ed_theta"))
                if m != pre + "_default":
                    q["dd"].append(energy_distance(r["pop"][:, k], d["pop"][:, k], scale=t[k]))
                    q["da"].append(energy_distance(r["pop"], d["pop"], scale=pscale))
                h, hd = r["history"], d["history"]
                for key, i in (("half", len(h) // 2 - 1), ("end", None)):
                    src, srd = (F, d["final"]) if i is None else (h[i], hd[i])
                    q["dm_" + key].append(float(np.max(np.abs(np.array(src["mean"]) - srd["mean"])[k] / t[k])))
                    q["sr_" + key] += list((np.array(src["sd"]) / np.array(srd["sd"]))[k])
            if q:
                rows.append(f"| {e} | {pre} | {m[len(pre) + 1:]} | {len(q['ed'])} | {rng_(q['ed'])} | {rng_(q['fl'])} | "
                            f"{rng_(q['th'])} | {rng_(q['dd'])} | {rng_(q['da'])} | {rng_(q['dm_half'], 2)} | {rng_(q['dm_end'], 2)} | "
                            f"{rng_(q['sr_half'], 2)} | {rng_(q['sr_end'], 2)} |")
        panels.append((e, pre, meths))
open(os.path.join(a.out, "report.md"), "w").write("\n".join(rows) + "\n")
print("\n".join(rows))

fig, axes = plt.subplots(len(panels), 2, figsize=(12, 2.6 * len(panels)), squeeze=False)
for (e, pre, meths), axs in zip(panels, axes):
    for j, m in enumerate(meths):
        r = runs.get((e, m, 1))
        if r is None:
            continue
        F = r["final"]
        x = np.arange(len(F["mean"])) + (j - len(meths) / 2) * 0.09
        axs[0].plot(x, (np.array(F["mean"]) - (F["truth_mean"] or 0.0)) / np.maximum(F["truth_sd"] or 1.0, 1e-3), "o", ms=4, label=m)
        axs[1].plot(x, np.array(F["sd"]) / np.maximum(F["truth_sd"] or 1.0, 1e-3), "o", ms=4)
    for ax, y0, lab in ((axs[0], 0, "(mean - true) / true sd"), (axs[1], 1, "sd / true sd")):
        ax.axhline(y0, color="k", lw=0.6)
        ax.set_title(f"{e} ({pre})", fontsize=9)
        ax.set_ylabel(lab, fontsize=8)
        ax.set_xticks(range(len(F["mean"])))
    axs[0].legend(fontsize=6, frameon=False, ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(a.out, "spread.png"), dpi=130)
