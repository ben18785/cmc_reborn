"""Stability of plain CMC runs (calibration of the instability flag; branch tf-diagnose). Rule
`stability` in workflow/diagnostics.smk.

    python workflow/scripts/stability.py --fits DIR [DIR ...] --out OUT.md

Per example and method, over the second half of the sweeps (range over seeds): the sd of log data
ED (how much the fit swings), the 90%/50% quantile ratio of the data ED, the median smallest ESS
straight after a reweighting as a fraction of the particles, and the median fraction of clipped log
ratios (the last two only for runs that record them). `flag` applies the proposed rule: sd of log ED
> 0.85, or ESS fraction < 0.05, or clipped fraction > 0.05."""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--fits", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--methods", default="iter_mlp,iter_bins,iter_logistic")
a = ap.parse_args()
keep = set(a.methods.split(","))
runs = defaultdict(list)
for d in a.fits:
    for f in sorted(glob.glob(os.path.join(d, "*", "*_seed*.json"))):
        r = json.load(open(f))
        if r["method"] not in keep:
            continue
        h = [x for x in r["history"] if x.get("ed_fit_mean") is not None]
        if len(h) < 10:
            continue
        v = np.log([x["ed_fit_mean"] for x in h])[len(h) // 2:]
        h2 = h[len(h) // 2:]
        N = r["settings"]["n_particles"]
        ess = np.median([x["ess_pre_min"] / N for x in h2]) if "ess_pre_min" in h2[-1] else np.nan
        clip = np.median([x["frac_clip"] for x in h2]) if "frac_clip" in h2[-1] else np.nan
        src = os.path.basename(os.path.dirname(os.path.normpath(d)))
        runs[(r["example"], r["method"], src)].append(
            (np.std(v), np.exp(np.percentile(v, 90) - np.percentile(v, 50)), ess, clip))


def rng_(x, p=2):
    x = [z for z in x if np.isfinite(z)]
    return "--" if not x else f"{min(x):.{p}f}-{max(x):.{p}f}"


rows = ["| example | method | source | sd log ED | 90%/50% | ESS fraction | clipped | flag |", "|" + "---|" * 8]
for (e, m, src), z in sorted(runs.items()):
    sd, q, ess, clip = (np.array(c) for c in zip(*z))
    flag = (sd > 0.85) | (np.nan_to_num(ess, nan=1.0) < 0.05) | (np.nan_to_num(clip) > 0.05)
    rows.append(f"| {e} | {m} | {src} | {rng_(sd)} | {rng_(q, 1)} | {rng_(ess, 3)} | {rng_(clip, 3)} | "
                f"{int(flag.sum())}/{len(flag)} |")
open(a.out, "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
