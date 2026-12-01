"""Report of the stop-loss runs (config/stoploss.yaml): each arm against the v3 iter_mlp fits.

    python workflow/scripts/stoploss_report.py --res results_stoploss --config config/stoploss.yaml --out DIR

report.md, per example and arm (range over seeds): final data ED, its median over the second half of the sweeps, floor, final theta ED (synthetic data),
fitted over true sd (mean over the parameters that vary, synthetic data), sd of log data ED and median ESS fraction and
clipped fraction over the second half of the sweeps (as workflow/scripts/stability.py), minutes. The
v3 iter_mlp rows are the results_stability reruns (which carry the per-sweep diagnostics)."""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--res", required=True)
ap.add_argument("--base", nargs="+", default=["results_stability"])
ap.add_argument("--arms", default="iter_mlp,mlp_loss,mlp_loss_bal,mlp_loss_warm")
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
cfg = yaml.safe_load(open(a.config))
arms = a.arms.split(",")
runs = defaultdict(list)
for d in dict.fromkeys((*a.base, a.res)):
    for f in sorted(glob.glob(os.path.join(d, "fits", "*", "*_seed*.json"))):
        r = json.load(open(f))
        if r["method"] in arms and r["example"] in cfg["examples"]:
            runs[(r["example"], r["method"])].append(r)


def rng_(x, p=3):
    x = [z for z in x if z is not None and np.isfinite(z)]
    return "--" if not x else f"{min(x):.{p}f}-{max(x):.{p}f}"


rows = ["| example | arm | seeds | data ED | 2nd-half median ED | floor | theta ED | fitted/true sd | sd log ED | ESS fraction | clipped | minutes |",
        "|" + "---|" * 12]
for e in cfg["examples"]:
    for m in arms:
        rs = runs.get((e, m), [])
        if not rs:
            continue
        ed, fl, th, sdr, sl, es, cl, mins, md = ([] for _ in range(9))
        for r in rs:
            F = r["final"]
            ed.append(float(np.mean(F["ed_fit"])))
            fl.append(float(np.nanmean(F["floor_fit"])))
            th.append(F.get("ed_theta"))
            if F.get("truth_sd") and F.get("sd"):
                t = np.array(F["truth_sd"])
                k = t > 1e-3  # parameters fixed in the generating population have no ratio
                sdr.append(float(np.mean(np.array(F["sd"])[k] / t[k])))
            mins.append(F["seconds"] / 60 if F.get("seconds") is not None else None)
            h = [x for x in r["history"] if x.get("ed_fit_mean") is not None]
            h = h[len(h) // 2:]
            md.append(float(np.median([x["ed_fit_mean"] for x in h])) if h else None)
            if len(h) > 4 and "ess_pre_min" in h[-1]:
                sl.append(float(np.std(np.log([x["ed_fit_mean"] for x in h]))))
                es.append(float(np.median([x["ess_pre_min"] for x in h])) / r["settings"]["n_particles"])
                cl.append(float(np.median([x["frac_clip"] for x in h])))
        rows.append(f"| {e} | {m} | {len(rs)} | {rng_(ed)} | {rng_(md)} | {rng_(fl)} | {rng_(th)} | {rng_(sdr, 2)} | {rng_(sl, 2)} | "
                    f"{rng_(es, 2)} | {rng_(cl)} | {rng_(mins, 0)} |")
open(os.path.join(a.out, "report.md"), "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
