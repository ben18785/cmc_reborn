"""Bootstrap intervals from different initial distributions (config/initboot.yaml; rule initboot_report).

    python workflow/scripts/initboot_report.py --res results_initboot --config config/initboot.yaml --out DIR

Per example, ratio, start and parameter, over the seeds (data sets): the 2.5-97.5% interval over bootstrap replicates of the
fitted mean and sd, how often it contains the true value, its mean width, and, against the default start on the same
data, how often the two intervals overlap and how often the default interval contains the other start's
replicate median. Parameters with zero true sd are excluded."""
import argparse
import glob
import json
import os

import numpy as np
import yaml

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
    runs[(r["example"], r["method"], r["seed"])] = r
rows = ["| example | ratio | start | parameter | feature | seeds | covers truth | mean width / true sd | replicate median (range, relative to truth) | "
        "overlaps default | default contains median |", "|" + "---|" * 11]
for e, ex in cfg["examples"].items():
    for m in ex["methods"]:
        pre, start = m.split("_")[1], m.split("_")[2]
        ss = [s for s in cfg["seeds"] if (e, m, s) in runs]
        if not ss:
            continue
        r0 = runs[(e, m, ss[0])]
        for feat in ("mean", "sd"):
            for j, name in enumerate(r0["param_names"]):
                cov, wid, med, ov, inc = [], [], [], [], []
                for s in ss:
                    F = runs[(e, m, s)]["final"]
                    t = F["truth_sd"][j]
                    if t < 1e-3:
                        continue
                    true = F["truth_mean"][j] if feat == "mean" else t
                    x = np.array([h[feat][j] for h in runs[(e, m, s)]["history"]])
                    lo, hi = np.percentile(x, [2.5, 97.5])
                    cov.append(lo <= true <= hi)
                    wid.append((hi - lo) / t)
                    c = np.median(x)
                    med.append((c - true) / t if feat == "mean" else c / t)
                    d = runs.get((e, f"bb_{pre}_default", s))
                    if d is not None and start != "default":
                        y = np.array([h[feat][j] for h in d["history"]])
                        l2, h2 = np.percentile(y, [2.5, 97.5])
                        ov.append(lo <= h2 and l2 <= hi)
                        inc.append(l2 <= c <= h2)
                if cov:
                    rows.append(f"| {e} | {pre} | {start} | {name} | {feat} | {len(cov)} | {sum(cov)}/{len(cov)} | {np.mean(wid):.2f} | "
                                f"{min(med):.2f} to {max(med):.2f} | {sum(ov)}/{len(ov)} | {sum(inc)}/{len(inc)} |")
open(os.path.join(a.out, "report.md"), "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
