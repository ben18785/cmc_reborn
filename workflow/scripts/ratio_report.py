"""Report of the bounded-ratio and classifier-variance runs (config/ratio.yaml; rule `ratio_report` in
workflow/diagnostics.smk).

    python workflow/scripts/ratio_report.py --res results_ratio --config config/ratio.yaml --out DIR

report.md, per example and method (over seeds): final data ED (fit.py's ed_fit; range), the data ED per
sweep over the second half of the sweeps (median of the seeds' medians, smallest and largest value), the
final theta ED where the truth is known (range), the stability statistics of workflow/scripts/stability.py
over the second half (sd of log data ED, median ESS straight after reweighting as a fraction of the
particles, median clipped fraction; ranges over seeds), the median fraction of extreme estimated log
ratios (|log r| >= 8 before the alpha transform; comparable across clipped and unclipped runs) the
wall time in minutes (GitHub runners, 2 cores) and the simulator calls (forward-model evaluations as counted
by cmc.infer, millions; median over seeds). Dashed lines in the figures: final data ED
of the exact-likelihood reference, one per seed. traces_alpha.png: data ED per sweep for item 2 (plain-sweep methods left, SA
methods right). traces_var.png: the same for item 3 (plain, warm start, ensemble)."""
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

ap = argparse.ArgumentParser()
ap.add_argument("--res", required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--refs", nargs="*", default=[], help="EXAMPLE=GLOB of exact-likelihood reference fits")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
cfg = yaml.safe_load(open(a.config))
examples = list(cfg["examples"])


def base(m):  # sa_ra10_growth -> sa_ra10
    for suf in ("_growth", "_bd"):
        if m.endswith(suf):
            return m[: -len(suf)]
    return m


LABEL = {"exact": "exact likelihood (reference)", "iter_mlp": "plain (clip 8)", "ra05": "a=0.05", "ra10": "a=0.1", "ra20": "a=0.2",
         "sa_rc10": "SA + c=0.1", "sa_ra05": "SA + a=0.05", "sa_ra10": "SA + a=0.1", "sa_ra20": "SA + a=0.2",
         "iter_mlp_warm": "warm start", "iter_mlp_ens5": "ensemble K=5"}
ORDER = list(LABEL)
COL = {"iter_mlp": "#2a6fdb", "ra05": "#e8a33d", "ra10": "#d1495b", "ra20": "#7a3b8f",
       "sa_rc10": "#2a6fdb", "sa_ra05": "#e8a33d", "sa_ra10": "#d1495b", "sa_ra20": "#7a3b8f",
       "iter_mlp_warm": "#e8a33d", "iter_mlp_ens5": "#3a9d5d"}

runs = defaultdict(list)
for f in sorted(glob.glob(os.path.join(a.res, "fits", "*", "*_seed*.json"))):
    r = json.load(open(f))
    runs[(r["example"], base(r["method"]))].append(r)
for x in a.refs:  # same examples and seeds, fitted earlier: CMC with the exact EM multiplier, or the NPMLE
    e, g = x.split("=")
    runs[(e, "exact")] = [json.load(open(f)) for f in sorted(glob.glob(g))]


def stats(r):
    h = [x for x in r["history"] if x.get("ed_fit_mean") is not None]
    if len(h) < 10:  # external method: no sweeps
        return dict(med=np.nan, lo=np.nan, hi=np.nan, sdlog=np.nan, ess=np.nan, clip=np.nan, ext=np.nan,
                    minutes=r["history"][-1]["seconds"] / 60, h=[])
    h2 = h[len(h) // 2:]
    v = np.array([x["ed_fit_mean"] for x in h2])
    N = r["settings"]["n_particles"]
    return dict(med=np.median(v), lo=v.min(), hi=v.max(), sdlog=np.std(np.log(v)),
                ess=np.median([x["ess_pre_min"] / N for x in h2]),
                clip=np.median([x["frac_clip"] for x in h2]),
                ext=np.median([x.get("frac_ext", np.nan) for x in h2]),
                minutes=r["history"][-1]["seconds"] / 60, h=h)


def rng_(x, p=3):
    x = [z for z in x if z is not None and np.isfinite(z)]
    return "--" if not x else (f"{min(x):.{p}f}" if len(x) == 1 else f"{min(x):.{p}f}-{max(x):.{p}f}")


head = ("| example | method | seeds | final data ED | 2nd half median [min, max] | final θ ED | sd log ED | "
        "ESS fraction | clipped | extreme | minutes | simulator calls (M) |")
rows = [head, "|" + "---|" * 12]
for e in examples:
    for m in ORDER:
        rs = sorted(runs.get((e, m), []), key=lambda r: r["seed"])
        if not rs:
            continue
        fin = [float(np.mean(r["final"]["ed_fit"])) for r in rs]
        th = [r["final"].get("ed_theta") for r in rs]
        st = [stats(r) for r in rs]
        half = (f"{np.median([s['med'] for s in st]):.3f} [{min(s['lo'] for s in st):.3f}, "
                f"{max(s['hi'] for s in st):.3f}]")
        if not np.isfinite(st[0]["med"]):
            half = "--"
        ns = np.median([r["history"][-1].get("n_solves") or np.nan for r in rs]) / 1e6
        rows.append(f"| {e} | {LABEL[m]} | {len(rs)} | {rng_(fin)} | {half} | {rng_(th)} | "
                    f"{rng_([s['sdlog'] for s in st], 2)} | {rng_([s['ess'] for s in st])} | "
                    f"{rng_([s['clip'] for s in st])} | {rng_([s['ext'] for s in st])} | "
                    f"{rng_([s['minutes'] for s in st], 0)} | "
                    f"{f'{ns:.1f}' if np.isfinite(ns) else '--'} |")
open(os.path.join(a.out, "report.md"), "w").write("\n".join(rows) + "\n")
print("\n".join(rows))


def panel(ax, e, methods, title):
    for m in methods:
        for k, r in enumerate(sorted(runs.get((e, m), []), key=lambda r: r["seed"])):
            h = stats(r)["h"]
            ax.plot([x["sweep"] for x in h], [x["ed_fit_mean"] for x in h], color=COL[m], lw=0.6, alpha=0.8,
                    label=LABEL[m] if k == 0 else None)
    ax.set_yscale("log")
    for r in runs.get((e, "exact"), []):
        ax.axhline(float(np.mean(r["final"]["ed_fit"])), color="#333333", lw=0.7, ls="--",
                   label="exact likelihood" if r is runs[(e, "exact")][0] else None)
    ax.set_title(title, fontsize=9, pad=18)
    ax.set_xlabel("sweep")
    ax.set_ylabel("data ED")
    ax.legend(fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=5,
              columnspacing=1.0, handlelength=1.2)


ex2 = [e for e in examples if any((e, m) in runs for m in ("ra05", "ra10", "ra20"))]
if ex2:
    fig, axes = plt.subplots(len(ex2), 2, figsize=(11, 2.6 * len(ex2)), squeeze=False)
    for i, e in enumerate(ex2):
        panel(axes[i, 0], e, ["iter_mlp", "ra05", "ra10", "ra20"], f"{e}: plain sweeps")
        panel(axes[i, 1], e, ["sa_rc10", "sa_ra05", "sa_ra10", "sa_ra20"], f"{e}: stochastic approximation")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "traces_alpha.png"), dpi=120)

ex3 = [e for e in examples if any((e, m) in runs for m in ("iter_mlp_warm", "iter_mlp_ens5"))]
if ex3:
    fig, axes = plt.subplots(1, len(ex3), figsize=(4.4 * len(ex3), 3.4), squeeze=False)
    for ax, e in zip(axes[0], ex3):
        panel(ax, e, ["iter_mlp", "iter_mlp_warm", "iter_mlp_ens5"], e)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "traces_var.png"), dpi=120)
