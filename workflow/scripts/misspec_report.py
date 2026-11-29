"""Report of the deliberate-misspecification runs (config/misspec.yaml; rule `misspec_report` in
workflow/diagnostics.smk).

    python workflow/scripts/misspec_report.py --res results_misspec --config config/misspec.yaml --out DIR

report.md, per example and method (range over seeds): the final data ED (fit.py's ed_fit, against
the replicate floor), and for the CMC runs the stability statistics of workflow/scripts/stability.py
over the second half of the sweeps (sd of log data ED, ESS straight after reweighting as a fraction
of the particles, clipped fraction) and whether the flag fires. traces.png: data ED per sweep, the
NPMLE's final data ED as a line. fit_vs_data.png: per example, a summary of the data against the
same summary simulated from each method's fitted population (seed 1): growth, the mean and sd
across cells of log P at each time for dose 10; birth-death, the mean and the Fano factor of gene 1
at each time."""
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

from cmc.models import make_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--res", required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
cfg = yaml.safe_load(open(a.config))
examples = list(cfg["examples"])
METHODS = ["iter_mlp", "sa_rc10_growth", "sa_rc10_bd", "npmle"]
LABEL = {"iter_mlp": "plain CMC", "sa_rc10_growth": "SA + c=0.1", "sa_rc10_bd": "SA + c=0.1", "npmle": "NPMLE (exact)"}
COL = {"iter_mlp": "#2a6fdb", "sa_rc10_growth": "#d1495b", "sa_rc10_bd": "#d1495b", "npmle": "#333333"}


def stats(r):
    h = [x for x in r["history"] if x.get("ed_fit_mean") is not None]
    if len(h) < 10:
        return None
    h2 = h[len(h) // 2:]
    v = np.log([x["ed_fit_mean"] for x in h2])
    N = r["settings"]["n_particles"]
    ess = np.median([x["ess_pre_min"] / N for x in h2])
    clip = np.median([x["frac_clip"] for x in h2])
    flag = (np.std(v) > 0.85) or (ess < 0.3) or (clip > 0.01)
    return np.std(v), ess, clip, flag, h


runs = defaultdict(list)
for f in sorted(glob.glob(os.path.join(a.res, "fits", "*", "*_seed*.json"))):
    r = json.load(open(f))
    r["_file"] = f
    runs[(r["example"], r["method"])].append(r)


def rng_(x, p=3):
    x = [z for z in x if z is not None and np.isfinite(z)]
    return "--" if not x else (f"{min(x):.{p}f}" if len(x) == 1 else f"{min(x):.{p}f}-{max(x):.{p}f}")


rows = ["| example | method | seeds | final data ED | floor | sd log ED | ESS fraction | clipped | flag |",
        "|" + "---|" * 9]
fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), squeeze=False)
for ax, e in zip(axes.flat, examples):
    for m in METHODS:
        rs = sorted(runs.get((e, m), []), key=lambda r: r["seed"])
        if not rs:
            continue
        fin = [float(np.mean(r["final"]["ed_fit"])) for r in rs]
        floor = [float(np.nanmean(r["final"]["floor_fit"])) for r in rs]
        st = [stats(r) for r in rs]
        if m == "npmle" or all(s is None for s in st):
            rows.append(f"| {e} | {LABEL[m]} | {len(rs)} | {rng_(fin)} | {rng_(floor)} | -- | -- | -- | -- |")
            for v in fin:
                ax.axhline(v, color=COL[m], lw=0.8, ls="--", label=LABEL[m] if v == fin[0] else None)
            continue
        st = [s for s in st if s is not None]
        rows.append(f"| {e} | {LABEL[m]} | {len(rs)} | {rng_(fin)} | {rng_(floor)} | {rng_([s[0] for s in st], 2)} | "
                    f"{rng_([s[1] for s in st])} | {rng_([s[2] for s in st])} | {sum(s[3] for s in st)}/{len(st)} |")
        for k, s in enumerate(st):
            h = s[4]
            ax.plot([x["sweep"] for x in h], [x["ed_fit_mean"] for x in h], color=COL[m], lw=0.7, alpha=0.8,
                    label=LABEL[m] if k == 0 else None)
    ax.set_yscale("log")
    ax.set_title(e, fontsize=9)
    ax.set_xlabel("sweep")
    ax.set_ylabel("data ED")
    ax.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(a.out, "traces.png"), dpi=130)
open(os.path.join(a.out, "report.md"), "w").write("\n".join(rows) + "\n")
print("\n".join(rows))

# fit against data (seed 1)
fig, axes = plt.subplots(2, 6, figsize=(17, 5.6))
rng = np.random.default_rng(0)
for j, e in enumerate(examples):
    ex = cfg["examples"][e]
    model = make_model(ex["kind"], **ex["model"])
    y = np.load(os.path.join(a.res, "data", f"{e}_seed1.npz"))["block1" if ex["kind"] == "growth" else "block0"]

    if ex["kind"] == "growth":  # block 1: dose 10, outputs (log R, log P) at each time; take log P
        t = np.array(model.meta["times"], float)

        def summ(q):
            q = q[:, 1::2]
            return q.mean(0), q.std(0)
        names = ("mean log P (dose 10)", "sd log P (dose 10)")
        sim = lambda th: model.simulate(th, rng)[:, model.blocks[1]]
    else:  # gene 1 at each time
        t = np.array(model.meta["times"], float)

        def summ(q):
            q = q[:, 0::2]
            return q.mean(0), q.var(0) / np.maximum(q.mean(0), 1e-9)
        names = ("mean X1", "Fano factor X1")
        sim = lambda th: model.observe_cols(th, model.blocks[0], rng)
    d0, d1 = summ(y)
    top, bot = axes[0, j], axes[1, j]
    top.plot(t, d0, "o", color="k", ms=4, label="data")
    bot.plot(t, d1, "o", color="k", ms=4)
    for m in METHODS:
        f = os.path.join(a.res, "fits", e, f"{m}_seed1.npz")
        if not os.path.exists(f):
            continue
        pop = np.load(f)["pop_draws"][0]
        th = pop[rng.integers(len(pop), size=2000)]
        s0, s1 = summ(sim(th))
        top.plot(t, s0, color=COL[m], lw=1.2, label=LABEL[m])
        bot.plot(t, s1, color=COL[m], lw=1.2)
    top.set_title(e, fontsize=9)
    top.set_ylabel(names[0], fontsize=8)
    bot.set_ylabel(names[1], fontsize=8)
    bot.set_xlabel("time")
    if j == 0:
        top.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(a.out, "fit_vs_data.png"), dpi=130)
