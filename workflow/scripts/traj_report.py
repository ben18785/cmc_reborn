"""Report of the trajectory-feature runs (config/traj.yaml; rule `traj_report` in workflow/diagnostics.smk).

    python workflow/scripts/traj_report.py --res results_traj --config config/traj.yaml --out DIR

report.md
  1. classifier-only check (results_traj/classcheck, if present): held-out AUC and Jeffreys
     divergence estimate per example, block, spread shrink and feature map (mean and range over reps);
  2. per example and method (range over seeds): final data ED, floor, the stability statistics of
     workflow/scripts/stability.py over the second half of the sweeps (sd log data ED, ESS straight
     after reweighting as a fraction of the particles, clipped fraction, flag), and a spread summary
     of the fitted population simulated against the data's: birth-death, the Fano factor of X1
     across cells averaged over times; growth, the sd of log P across cells at dose 10 averaged over
     times; transfection, the sd across cells averaged over times.
traces.png: data ED per sweep. fit_vs_data.png (seed 1): birth-death, mean and Fano factor of X1 over
time; growth, mean and sd of log P at dose 10; transfection, 10/50/90% quantiles and sd over time."""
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
METHODS = ["iter_mlp", "iter_mlp_incr", "iter_mlp_summ", "iter_mlp_loss", "npmle"]
LABEL = {"iter_mlp": "CMC raw", "iter_mlp_incr": "CMC incr", "iter_mlp_summ": "CMC raw+summ",
         "iter_mlp_loss": "CMC raw, stop loss", "npmle": "NPMLE (exact)"}
COL = {"iter_mlp": "#2a6fdb", "iter_mlp_incr": "#e08a1e", "iter_mlp_summ": "#2e9e5b", "iter_mlp_loss": "#c0392b",
       "npmle": "#333333"}
rng = np.random.default_rng(0)


def rng_(x, p=3):
    x = [z for z in x if z is not None and np.isfinite(z)]
    return "--" if not x else (f"{min(x):.{p}f}" if len(x) == 1 else f"{min(x):.{p}f}-{max(x):.{p}f}")


out = []

# 1. classifier-only check
cc = sorted(glob.glob(os.path.join(a.res, "classcheck", "*.json")))
if cc:
    out += ["## Classifier-only check (no CMC)", "",
            "Data: true population; pushforward: the same with its log-parameter spread shrunk by s. "
            "mlp early stopping on validation accuracy (v3) or log-loss (stop loss). Held-out AUC and Jeffreys divergence estimate E_data[log r] - E_push[log r] (mean over reps, "
            "range in brackets). s = 0 is the null control.", "",
            "| example | block | s | classifier | AUC | Jeffreys | log-loss | epochs |", "|" + "---|" * 8]
    for f in cc:
        z = json.load(open(f))
        g = defaultdict(list)
        for r in z["rows"]:
            lab = r["features"] if r.get("kind", "mlp") != "mlp" or r.get("stop", "acc") == "acc" else r["features"] + ", stop loss"
            if r.get("kind", "mlp") != "mlp":
                lab = r["kind"] + " " + lab
            g[(r["block"], r["shrink"], lab)].append(r)
        for (b, s, ft), rs in g.items():
            auc = [r["auc"] for r in rs]
            jf = [r["jeffreys"] for r in rs]
            ll = [r["logloss"] for r in rs]
            out.append(f"| {z['example']} | {b} | {s:g} | {ft} | {np.mean(auc):.3f} ({min(auc):.3f}-{max(auc):.3f}) | "
                       f"{np.mean(jf):.3f} ({min(jf):.3f}-{max(jf):.3f}) | {np.mean(ll):.4f} | "
                       f"{','.join(str(r['n_iter']) for r in rs)} |")
    out.append("")


# 2. CMC fits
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
    return np.std(v), ess, clip, flag, h, float(np.exp(np.median(v)))


def setup(e):
    """the data of an example and a function (fitted population draws -> simulated block) and its
    summaries: (times, [(name, summary function)])"""
    ex = cfg["examples"][e]
    model = make_model(ex["kind"], **ex["model"])
    t = np.array(model.meta["times"], float)
    if ex["kind"] == "growth":  # block 1: dose 10, (log R, log P) per time
        blk = 1
        sumf = [("mean log P (dose 10)", lambda q: q[:, 1::2].mean(0)),
                ("sd log P (dose 10)", lambda q: q[:, 1::2].std(0))]
        sim = lambda th: model.simulate(th, rng)[:, model.blocks[1]]
    elif ex["kind"] == "bd_ssa":
        blk = 0
        sumf = [("mean X1", lambda q: q[:, 0::2].mean(0)),
                ("Fano factor X1", lambda q: q[:, 0::2].var(0) / np.maximum(q[:, 0::2].mean(0), 1e-9))]
        sim = lambda th: model.observe_cols(th, model.blocks[0], rng)
    else:  # transfection
        blk = 0
        sumf = [("quantiles 10/50/90%", lambda q: np.quantile(q, [0.1, 0.5, 0.9], axis=0)),
                ("sd across cells", lambda q: q.std(0))]
        sim = lambda th: model.simulate(th, rng)[:, model.blocks[0]]
    return model, blk, t, sumf, sim


runs = defaultdict(list)
for f in sorted(glob.glob(os.path.join(a.res, "fits", "*", "*_seed*.json"))):
    r = json.load(open(f))
    runs[(r["example"], r["method"])].append(r)

out += ["## CMC with each feature map", "",
        "Final data ED, median data ED over the second half of the sweeps, stability statistics (second half of the sweeps) and the spread summary of the "
        "fitted population (spread: Fano factor of X1 for birth-death, sd of log P at dose 10 for growth, "
        "sd across cells for transfection; averaged over times) against the data's. Ranges over seeds.", "",
        "| example | method | seeds | final data ED | median data ED (2nd half) | floor | sd log ED | ESS fraction | clipped | flag | spread fit | spread data |",
        "|" + "---|" * 12]
sims = {}  # (e, m, seed) -> simulated block of the fitted population
for e in examples:
    model, blk, t, sumf, sim = setup(e)
    for m in METHODS:
        rs = sorted(runs.get((e, m), []), key=lambda r: r["seed"])
        if not rs:
            continue
        fin = [float(np.mean(r["final"]["ed_fit"])) for r in rs]
        floor = [float(np.nanmean(r["final"]["floor_fit"])) for r in rs]
        sp_fit, sp_dat = [], []
        for r in rs:
            y = np.load(os.path.join(a.res, "data", f"{e}_seed{r['seed']}.npz"))[f"block{blk}"]
            pop = np.load(os.path.join(a.res, "fits", e, f"{m}_seed{r['seed']}.npz"))["pop_draws"][0]
            q = sim(pop[rng.integers(len(pop), size=4000)].astype(float))
            sims[(e, m, r["seed"])] = q
            sp_fit.append(float(np.mean(sumf[1][1](q))))
            sp_dat.append(float(np.mean(sumf[1][1](y))))
        st = [stats(r) for r in rs]
        if m == "npmle" or all(s is None for s in st):
            out.append(f"| {e} | {LABEL[m]} | {len(rs)} | {rng_(fin)} | -- | {rng_(floor)} | -- | -- | -- | -- | "
                       f"{rng_(sp_fit, 2)} | {rng_(sp_dat, 2)} |")
            continue
        st = [s for s in st if s is not None]
        out.append(f"| {e} | {LABEL[m]} | {len(rs)} | {rng_(fin)} | {rng_([s[5] for s in st])} | {rng_(floor)} | {rng_([s[0] for s in st], 2)} | "
                   f"{rng_([s[1] for s in st])} | {rng_([s[2] for s in st])} | {sum(s[3] for s in st)}/{len(st)} | "
                   f"{rng_(sp_fit, 2)} | {rng_(sp_dat, 2)} |")
open(os.path.join(a.out, "report.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))

# traces
fig, axes = plt.subplots(1, len(examples), figsize=(4 * len(examples), 3.4), squeeze=False)
for ax, e in zip(axes[0], examples):
    for m in METHODS:
        for k, r in enumerate(sorted(runs.get((e, m), []), key=lambda r: r["seed"])):
            if m == "npmle":
                ax.axhline(np.mean(r["final"]["ed_fit"]), color=COL[m], lw=0.8, ls="--",
                           label=LABEL[m] if k == 0 else None)
                continue
            h = [x for x in r["history"] if x.get("ed_fit_mean") is not None]
            ax.plot([x["sweep"] for x in h], [x["ed_fit_mean"] for x in h], color=COL[m], lw=0.7, alpha=0.8,
                    label=LABEL[m] if k == 0 else None)
    ax.set_yscale("log")
    ax.set_title(e, fontsize=9)
    ax.set_xlabel("sweep")
    ax.set_ylabel("data ED")
axes[0, 0].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(a.out, "traces.png"), dpi=130)

# fit against data, seed 1
fig, axes = plt.subplots(2, len(examples), figsize=(4 * len(examples), 6), squeeze=False)
for j, e in enumerate(examples):
    model, blk, t, sumf, sim = setup(e)
    y = np.load(os.path.join(a.res, "data", f"{e}_seed1.npz"))[f"block{blk}"]
    for i, (name, fn) in enumerate(sumf):
        ax = axes[i, j]
        d = np.atleast_2d(fn(y))
        for k, row in enumerate(d):
            ax.plot(t, row, "o", color="k", ms=3, label="data" if k == 0 else None)
        for m in METHODS:
            if (e, m, 1) not in sims:
                continue
            for k, row in enumerate(np.atleast_2d(fn(sims[(e, m, 1)]))):
                ax.plot(t, row, color=COL[m], lw=1.1, ls="--" if m == "npmle" else "-",
                        label=LABEL[m] if k == 0 else None)
        ax.set_ylabel(name, fontsize=8)
        if i == 0:
            ax.set_title(e, fontsize=9)
        else:
            ax.set_xlabel("time")
axes[0, 0].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(a.out, "fit_vs_data.png"), dpi=130)
