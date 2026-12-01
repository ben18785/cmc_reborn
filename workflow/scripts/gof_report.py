"""Report of the goodness-of-fit runs (config/gof.yaml; rule `gof_report` in workflow/diagnostics.smk).

    python workflow/scripts/gof_report.py --res results_gof --config config/gof.yaml --out DIR

gof.md: per example and seed, the observed statistic, its refit null (median and 5-95% range), the
p-values under the refit and the no-refit null (AUC primary; ESS, score sd, DV bound secondary), the
heuristic stability flag of the fit, and the run time; then rejection rates at 5% per group (well
specified, misspecified, real). gof_auc.png / gof_ess.png: per example, the observed statistic
(black) against the refit null (blue) and the no-refit null (orange), one column per seed."""
import argparse
import glob
import json
import os

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--res", required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
cfg = yaml.safe_load(open(a.config))


def group(ex):
    if "data_tracks" in ex or "data_csv" in ex:
        return "real"
    return "misspecified" if "generator" in ex else "well specified"


GROUPS = ["well specified", "misspecified", "real"]
runs = {}
for f in sorted(glob.glob(os.path.join(a.res, "gof", "*", "*_seed*.json"))):
    r = json.load(open(f))
    runs[(r["example"], r["seed"])] = r
examples = [e for e in cfg["examples"] if any(k[0] == e for k in runs)]
STATS = ["auc", "ess", "score_sd", "dv"]
NULLS = ["refit", "norefit"]

L = ["# Goodness-of-fit test of plain CMC fits (config/gof.yaml)", "",
     "Statistic: held-out classifier AUC between the data and simulations of the fitted population (mean over",
     "fitted blocks; cmc/gof.py). Null: B parametric-bootstrap data sets from the fitted population, each (and",
     "the observed data) refitted by a few warm-started CMC sweeps (`refit`), or not refitted (`norefit`).",
     "p = (1 + #{null >= observed}) / (B + 1); for ESS the lower tail.", "",
     "| group | example | seed | AUC obs | refit null median [5%, 95%] | p AUC refit | p AUC norefit | "
     "p ESS refit | p ESS norefit | p score sd refit | p DV refit | ESS obs | flag | fit min | gof min |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
rej = {g: {(nl, s): [] for nl in NULLS for s in STATS} for g in GROUPS}
for e in examples:
    g = group(cfg["examples"][e])
    for s in cfg["seeds"]:
        r = runs.get((e, s))
        if r is None:
            L.append(f"| {g} | {e} | {s} | missing |" + " |" * 14)
            continue
        nul = np.array(r["null"]["refit"]["auc"])
        fl = r.get("stability") or {}
        L.append(f"| {g} | {e} | {s} | {r['observed']['refit']['auc']:.3f} | {np.median(nul):.3f} "
                 f"[{np.quantile(nul, .05):.3f}, {np.quantile(nul, .95):.3f}] | "
                 f"{r['p']['refit']['auc']:.3f} | {r['p']['norefit']['auc']:.3f} | {r['p']['refit']['ess']:.3f} | "
                 f"{r['p']['norefit']['ess']:.3f} | {r['p']['refit']['score_sd']:.3f} | {r['p']['refit']['dv']:.3f} | "
                 f"{r['observed']['refit']['ess']:.3f} | {'yes' if fl.get('flag') else 'no'} | "
                 f"{r['fit_seconds'] / 60:.0f} | {r['seconds'] / 60:.0f} |")
        for nl in NULLS:
            for st in STATS:
                rej[g][(nl, st)].append(r["p"][nl][st] <= 0.05)

L += ["", "Rejections at 5% (fits rejected / fits tested):", "",
      "| group | " + " | ".join(f"{st} {nl}" for nl in NULLS for st in STATS) + " |",
      "|---|" + "---|" * (len(NULLS) * len(STATS))]
for g in GROUPS:
    if rej[g][("refit", "auc")]:
        L.append(f"| {g} | " + " | ".join(f"{sum(v)}/{len(v)}" for v in
                                          (rej[g][(nl, st)] for nl in NULLS for st in STATS)) + " |")

L += ["", "Refit null against no-refit null (AUC; mean over seeds): the shift of the null's median, and the",
      "observed statistic before and after the warm-started refit.", "",
      "| example | null median refit | null median norefit | obs refit | obs norefit |", "|---|---|---|---|---|"]
for e in examples:
    rr = [runs[(e, s)] for s in cfg["seeds"] if (e, s) in runs]
    L.append(f"| {e} | {np.mean([np.median(r['null']['refit']['auc']) for r in rr]):.3f} | "
             f"{np.mean([np.median(r['null']['norefit']['auc']) for r in rr]):.3f} | "
             f"{np.mean([r['observed']['refit']['auc'] for r in rr]):.3f} | "
             f"{np.mean([r['observed']['norefit']['auc'] for r in rr]):.3f} |")
# p-values of the well-specified fits (few, and dependent within an example), KS distance to uniform
from scipy.stats import kstest  # noqa: E402

ws = [k for k in runs if group(cfg["examples"][k[0]]) == "well specified"]
pv = np.array([runs[k]["p"]["refit"]["auc"] for k in ws])
L += ["", "Well-specified AUC p-values (refit null):", "", "| fits | mean | median | min | KS p against U(0,1) |",
      "|---|---|---|---|---|",
      f"| {len(pv)} | {pv.mean():.2f} | {np.median(pv):.2f} | {pv.min():.3f} | {kstest(pv, 'uniform').pvalue:.3f} |"]

if any(r.get("refit_init") == "prior" for r in runs.values()):
    # with a full refit null the reported fit is itself a draw from the same procedure: test it directly
    L += ["", "The fit as reported (statistic of the original fit, no refit) against the full-refit null, AUC:", "",
          "| example | p, seeds in order | rejected |", "|---|---|---|"]
    for e in examples:
        pp = []
        for s in cfg["seeds"]:
            r = runs[(e, s)]
            t = np.array(r["null"]["refit"]["auc"])
            pp.append((1 + np.sum(t >= r["observed"]["norefit"]["auc"])) / (len(t) + 1))
        L.append(f"| {e} | {', '.join(f'{x:.3f}' for x in pp)} | {sum(x <= 0.05 for x in pp)}/{len(pp)} |")


def rg(v):
    return f"{min(v):.0f}-{max(v):.0f}"


L += ["", "Run time (minutes, range over seeds; 4 worker processes, one BLAS thread each). one refit / one statistic:",
      "mean time of a single data set's refit plus its statistic, and of the statistic alone.", "",
      "| example | fit | test | fit + test | one refit | one statistic |", "|---|---|---|---|---|---|"]
for e in examples:
    rr = [runs[(e, s)] for s in cfg["seeds"] if (e, s) in runs]
    L.append(f"| {e} | {rg([r['fit_seconds'] / 60 for r in rr])} | {rg([r['seconds'] / 60 for r in rr])} | "
             f"{rg([(r['fit_seconds'] + r['seconds']) / 60 for r in rr])} | "
             f"{np.mean([x['seconds_refit'] for r in rr for x in r['runs']]) / 60:.1f} | "
             f"{np.mean([x['seconds_norefit'] for r in rr for x in r['runs']]) / 60:.2f} |")

open(os.path.join(a.out, "gof.md"), "w").write("\n".join(L) + "\n")

COL = {"refit": "#2a78d6", "norefit": "#eb6834"}
LAB = {"refit": "null, refit", "norefit": "null, no refit"}
for st, name in [("auc", "held-out AUC"), ("ess", "ESS fraction of one reweighting")]:
    nc = 4
    nr = int(np.ceil(len(examples) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(3.4 * nc, 2.7 * nr), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, e in zip(axs.flat, examples):
        for s in cfg["seeds"]:
            r = runs.get((e, s))
            if r is None:
                continue
            for dx, nl in [(-0.17, "refit"), (0.17, "norefit")]:
                v = np.array(r["null"][nl][st])
                ax.scatter(s + dx + rng.uniform(-0.06, 0.06, len(v)), v, s=7, color=COL[nl], alpha=0.6, lw=0,
                           label=LAB[nl] if s == cfg["seeds"][0] else None)
                ax.scatter(s + dx, r["observed"][nl][st], s=45, marker="D", color="#0b0b0b",
                           facecolor="#0b0b0b" if nl == "refit" else "white", zorder=3,
                           label=("observed (filled: refit; open: no refit)" if nl == "refit" else None)
                           if s == cfg["seeds"][0] else None)
            ax.text(s, 1.02, f"p={r['p']['refit'][st]:.2f}", transform=ax.get_xaxis_transform(), ha="center",
                    fontsize=7, color="#52514e")
        ax.set_title(f"{e} ({group(cfg['examples'][e])})", fontsize=9, pad=12)
        ax.set_xticks(cfg["seeds"], [f"seed {s}" for s in cfg["seeds"]], fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        if st == "ess":
            ax.set_yscale("log")
            fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
            ax.yaxis.set_major_formatter(fmt)
            lo, hi = ax.get_ylim()
            ax.yaxis.set_minor_formatter(fmt if lo > 0.2 else matplotlib.ticker.NullFormatter())
            ax.tick_params(axis="y", which="both", labelsize=7)
    for ax in list(axs.flat)[len(examples):]:
        ax.axis("off")
    h, lab = axs.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=8,
               frameon=False)
    fig.supylabel(name, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, f"gof_{st}.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
print("\n".join(L))
