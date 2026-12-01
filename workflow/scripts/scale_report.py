"""Report of the scaling studies (config/scale.yaml; rule `scale_report` in workflow/diagnostics.smk).

    python workflow/scripts/scale_report.py --res results_scale --v3 results_v3 --config config/scale.yaml --out DIR

Three studies, each a sequence of examples that differ in one size; the end points already in results_v3
(same data and settings) are read from there:
  n: gene with 50 ... 2000 cells per block; fish_sim with 24, 48, 95 fish per block; fish_real with 25%,
     50%, 100% of the fish
  p: LinearGaussian with p = 5, 10, 20; gene with 3 and 6 genes (p = 6, 12)
  d: gene modules with 10, 30, 100 genes (outputs per cell), p = 4
Metrics per fit (seed):
  theta ED    fit.py's energy distance to the true population (each coordinate over the prior scale:
              box width / sqrt 12, or the Gaussian prior sd); grows with p even at equal per-coordinate
              accuracy, so for comparisons across p use
  marg. ED    the mean over coordinates of the 1-d energy distance between fitted and true marginals,
              each coordinate over the true population's sd (dimensionless, comparable across p), and
  mean / sd / corr err   RMS over coordinates of (fitted - true mean) / true sd, of log(fitted sd /
              true sd), and RMS over pairs of the error in the correlation
  data ED     fit.py's mean energy distance between data and the fit's predicted blocks (floor:
              data against an independent replicate data set)
  cov.        bootstrap / Bayes only: fraction of parameters x seeds whose 95% interval of the population
              mean (sd) covers the true population mean (sd); width: mean 95% width of the population
              mean, in true sds
  minutes     wall time of the fit (bootstrap: summed over the 20 replicates, run 4 at a time)
fish_real has no truth: its theta ED is to the full-data exact NPMLE (v3 fish_real npmle, 3 seeds
pooled; this favours the NPMLE, and
the sds in its err / width columns are that reference's), and the voracious fraction (log a > 1.75) with its interval is reported.
Outputs: report.md, scale_n.png, scale_p.png, scale_d.png, traces.png."""
import argparse
import glob
import json
import os

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cmc.metrics import energy_distance  # noqa: E402
from cmc.models import make_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--res", required=True)
ap.add_argument("--v3", required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
cfg = yaml.safe_load(open(a.config))
v3cfg = yaml.safe_load(open("config/v3.yaml"))

# (study, series, x, example, results dir)
SERIES = {
    "n": [("gene", [(50, "gene_n50", a.res), (100, "gene_n100", a.res), (300, "gene_n300", a.res),
                    (1000, "gene_n1000", a.res), (2000, "gene_n2000", a.v3)]),
          ("fish_sim", [(24, "fish_sim_n24", a.res), (48, "fish_sim_n48", a.res), (95, "fish_sim", a.v3)]),
          ("fish_real", [(24, "fish_real_f25", a.res), (48, "fish_real_f50", a.res), (95, "fish_real", a.v3)])],
    "p": [("linear", [(5, "linear_bayes", a.v3), (10, "linear_p10", a.res), (20, "linear_p20", a.res)]),
          ("gene", [(6, "gene_n2000", a.v3), (12, "gene_g6", a.res)])],
    "d": [("gene modules", [(10, "gmod_d10", a.res), (30, "gmod_d30", a.res), (100, "gmod_d100", a.res)])],
}
XLAB = {"n": "individuals per block", "p": "parameters per individual", "d": "outputs per individual (genes)"}
METHODS = ["iter_mlp", "iter_mlp_200k", "iter_mlp_pca8", "iter_bins", "bb_mlp", "bb_bins", "npmle", "bayes_gauss"]
LABEL = {"iter_mlp": "CMC", "iter_mlp_200k": "CMC 200k particles", "iter_mlp_pca8": "CMC on 8 PCs",
         "iter_bins": "CMC", "bb_mlp": "CMC + bootstrap", "bb_bins": "CMC + bootstrap",
         "npmle": "NPMLE (exact lik., adaptive grid)", "bayes_gauss": "Gaussian Bayes (exact lik.)"}
COL = {"iter_mlp": "#2a6fdb", "iter_bins": "#2a6fdb", "iter_mlp_200k": "#7b3fbf", "iter_mlp_pca8": "#e08a00",
       "bb_mlp": "#6fb1e8", "bb_bins": "#6fb1e8", "npmle": "#333333", "bayes_gauss": "#d1495b"}
VORAC = 1.75  # log a threshold between the fish's slow and voracious modes


def example_cfg(e, res):
    return (cfg if res == a.res else v3cfg)["examples"][e]


def ed1(x, y, s):
    return energy_distance(x[:, None] / s, y[:, None] / s, scale=np.ones(1), n_max=2000)


_ref = {}


def fish_ref():
    if "r" not in _ref:
        _ref["r"] = np.vstack([np.load(f)["draws"] for f in sorted(glob.glob(os.path.join(a.v3, "fits", "fish_real", "npmle_seed*.npz")))])
    return _ref["r"]


def load(e, res, m, seed):
    f = os.path.join(res, "fits", e, f"{m}_seed{seed}.json")
    if not os.path.exists(f):
        return None
    r = json.load(open(f))
    z = np.load(f.replace(".json", ".npz"))
    draws, P = z["draws"], z["pop_draws"]
    truth = np.load(os.path.join(res, "data", f"{e}_seed{seed}.npz"))["truth"]
    fin = r["final"]
    out = dict(ex=e, method=m, seed=seed, ed_fit=float(np.mean(fin["ed_fit"])), floor=float(fin["floor_fit"]) if fin["floor_fit"] is not None else np.nan,
               minutes=fin["seconds"] / 60, history=r["history"], ed_theta=fin.get("ed_theta"))
    ex = example_cfg(e, res)
    model = make_model(ex.get("kind", e), **ex["model"])
    real = not len(truth)
    # cost: forward runs as fit.py counts them (CMC: model runs; Bayes: per-cell likelihood evaluations), and
    # for CMC the simulated block outputs, sweeps x blocks x (n_fit + particles x reps) per fit
    out["runs"] = fin.get("n_solves")
    cs_, h = r["settings"], r["history"]
    if m.startswith(("iter", "bb")):
        n_fits = len(h) if m.startswith("bb") else 1
        out["outputs"] = n_fits * cs_["n_sweeps"] * r["n_blocks_fit"] * (cs_["n_fit"] + cs_["n_particles"] * cs_["n_reps"])
    if m.startswith("iter") and "ess_pre_min" in h[-1]:
        h2 = h[len(h) // 2:]
        out["ess"] = float(np.median([u["ess_pre_min"] for u in h2])) / cs_["n_particles"]
        out["clip"] = float(np.median([u["frac_clip"] for u in h2]))
        # the stability flag of workflow/scripts/stability.py
        out["flag"] = bool(np.std(np.log([u["ed_fit_mean"] for u in h2])) > 0.85 or out["ess"] < 0.3 or out["clip"] > 0.01)
    if m == "npmle":  # candidates are solved once each; n_lik_evals counts observation x candidate pairs
        out["runs"] = None
        fx = os.path.join(res, "external", "npmle", e, f"npmle_seed{seed}.npz")
        if os.path.exists(fx):
            zx, meth = np.load(fx), cfg["methods"]["npmle"]
            out["lik"] = int(zx["n_lik_evals"])
            out["runs"] = out["lik"] if ex.get("kind") == "fish" else meth["n_grid"] + (len(zx["steps"]) - 1) * meth["n_new"]
            out["maxD"], out["early"] = float(zx["max_D"][-1]), bool(zx["stopped_early"])
            out["rounds"] = len(zx["steps"]) - 1
    if not len(truth) and ex.get("kind") == "fish":  # real fish: against the full-data exact NPMLE
        ref = fish_ref()
        scale = (model.upper - model.lower) / np.sqrt(12)
        out["ed_theta"] = energy_distance(draws, ref, scale=scale, rng=np.random.default_rng(seed))
        truth = ref
    if len(truth):
        rng = np.random.default_rng(seed)
        t = truth[rng.choice(len(truth), min(len(truth), 4000), replace=False)]
        mt, st = t.mean(0), t.std(0)
        if not real:  # sampling floor of the two theta metrics: independent draws from the truth itself
            q = rng.permutation(len(truth))
            t1, t2 = truth[q[:4000]], truth[q[4000:5000]]
            out["marg_floor"] = float(np.mean([ed1(t2[:, k], t1[:, k], st[k]) for k in range(t.shape[1])]))
            sc = (model.upper - model.lower) / np.sqrt(12) if model.lower is not None else model.prior_sd
            out["theta_floor"] = energy_distance(truth[q[5000:7000]], truth[q[7000:]], scale=sc, rng=rng)
        out["marg"] = float(np.mean([ed1(draws[:, k], t[:, k], st[k]) for k in range(t.shape[1])]))
        out["mean_err"] = float(np.sqrt(np.mean(((draws.mean(0) - mt) / st) ** 2)))
        out["sd_err"] = float(np.sqrt(np.mean(np.log(draws.std(0) / st) ** 2)))
        if t.shape[1] > 1:
            iu = np.triu_indices(t.shape[1], 1)
            out["corr_err"] = float(np.sqrt(np.mean((np.corrcoef(draws.T)[iu] - np.corrcoef(t.T)[iu]) ** 2)))
        if len(P) > 1:
            lo_m, hi_m = np.percentile(P.mean(1), [2.5, 97.5], axis=0)
            lo_s, hi_s = np.percentile(P.std(1), [2.5, 97.5], axis=0)
            tm, ts = truth.mean(0), truth.std(0)
            if not real:  # fish_real: the reference is another fit, so coverage is not defined
                out["cov_m"] = ((lo_m <= tm) & (tm <= hi_m)).tolist()
                out["cov_s"] = ((lo_s <= ts) & (ts <= hi_s)).tolist()
            out["width"] = float(np.mean((hi_m - lo_m) / st))
    if ex.get("kind") == "fish":
        out["vorac"] = float(np.mean(draws[:, 0] > VORAC))
        if len(P) > 1:
            out["vorac_ci"] = np.percentile((P[:, :, 0] > VORAC).mean(1), [2.5, 97.5]).tolist()
    return out


def fmt(v, p=3):
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return "--"
    if len(v) == 1:
        return f"{v[0]:.{p}f}"
    return f"{np.mean(v):.{p}f} ({min(v):.{p}f}-{max(v):.{p}f})"


runs = {}
for study, series in SERIES.items():
    for name, pts in series:
        for x, e, res in pts:
            ex = example_cfg(e, res)
            for m in METHODS:
                if m not in ex.get("methods", []):
                    continue
                rs = [load(e, res, m, s) for s in (1, 2, 3)]
                rs = [r for r in rs if r is not None]
                if rs:
                    runs[(study, name, x, m)] = rs

lines = ["# Scaling studies (config/scale.yaml)", "",
         "Values: mean over seeds (range). theta ED: energy distance to the true population (prior-scaled; fish_real: "
         "to the full-data NPMLE). marg. ED: mean 1-d ED of the marginals in true-sd units. mean/sd/corr err: RMS "
         "errors (true sds; log sd ratio; correlation). data ED (floor). cov.: 95% intervals covering the true "
         "population mean / sd (parameters x seeds); width: mean 95% width of the population mean in true sds. "
         "minutes: wall time (bootstrap: summed over 20 replicates, run 4 at a time). Rows marked v3 come from "
         "results_v3.", ""]
for study, series in SERIES.items():
    lines += [f"## {XLAB[study]}", "",
              "| series | x | example | method | seeds | theta ED | marg. ED | mean err | sd err | corr err | data ED | floor | cov. mean | cov. sd | width | voracious | minutes |",
              "|" + "---|" * 17]
    for name, pts in series:
        for x, e, res in pts:
            for m in METHODS:
                rs = runs.get((study, name, x, m))
                if not rs:
                    continue
                g = lambda k: [r.get(k) for r in rs]
                cm = [c for r in rs for c in r.get("cov_m", [])]
                cs = [c for r in rs for c in r.get("cov_s", [])]
                vor = fmt(g("vorac"), 2) if "vorac" in rs[0] else "--"
                if "vorac_ci" in rs[0]:
                    vor += " [" + ", ".join(f"{np.mean([r['vorac_ci'][i] for r in rs]):.2f}" for i in (0, 1)) + "]"
                tag = " (v3)" if res == a.v3 else ""
                lines.append(
                    f"| {name} | {x} | {e}{tag} | {LABEL[m]} | {len(rs)} | {fmt(g('ed_theta'))} | {fmt(g('marg'))} | "
                    f"{fmt(g('mean_err'), 2)} | {fmt(g('sd_err'), 2)} | {fmt(g('corr_err'), 2)} | {fmt(g('ed_fit'))} | "
                    f"{fmt(g('floor'))} | {f'{sum(cm)}/{len(cm)}' if cm else '--'} | {f'{sum(cs)}/{len(cs)}' if cs else '--'} | "
                    f"{fmt(g('width'), 2)} | {vor} | {fmt(g('minutes'), 0)} |")
    lines.append("")
    lines += ["Cost, floors and convergence:", "",
              "| series | x | method | minutes | forward runs | simulated block outputs | likelihood evals | theta ED floor | marg. ED floor | ESS frac | clipped | stability flag | NPMLE rounds | NPMLE max D | stopped early |",
              "|" + "---|" * 15]
    for name, pts in series:
        for x, e, res in pts:
            for m in METHODS:
                rs = runs.get((study, name, x, m))
                if not rs:
                    continue
                g = lambda k: [r.get(k) for r in rs]
                sci = lambda k: f"{np.mean(g(k)):.1e}" if all(v is not None for v in g(k)) else "--"
                flag = f"{sum(g('flag'))}/{len(rs)}" if "flag" in rs[0] else "--"
                early = f"{sum(g('early'))}/{len(rs)}" if "early" in rs[0] else "--"
                lik = sci("runs") if m == "bayes_gauss" else sci("lik")
                fr = "--" if m == "bayes_gauss" else sci("runs")
                lines.append(f"| {name} | {x} | {LABEL[m]} | {fmt(g('minutes'), 1)} | {fr} | {sci('outputs')} | {lik} | "
                             f"{fmt(g('theta_floor'), 4)} | {fmt(g('marg_floor'), 4)} | {fmt(g('ess'), 2)} | {fmt(g('clip'), 4)} | {flag} | "
                             f"{fmt(g('rounds'), 0)} | {fmt(g('maxD'), 3)} | {early} |")
    lines.append("")
open(os.path.join(a.out, "report.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))


def panel(ax, study, name, key, log=True):
    for m in METHODS:
        xs = sorted({x for (s_, n_, x, m_) in runs if s_ == study and n_ == name and m_ == m})
        if not xs:
            continue
        mean = []
        for x in xs:
            v = [r.get(key) for r in runs[(study, name, x, m)]]
            v = [u for u in v if u is not None and np.isfinite(u) and (u > 0 or not log)]
            ax.plot([x] * len(v), v, "o", color=COL[m], ms=3.5, alpha=0.7)
            mean.append(np.mean(v) if v else np.nan)
        ax.plot(xs, mean, "-", color=COL[m], lw=1.2, label=LABEL[m])
        if key == "ed_fit":
            fl = [np.mean([r["floor"] for r in runs[(study, name, x, m)]]) for x in xs]
            ax.plot(xs, fl, ":", color="grey", lw=1)
    ax.set_xscale("log")
    if log:
        ax.set_yscale("log")
    ax.set_xlabel(XLAB[study], fontsize=8)
    ax.tick_params(labelsize=7)


def fig_study(study, keys, fname):
    series = SERIES[study]
    fig, axes = plt.subplots(len(series), len(keys), figsize=(3.2 * len(keys), 2.8 * len(series)), squeeze=False)
    for i, (name, pts) in enumerate(series):
        for j, (key, lab) in enumerate(keys):
            ax = axes[i, j]
            if name == "fish_real" and key == "ed_theta":
                lab = "theta ED to full-data NPMLE"
            if name == "fish_real" and key == "width":
                lab = "95% width, pop. mean (NPMLE sds)"
            panel(ax, study, name, key, log=key not in ("vorac", "cov"))
            ax.set_title(f"{name}: {lab}", fontsize=8)
            xs = sorted({x for (s_, n_, x, m_) in runs if s_ == study and n_ == name})
            if xs:
                ax.set_xticks(xs)
                ax.set_xticklabels([str(x) for x in xs])
                ax.minorticks_off()
        axes[i, -1].legend(fontsize=6, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, fname), dpi=130)
    plt.close(fig)


fig_study("n", [("ed_theta", "theta ED"), ("ed_fit", "data ED (dotted: floor)"), ("width", "95% width, pop. mean (true sds)"),
                ("minutes", "minutes")], "scale_n.png")
fig_study("p", [("marg", "marginal ED (true-sd units)"), ("ed_theta", "theta ED (prior-scaled)"), ("corr_err", "corr. error"),
                ("ed_fit", "data ED (dotted: floor)"), ("minutes", "minutes")], "scale_p.png")
fig_study("d", [("marg", "marginal ED (true-sd units)"), ("ed_theta", "theta ED"), ("ed_fit", "data ED (dotted: floor)"),
                ("minutes", "minutes")], "scale_d.png")

# CMC traces: theta ED per sweep (is it converged, do more particles help?)
tr = [(s, n, m) for (s, n, x, m) in runs if m.startswith("iter") and n != "fish_real"]
tr = sorted(set(tr), key=lambda k: (list(SERIES).index(k[0]), k[1], k[2]))
keys = sorted({(s, n) for s, n, _ in tr}, key=lambda k: (list(SERIES).index(k[0]), k[1]))
fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), squeeze=False)
axes[1, 2].axis("off")
for ax, (study, name) in zip(axes.flat, keys):
    xs = sorted({x for (s_, n_, x, m_) in runs if s_ == study and n_ == name})
    shades = {x: 0.35 + 0.65 * i / max(1, len(xs) - 1) for i, x in enumerate(xs)}
    for (s_, n_, x, m), rs in runs.items():
        if s_ != study or n_ != name or not m.startswith("iter"):
            continue
        for k, r in enumerate(rs):
            h = [u for u in r["history"] if u.get("ed_theta") is not None]
            if h:
                ax.plot([u["sweep"] for u in h], [u["ed_theta"] for u in h], color=COL[m], alpha=shades[x], lw=0.8,
                        label=f"{LABEL[m]}, {x}" if k == 0 else None)
    ax.set_yscale("log")
    ax.set_xlabel("sweep", fontsize=8)
    ax.set_ylabel("theta ED", fontsize=8)
    ax.set_title(f"{name} ({XLAB[study]})", fontsize=8)
    ax.legend(fontsize=5.5, frameon=False)
    ax.tick_params(labelsize=7)
fig.tight_layout()
fig.savefig(os.path.join(a.out, "traces.png"), dpi=130)
