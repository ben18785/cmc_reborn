"""Classifier-only check of the trajectory features (no CMC; rule `classcheck`, config/traj.yaml).

    python workflow/scripts/classcheck.py --example E --config config/traj.yaml --out OUT.json

Can the CMC classifier tell the data from a population whose spread is too small? "Data": n_cells
cells from the true population. "Pushforward": n_fit cells from the same population with every
log-parameter's deviation from the population mean shrunk by a factor (1 - s), s in `shrinks`
(s = 0 is the null control). For each feature map, the classifier of a CMC update (ClassifierRatio,
the example's settings; `variants`: feature map, early-stopping criterion `stop`, classifier `kind`) is fitted to the two samples and scored on fresh held-out samples of each
(n_eval each): AUC, balanced log-loss of sigmoid(log ratio) (the log ratio already corrects for the
class sizes; log 2 = no information), and the Jeffreys divergence estimate E_data[log r] -
E_push[log r] (how much the estimated ratio varies; what the EM reweighting acts on). All maps see
the same samples in each replicate. Every block of the example is checked."""
import argparse
import json
import time

import numpy as np
import yaml
from sklearn.metrics import roc_auc_score

from cmc.models import make_model
from cmc.ratio import ClassifierRatio

ap = argparse.ArgumentParser()
ap.add_argument("--example", required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config))
cc = cfg["classcheck"]
ex = cfg["examples"][a.example]
st = {**cfg["settings"], **ex.get("settings", {})}
model = make_model(ex["kind"], **ex["model"])
n_data, n_fit, n_eval = ex["n_cells"], st["n_fit"], cc["n_eval"]
mu = np.asarray(model.pop_mean, float)


def population(n, s, rng):
    th = model.sample_population(n, rng)
    return mu + (1.0 - s) * (th - mu)


rows = []
for rep in range(cc["reps"]):
    for s in cc["shrinks"]:
        rng = np.random.default_rng(1000 * rep + int(round(100 * s)) + 11)
        for j, cols in enumerate(model.blocks):
            y_d = model.simulate_cols(population(n_data, 0.0, rng), cols, rng)
            y_p = model.simulate_cols(population(n_fit, s, rng), cols, rng)
            e_d = model.simulate_cols(population(n_eval, 0.0, rng), cols, rng)
            e_p = model.simulate_cols(population(n_eval, s, rng), cols, rng)
            for v in cc["variants"]:
                t0 = time.time()
                f, stop, kind = v.get("features", "raw"), v.get("stop", "acc"), v.get("kind", "mlp")
                est = ClassifierRatio(kind, discrete=model.discrete, seed=100 * rep + 7,
                                      hidden=tuple(st.get("hidden", (64, 64))), alpha=float(st.get("alpha", 1e-3)),
                                      features=f, layout=model.series_layout(cols), stop=stop).fit(y_d, y_p)
                l_d, l_p = est.log_ratio(e_d), est.log_ratio(e_p)
                lab = np.r_[np.ones(n_eval), np.zeros(n_eval)]
                lr = np.r_[l_d, l_p]
                ll = float(np.mean(np.logaddexp(0.0, -lr) * lab + np.logaddexp(0.0, lr) * (1 - lab)))
                rows.append(dict(example=a.example, block=j, rep=rep, shrink=s, features=f, stop=stop, kind=kind,
                                 auc=float(roc_auc_score(lab, lr)), logloss=ll,
                                 jeffreys=float(l_d.mean() - l_p.mean()), sd_lr_push=float(l_p.std()),
                                 n_iter=int(np.max(getattr(est.clf.steps[-1][1], "n_iter_", 0))),
                                 seconds=time.time() - t0))
                print(json.dumps(rows[-1]), flush=True)
json.dump(dict(example=a.example, n_data=n_data, n_fit=n_fit, n_eval=n_eval, rows=rows), open(a.out, "w"), indent=1)
