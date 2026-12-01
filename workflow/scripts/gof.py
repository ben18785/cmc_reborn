"""Goodness-of-fit test of one CMC fit (rule `gof`; cmc/gof.py has the definition).

    python workflow/scripts/gof.py --example E --method M --seed S --config CFG --data DATA.npz \
        --fit FIT.json --out-json OUT.json

The fitted population is the fit's final particles (`<fit>_particles.npz`, written by fit.py when the
setting `save_particles` is true); without them, the fit's 1000 population draws (`pop_draws`) are
used and the output says so. The classifier and refit settings are the fit's own (from its JSON);
the test's own settings come from the config's top-level `gof:` block:
    B             replicate data sets (default 39)
    refit_sweeps  sweeps of the refit per data set (default 10; 0 = no-refit null only; "fit" = as the fit)
    refit_init    "fit" (default: warm start at the fitted particles) or "prior" (full refit, as the fit)
    sim_mult      simulated cells per data cell in the statistic (default 4)
    n_folds       cross-fitting folds (default 5)
    workers       parallel worker processes, one BLAS thread each (default 4)
"""
import argparse
import dataclasses
import json
import os
import time

import numpy as np
import yaml

from cmc.gof import bootstrap_test
from cmc.infer import Settings
from cmc.models import make_model

ap = argparse.ArgumentParser()
ap.add_argument("--example", required=True)
ap.add_argument("--method", required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--fit", required=True, help="fit JSON (its npz and _particles.npz alongside)")
ap.add_argument("--out-json", required=True)
a = ap.parse_args()

cfg = yaml.safe_load(open(a.config))
ex = cfg["examples"][a.example]
g = {"B": 39, "refit_sweeps": 10, "refit_init": "fit", "sim_mult": 4, "n_folds": 5, "workers": 4, **cfg.get("gof", {})}
model = make_model(ex.get("kind", a.example), **ex["model"])
z = np.load(a.data)
data = [z[f"block{j}"] for j in range(len(model.blocks))]
fit_blocks = [j for j in range(len(model.blocks)) if j not in ex["holdout"]]
fit = json.load(open(a.fit))
names = {f.name for f in dataclasses.fields(Settings)}
sd = {k: v for k, v in fit["settings"].items() if k in names}
sd["hidden"] = tuple(sd.get("hidden", (64, 64)))
s = Settings(**sd)
part = a.fit[:-5] + "_particles.npz"
if os.path.exists(part):
    theta, source = np.load(part)["theta"].astype(float), "particles"
else:
    theta, source = np.load(a.fit[:-5] + ".npz")["pop_draws"][0].astype(float), "pop_draws"
    print(f"gof: {part} missing, using the fit's {len(theta)} population draws", flush=True)

t0 = time.time()
res = bootstrap_test(model, data, fit_blocks, theta, None, s, B=int(g["B"]), refit_sweeps=s.n_sweeps if g["refit_sweeps"] == "fit" else int(g["refit_sweeps"]),
                     sim_mult=int(g["sim_mult"]), n_folds=int(g["n_folds"]), seed=a.seed, workers=int(g["workers"]),
                     refit_init=g["refit_init"])
seconds = time.time() - t0
fh = [h for h in fit["history"] if "ess_pre_min" in h]
h2 = fh[len(fh) // 2:]
flag = None
if h2 and all(h.get("ed_fit_mean") for h in h2):
    v = np.log([h["ed_fit_mean"] for h in h2])
    ess = float(np.median([h["ess_pre_min"] / s.n_particles for h in h2]))
    clip = float(np.median([h["frac_clip"] for h in h2]))
    flag = dict(sd_log_ed=float(np.std(v)), ess=ess, clip=clip,
                flag=bool(np.std(v) > 0.85 or ess < 0.3 or clip > 0.01))
out = dict(example=a.example, method=a.method, seed=a.seed, gof_settings=g, population_source=source,
           n_population=int(len(theta)), fit_seconds=fit["final"]["seconds"], seconds=seconds,
           stability=flag, fit_ed=fit["final"].get("ed_fit"), **res)
with open(a.out_json, "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(dict(observed=res["observed"], p=res["p"], seconds=seconds), indent=1))
