"""Fit one (example, method, seed) and score it.

Outputs a JSON (settings, per-sweep history, final metrics) and an npz with
`draws` (1000 draws of the fitted population; for the Bayesian methods, pooled
over the posterior) and `pop_draws` (S x n x p: one population per posterior
draw or bootstrap replicate; S = 1 for the point-estimate methods)."""
import argparse
import json

import yaml

import numpy as np

from cmc.bayes import BayesSettings, fit_hierarchical
from cmc.infer import Settings, ess, iterate_blocks, one_step_joint, weighted_moments
from cmc.metrics import block_discrepancies, energy_distance, resample
from cmc.models import make_model

ap = argparse.ArgumentParser()
ap.add_argument("--example", required=True)
ap.add_argument("--method", required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--out-json", required=True)
ap.add_argument("--out-npz", required=True)
ap.add_argument("--external", default=None, help="npz from an external method (kind: external)")
a = ap.parse_args()

cfg = yaml.safe_load(open(a.config))
ex = cfg["examples"][a.example]
meth = cfg["methods"][a.method]
# an example may override settings, and a method may override both (e.g. a tweak of the sampler)
st = {**cfg["settings"], **ex.get("settings", {}), **meth.get("settings", {})}
model = make_model(ex.get("kind", a.example), **ex["model"])
z = np.load(a.data)
data = [z[f"block{j}"] for j in range(len(model.blocks))]
truth, floor = z["truth"], z["floor"]
fit_blocks = [j for j in range(len(model.blocks)) if j not in ex["holdout"]]
# a method may change the model's blocks for inference (diagnostic, e.g. transfection n_split); it is
# scored, like every method, with the example's model and blocks
if meth.get("model"):
    assert len(model.blocks) == 1 and not ex["holdout"], "re-blocking needs one block with every output"
    model_inf = make_model(ex.get("kind", a.example), **{**ex["model"], **meth["model"]})
    data_inf = [data[0][:, b] for b in model_inf.blocks]
    fit_blocks_inf = list(range(len(model_inf.blocks)))
else:
    model_inf, data_inf, fit_blocks_inf = model, data, fit_blocks
if meth.get("widen"):  # sensitivity to p(theta): wider support; scored with the example's own scale
    model_inf = model_inf.widened(float(meth["widen"]))
n_sweeps = int(meth.get("n_sweeps", ex.get("n_sweeps", 0)))
hold_blocks = list(ex["holdout"])
rng = np.random.default_rng(10_000 * a.seed + 7)

if model.lower is not None:
    theta_scale = (model.upper - model.lower) / np.sqrt(12)
else:
    theta_scale = model.prior_sd


def score(theta, logw, r):
    out = {}
    out["ed_fit"] = block_discrepancies(model, theta, logw, data, fit_blocks, r)
    if hold_blocks:
        out["ed_holdout"] = block_discrepancies(model, theta, logw, data, hold_blocks, r)
    if len(truth):  # real data have no known population
        draws = resample(theta, logw, 2000, r)
        out["ed_theta"] = energy_distance(draws, truth, scale=theta_scale, rng=r)
    return out


def callback(theta, logw, r):
    s = score(theta, logw, r)
    return {"ed_fit_mean": float(np.mean(s["ed_fit"])),
            "ed_holdout_mean": float(np.mean(s["ed_holdout"])) if hold_blocks else None,
            "ed_theta": s.get("ed_theta")}


def _boot_one(args):
    """one Bayesian-bootstrap replicate (module level so worker processes can run it)"""
    ex_, s_, w_, meth_, init_ = args
    from threadpoolctl import threadpool_limits
    m_ = make_model(ex_.get("kind", a.example), **ex_["model"])
    if meth_.get("widen"):
        m_ = m_.widened(float(meth_["widen"]))
    with threadpool_limits(1):
        return iterate_blocks(m_, data, fit_blocks, s_, data_weights=w_, init_theta=init_)


common = dict(n_reps=st["n_reps"], n_fit=st["n_fit"], ess_frac=st["ess_frac"], shrink=st["shrink"],
              clip=st["clip"], step=st["step"], rejuv=st.get("rejuv", "ess"), step_frac=st.get("step_frac", 1.0), threads=st["threads"], seed=a.seed + int(meth.get("seed_offset", 0)),
              avg_last=int(st.get("avg_last", 0)), features=st.get("features", "raw"),
              step_decay=float(st.get("step_decay", 0.0)), step_burn=int(st.get("step_burn", 30)),
              hidden=tuple(st.get("hidden", (64, 64))), alpha=float(st.get("alpha", 1e-3)),
              coarsen=float(st.get("coarsen", 0.0)), jitter_step=bool(st.get("jitter_step", False)),
              coarsen_rel=float(st.get("coarsen_rel", 0.0)), stop=st.get("stop", "acc"),
              balance=bool(st.get("balance", False)), warm_start=bool(st.get("warm_start", False)))
start = None  # initial population other than the prior (sensitivity to p(theta))
if meth.get("init") == "truth":
    start = truth
elif meth.get("init"):
    start = model_inf.sample_start(meth["init"], st["n_particles"], np.random.default_rng(a.seed + 555))
if meth["kind"] == "one_step":
    s = Settings(ratio="vine", n_particles=st["one_step_particles"], n_sweeps=1,
                 noise=meth["noise"], **common)
    res = one_step_joint(model, data, fit_blocks, s)
    res["history"][0].update(callback(res["theta"], res["logw"], rng))
elif meth["kind"] == "iterate":
    s = Settings(ratio=meth["ratio"], n_particles=st["n_particles"], n_sweeps=n_sweeps,
                 noise=True, **common)
    res = iterate_blocks(model_inf, data_inf, fit_blocks_inf, s, callback=callback,
                         init_theta=start)
elif meth["kind"] == "bootstrap":
    # Bayesian bootstrap (Rubin 1981) of the iteration: Dirichlet(1,...,1) weights on the
    # observed cells of every block, one full iterated fit per replicate
    # replicates are independent: run them in parallel worker processes (one BLAS thread each)
    common_b = {k: v for k, v in common.items() if k != "seed"}
    jobs = []
    for b in range(meth["n_boot"]):
        wts = {j: rng.exponential(size=len(data[j])) for j in fit_blocks}
        wts = {j: v / v.mean() for j, v in wts.items()}
        s = Settings(ratio=meth["ratio"], n_particles=st["n_particles"], n_sweeps=ex["n_sweeps"],
                     noise=True, seed=1000 * a.seed + b, **common_b)
        jobs.append((s, wts))
    workers = int(meth.get("workers", st.get("boot_workers", 1)))
    if workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        # fork: workers inherit the data and model from this script (no re-import)
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
            reps = list(pool.map(_boot_one, [(ex, s, w, meth, start) for s, w in jobs]))
    else:
        reps = [_boot_one((ex, s, w, meth, start)) for s, w in jobs]
    pops, hist, t_tot = [], [], 0.0
    for b, r_b in enumerate(reps):
        pops.append(resample(r_b["theta"], r_b["logw"], st["n_pop"], rng).astype(np.float32))
        t_tot += r_b["history"][-1]["seconds"]  # summed CPU-side time over replicates
        n_sol = (hist[-1]["n_solves"] if hist else 0) + r_b["history"][-1]["n_solves"]
        hist.append(dict(replicate=b, mean=r_b["history"][-1]["mean"], sd=r_b["history"][-1]["sd"],
                         seconds=t_tot, n_solves=n_sol))
    pop_draws = np.array(pops)
    pooled = pop_draws.reshape(-1, model.p).astype(float)
    res = dict(theta=pooled, logw=np.full(len(pooled), -np.log(len(pooled))), history=hist,
               pop_draws=pop_draws)
elif meth["kind"] == "bayes":
    bs = BayesSettings(lik=meth["lik"], n_comp=meth["n_comp"], alpha=meth.get("alpha", 1.0),
                       seed=a.seed, **{**cfg["bayes"], **meth.get("bayes", {})})
    s = bs
    r_b = fit_hierarchical(model, data, fit_blocks, bs, callback=callback, n_checks=meth.get("n_checks", 10),
                           init_pop=truth if meth.get("init") == "truth" else None)
    pooled = r_b["pop_draws"].reshape(-1, model.p).astype(float)
    res = dict(theta=pooled, logw=np.full(len(pooled), -np.log(len(pooled))), pop_draws=r_b["pop_draws"],
               history=r_b["history"] + [dict(seconds=r_b["seconds"], n_solves=r_b["n_solves"],
                                              n_solves_train=r_b["n_solves_train"])])
elif meth["kind"] == "external":
    # a method run elsewhere in its own environment: score its populations like every other method.
    # npz (fit_arruda.py, fit_sourcerer.py): pop_draws (S x n x p); json (fit_nlmixr2.R): a Gaussian
    # population (mean, pop_cov) and the sampling covariance of its mean, from which S populations are drawn
    s = Settings(ratio="external", n_sweeps=0)
    if a.external.endswith(".json"):
        zx = json.load(open(a.external))
        mean_hat, pop_cov, mean_cov = (np.array(zx[k], float) for k in ("mean", "pop_cov", "mean_cov"))
        S = 50 if zx.get("cov_ok") else 1
        means = rng.multivariate_normal(mean_hat, mean_cov, size=S) if S > 1 else mean_hat[None]
        pop_draws = np.array([rng.multivariate_normal(m_, pop_cov, size=st["n_pop"]) for m_ in means])
        extra = dict(mean_hat=mean_hat.tolist(), pop_cov=pop_cov.tolist(), cov_ok=bool(zx.get("cov_ok")),
                     objf=zx.get("objf"))
        n_train_ext = 0
    else:
        zx = dict(np.load(a.external))
        pop_draws = zx["pop_draws"].astype(float)
        extra = {k: np.asarray(zx[k]).tolist() for k in ("beta_hat", "psi_hat", "steps") if k in zx}
        n_train_ext = int(zx["n_train_sims"])
    pooled = pop_draws.reshape(-1, model.p)
    res = dict(theta=pooled, logw=np.full(len(pooled), -np.log(len(pooled))), pop_draws=pop_draws,
               history=[dict(seconds=float(zx["seconds"]), n_solves=0, n_solves_train=n_train_ext,
                             n_cells=int(zx["n_cells"]), n_times=int(zx["n_times"]), **extra)])
else:
    raise ValueError(meth["kind"])

theta, logw = model.canonical(res["theta"]), res["logw"]
if "pop_draws" in res:
    res["pop_draws"] = np.array([model.canonical(P.astype(float)) for P in res["pop_draws"]], np.float32)
m, C = weighted_moments(theta, logw)
final = score(theta, logw, rng)
final.update(
    mean=m.tolist(),
    sd=np.sqrt(np.diag(C)).tolist(),
    cov=C.tolist(),
    truth_mean=truth.mean(0).tolist() if len(truth) else None,
    truth_sd=truth.std(0).tolist() if len(truth) else None,
    truth_cov=np.cov(truth.T).tolist() if len(truth) else None,
    ess=float(ess(logw)),
    floor_fit=float(np.mean(floor[fit_blocks])),
    floor_holdout=float(np.mean(floor[hold_blocks])) if hold_blocks else None,
    seconds=res["history"][-1]["seconds"],
    n_solves=res["history"][-1].get("n_solves"),
    n_solves_train=res["history"][-1].get("n_solves_train", 0),
)
out = dict(example=a.example, method=a.method, seed=a.seed, settings=s.to_dict(),
           param_names=model.param_names, n_out_fit=int(sum(len(model.blocks[j]) for j in fit_blocks)),
           n_blocks_fit=len(fit_blocks), history=res["history"], final=final)
with open(a.out_json, "w") as f:
    json.dump(out, f, indent=1)
pop_draws = res.get("pop_draws")
if pop_draws is None:
    pop_draws = resample(theta, logw, st["n_pop"], rng)[None].astype(np.float32)
extra_npz = {f"cell_score{j}": v for j, v in res.get("cell_score", {}).items()}
np.savez_compressed(a.out_npz, draws=resample(theta, logw, 1000, rng), pop_draws=pop_draws, **extra_npz)
