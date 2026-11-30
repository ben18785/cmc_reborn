"""Score one population-PK fit (any method) the same way.

Input: the data npz (make_data_pk.py) and the method's output: an npz from fit_pk.py (eta draws,
beta-hat, residual error) or a JSON from fit_nlmixr2_pk.R (Gaussian population of eta, beta, error).
Metrics:
  ed_theta     energy distance between the fitted and true populations of individual parameters
               log(ka, CL, V, tlag) over the data's weights (beta and eta together), each coordinate
               divided by the true population's sd (synthetic data only)
  ed_eta       the same for eta (parameters at 70 kg)
  ed_theta_clv the same as ed_theta for (log CL, log V) only (ka and tlag are weakly identified when most
               individuals are sampled from 24 h on)
  beta_hat     allometric exponents (CL, V); beta_err = beta_hat - beta_true
  energy_score mean energy score of the fitted predictive distribution at each individual's design
               (cmc.pk.energy_score; lower is better); es_truth: the true population's
  vpc_err      mean |asinh q_obs - asinh q_sim| over time bins and the 10/50/90% quantiles, q_sim the
               median over 200 replicate data sets simulated at the observed designs; vpc_cover: share
               of observed quantiles inside the replicates' 90% interval
  pop          median and 10-90% range of ka, CL, V, tlag at 70 kg
Writes fits/{example}/{method}_seed{seed}.json and .npz (draws of eta, beta_hat, err_hat)."""
import argparse
import json

import numpy as np
import yaml

from cmc.metrics import energy_distance
from cmc.pk import PK_PARAMS, Designs, PKModel, energy_score, vpc_quantiles

ap = argparse.ArgumentParser()
ap.add_argument("--example", required=True)
ap.add_argument("--method", required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--fit", required=True)
ap.add_argument("--out-json", required=True)
ap.add_argument("--out-npz", required=True)
a = ap.parse_args()

cfg = yaml.safe_load(open(a.config))
ex = cfg["examples"][a.example]
z = np.load(a.data)
des = Designs.from_npz(z)
model = PKModel(**ex.get("model", {}))
rng = np.random.default_rng(10_000 * a.seed + 71)
n_pop = int(cfg["settings"].get("n_pop", 1000))
extra = {}
if a.fit.endswith(".json"):
    zx = json.load(open(a.fit))
    mean, om = np.array(zx["mean"], float), np.array(zx["omega"], float)
    draws = rng.multivariate_normal(mean, om, size=n_pop)
    beta_hat, err_hat, seconds = np.array(zx["beta"], float), np.array(zx["err"], float), float(zx["seconds"])
    extra = dict(objf=zx.get("objf"), nlme_mean=mean.tolist(), nlme_omega=om.tolist(), version=zx.get("version"))
else:
    zx = np.load(a.fit, allow_pickle=False)
    draws = zx["pop_draws"][0].astype(float)
    beta_hat, err_hat, seconds = zx["beta_hat"], zx["err_hat"], float(zx["seconds"])
    for k in ("grid_beta", "grid_obj", "n_solves", "n_lik_evals", "loglik", "quad_ok", "nm_nfev"):
        if k in zx:
            v = zx[k]
            extra[k] = v.tolist() if v.ndim else v.item()
    if "grid_obj_name" in zx:
        extra["grid_obj_name"] = str(zx["grid_obj_name"])
    if "history" in zx:
        extra["history"] = json.loads(str(zx["history"]))
fit_model = model.with_beta(beta_hat, err_hat)


def summary(eta):
    out = {}
    for j, nm in enumerate(PK_PARAMS):
        v = np.exp(eta[:, j])
        out[nm[4:]] = dict(median=float(np.median(v)), q10=float(np.quantile(v, 0.1)),
                           q90=float(np.quantile(v, 0.9)), mean_log=float(eta[:, j].mean()),
                           sd_log=float(eta[:, j].std()))
    return out


final = dict(beta_hat=np.asarray(beta_hat).tolist(), err_hat=np.asarray(err_hat).tolist(), seconds=seconds,
             pop=summary(draws))
truth = z["truth_eta"]
if len(truth):
    beta_true, err_true = z["beta_true"], z["err_true"]
    true_model = model.with_beta(beta_true, err_true)
    wt_ref = des.wt[rng.integers(des.n, size=2000)]
    th_fit = fit_model.individual(draws[rng.integers(len(draws), size=2000)], wt_ref)
    th_true = true_model.individual(truth[rng.integers(len(truth), size=2000)], wt_ref)
    sc_t = th_true.std(0)
    final.update(ed_theta=energy_distance(th_fit, th_true, scale=sc_t, rng=rng),
                 ed_eta=energy_distance(draws, truth, scale=truth.std(0), rng=rng),
                 ed_theta_clv=energy_distance(th_fit[:, 1:3], th_true[:, 1:3], scale=sc_t[1:3], rng=rng),
                 beta_true=beta_true.tolist(), beta_err=(np.asarray(beta_hat) - beta_true).tolist(),
                 pop_true=summary(truth),
                 es_truth=energy_score(true_model, truth, des, np.random.default_rng(10_000 * a.seed + 3), R=100))
final["energy_score"] = energy_score(fit_model, draws, des, np.random.default_rng(10_000 * a.seed + 3), R=100)
S = 200
reps = np.array([fit_model.simulate_designs(draws[rng.integers(len(draws), size=des.n)], des, np.arange(des.n), rng)
                 for _ in range(S)])
q_obs = vpc_quantiles(des, des.y)
q_sim = vpc_quantiles(des, reps)
ok = np.isfinite(q_obs)
med = np.median(q_sim, axis=0)
lo, hi = np.quantile(q_sim, 0.05, axis=0), np.quantile(q_sim, 0.95, axis=0)
final.update(vpc_err=float(np.mean(np.abs(np.arcsinh(q_obs[ok]) - np.arcsinh(med[ok])))),
             vpc_cover=float(np.mean((q_obs[ok] >= lo[ok]) & (q_obs[ok] <= hi[ok]))))
final.update({k: v for k, v in extra.items() if k != "history"})
out = dict(example=a.example, method=a.method, seed=a.seed, param_names=PK_PARAMS, n_individuals=des.n,
           n_obs=des.n_obs, final=final, history=extra.get("history", []))
with open(a.out_json, "w") as f:
    json.dump(out, f, indent=1)
np.savez_compressed(a.out_npz, draws=draws, beta_hat=np.asarray(beta_hat, float), err_hat=np.asarray(err_hat, float))
print(json.dumps({k: v for k, v in final.items() if k not in ("grid_beta", "grid_obj")}, indent=1))
