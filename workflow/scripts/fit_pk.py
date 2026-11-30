"""Fit one population-PK example (config/pk.yaml) with design-paired CMC or the exact NPMLE.

Both estimate the nonparametric population Q of eta = log(ka, CL, V, tlag) at 70 kg; the allometric
exponents beta = (beta_CL, beta_V) of WT/70 on CL and V are either fixed (`beta: fixed`, standard
practice 0.75 / 1) or estimated by an outer profile (`beta: profile`) over a grid:

  pk_cmc    design-paired CMC (cmc.infer.iterate_designs) at each grid beta, warm-started from a run at
            the grid centre; objective: the energy score of the fitted predictive distribution at each
            individual's own design (cmc.pk.energy_score; simulation only, a strictly proper scoring
            rule, so the true (Q, beta) minimises it in expectation; computed per design, so it needs
            no repeated designs). Same random numbers at every grid point. beta-hat: the minimum of a
            quadratic surface fitted to the grid scores (the grid minimum if the surface is not convex
            or its minimum lies outside the grid). Final run at beta-hat.
  pk_npmle  exact-likelihood NPMLE (cmc.npmle adaptive grid with the per-individual likelihoods) at each
            grid beta (profile log-likelihood), then Nelder-Mead from the best grid point; with
            `estimate_err: true` the residual error (log a, log b) is profiled too.

Residual error (a, b): synthetic data: the true values (known to every method). Real data: CMC takes
the exact NPMLE's estimate (--err-from), the NPMLE estimates it (stated in notes/pk.md).
Writes an npz (pop_draws of eta, beta_hat, err_hat, profile table, seconds) scored by pk_score.py."""
import argparse
import json
import time

import numpy as np
import yaml

from cmc.infer import Settings, iterate_designs
from cmc.metrics import resample
from cmc.npmle import npmle
from cmc.pk import Designs, PKModel, PKObservations, energy_score

ap = argparse.ArgumentParser()
ap.add_argument("--example", required=True)
ap.add_argument("--method", required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--err-from", default=None, help="npz of a fit whose err_hat this fit uses (real data)")
ap.add_argument("--out", required=True)
a = ap.parse_args()

cfg = yaml.safe_load(open(a.config))
ex, meth = cfg["examples"][a.example], cfg["methods"][a.method]
st = {**cfg["settings"], **ex.get("settings", {}), **meth.get("settings", {})}
z = np.load(a.data)
des = Designs.from_npz(z)
# a method may change model options that only affect inference (e.g. the classifier features)
model = PKModel(**{**ex.get("model", {}), **meth.get("model", {})})
if a.err_from:
    err = np.load(a.err_from)["err_hat"]
elif np.all(np.isfinite(z["err_true"])):
    err = z["err_true"]
else:
    err = model.err
beta0 = np.asarray(meth.get("beta_fixed", [0.75, 1.0]), float)
n_pop = int(st.get("n_pop", 1000))
t_start = time.time()
log = lambda s: print(f"[{time.time() - t_start:7.0f} s] {s}", flush=True)
log(f"{a.example} / {a.method}: {des.n} individuals, {des.n_obs} observations, err {err}")


def es(beta, err_, eta_pop):
    """energy score with common random numbers across calls"""
    return energy_score(model.with_beta(beta, err_), eta_pop, des, np.random.default_rng(10_000 * a.seed + 3),
                        R=int(st.get("es_reps", 100)))


def quad_min(B, f, lo, hi):
    """minimum of the quadratic surface fitted by least squares to f over the 2-d grid B"""
    x, y = B[:, 0], B[:, 1]
    X = np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])
    c = np.linalg.lstsq(X, f, rcond=None)[0]
    H = np.array([[2 * c[3], c[4]], [c[4], 2 * c[5]]])
    if np.all(np.linalg.eigvalsh(H) > 0):
        b = np.linalg.solve(H, -c[1:3])
        if np.all(b >= lo) and np.all(b <= hi):
            return b, True
    return B[int(np.argmin(f))], False


grid = None
if meth.get("beta") == "profile":
    gc, gv = np.asarray(meth["grid_cl"], float), np.asarray(meth["grid_v"], float)
    grid = np.array([(x, y) for x in gc for y in gv])
extra = {}

if meth["kind"] == "pk_cmc":
    common = dict(ratio=meth.get("ratio", "mlp"), n_particles=int(st["n_particles"]), n_reps=int(st["n_reps"]),
                  n_fit=int(st["n_fit"]), shrink=float(st["shrink"]), clip=float(st["clip"]),
                  rejuv=st.get("rejuv", "always"), hidden=tuple(st.get("hidden", (64, 64))),
                  alpha=float(st.get("alpha", 1e-3)), coarsen_rel=float(st.get("coarsen_rel", 0.0)),
                  ess_frac=float(st.get("ess_frac", 0.5)), balance=bool(st.get("balance", False)),
                  step_decay=float(st.get("step_decay", 0.0)))

    def run(beta, n_sweeps, init=None, avg_last=0, step_burn=None):
        s = Settings(n_sweeps=int(n_sweeps), seed=a.seed, avg_last=int(avg_last),
                     step_burn=int(st.get("step_burn", 30) if step_burn is None else step_burn), **common)
        return iterate_designs(model.with_beta(beta, err), des, s, init_theta=init), s

    def pop(res, n=n_pop):
        return resample(res["theta"], res["logw"], n, np.random.default_rng(a.seed))

    res, s = run(beta0, st["n_sweeps"], avg_last=st.get("avg_last", 0))
    h = res["history"][-1]
    log(f"run at beta {beta0}: {h['seconds']:.0f} s, ESS after reweighting {h['ess_pre_min']:.0f}, "
        f"clipped {h['frac_clip']:.3f}, data score q {np.round(h['cell_score_q'], 2)}")
    history = [dict(beta=beta0.tolist(), **r) for r in res["history"]]
    beta_hat, n_solves = beta0, h["n_solves"]
    if grid is not None:
        init = pop(res, 5000)
        f = []
        for b in grid:
            r_b, _ = run(b, st["n_sweeps_warm"], init=init, avg_last=st.get("avg_last_warm", 0),
                         step_burn=st.get("step_burn_warm"))
            n_solves += r_b["history"][-1]["n_solves"]
            f.append(es(b, err, pop(r_b)))
            log(f"beta {b}: energy score {f[-1]:.5f}, ESS after reweighting {r_b['history'][-1]['ess_pre_min']:.0f}")
        f = np.array(f)
        beta_hat, convex = quad_min(grid, f, grid.min(0), grid.max(0))
        log(f"beta-hat {beta_hat} ({'quadratic surface' if convex else 'grid minimum'}); grid minimum "
            f"{grid[int(np.argmin(f))]}")
        res, _ = run(beta_hat, st["n_sweeps_final"], init=init, avg_last=st.get("avg_last_final", st.get("avg_last", 0)),
                     step_burn=st.get("step_burn_warm"))
        n_solves += res["history"][-1]["n_solves"]
        history += [dict(beta=list(map(float, beta_hat)), **r) for r in res["history"]]
        extra.update(grid_beta=grid, grid_obj=f, grid_obj_name="energy score", quad_ok=convex)
    draws = pop(res)
    extra.update(n_solves=n_solves, settings=json.dumps(s.to_dict()))

elif meth["kind"] == "pk_npmle":
    fast = {k: meth[k] for k in ("n_grid", "n_new", "n_rounds") if k in meth}
    prof = dict(n_grid=int(meth.get("prof_n_grid", 2000)), n_new=int(meth.get("prof_n_new", 1500)),
                n_rounds=int(meth.get("prof_n_rounds", 4)))
    # the residual error is profiled on real data only (on synthetic data every method is given the truth)
    est_err = bool(meth.get("estimate_err", False)) and not np.all(np.isfinite(z["err_true"]))

    def fit_at(beta, err_, opts):
        obs = PKObservations(model.with_beta(beta, err_), des)
        th, w, _, hist, n_lik = npmle(obs, np.random.default_rng(1000 * a.seed + 61), log=lambda s: None,
                                      gtol=1e-4, max_iter=5000, **opts)
        return hist[-1]["loglik"], th, w, n_lik

    n_lik_tot = 0
    err_hat = np.asarray(err, float)
    beta_hat = beta0
    if grid is not None:
        f = []
        for b in grid:
            ll, _, _, nl = fit_at(b, err, prof)
            n_lik_tot += nl
            f.append(ll)
            log(f"beta {b}: profile log-lik {ll:.3f}")
        f = np.array(f)
        x0 = grid[int(np.argmax(f))]
        extra.update(grid_beta=grid, grid_obj=f, grid_obj_name="log-likelihood")
        from scipy.optimize import minimize

        if est_err:
            x0 = np.r_[x0, np.log(err)]
        cache = {}

        def negll(x):
            b = x[:2]
            e = np.exp(x[2:]) if est_err else err
            ll, _, _, nl = fit_at(b, e, prof)
            cache[tuple(x)] = ll
            return -ll

        opt = minimize(negll, x0, method="Nelder-Mead",
                       options=dict(xatol=0.01, fatol=0.01, maxfev=int(meth.get("maxfev", 80)),
                                    initial_simplex=np.vstack([x0] + [x0 + 0.15 * np.eye(len(x0))[k]
                                                                      for k in range(len(x0))])))
        beta_hat = opt.x[:2]
        if est_err:
            err_hat = np.exp(opt.x[2:])
        log(f"Nelder-Mead: beta-hat {beta_hat}, err-hat {err_hat}, log-lik {-opt.fun:.3f}, {opt.nfev} evaluations")
        extra.update(nm_nfev=int(opt.nfev))
    elif est_err:
        from scipy.optimize import minimize

        opt = minimize(lambda x: -fit_at(beta0, np.exp(x), prof)[0], np.log(err), method="Nelder-Mead",
                       options=dict(xatol=0.01, fatol=0.01, maxfev=int(meth.get("maxfev", 60))))
        err_hat = np.exp(opt.x)
    ll, th, w, nl = fit_at(beta_hat, err_hat, fast)
    n_lik_tot += nl
    log(f"final NPMLE at beta {beta_hat}, err {err_hat}: log-lik {ll:.3f}, support {(w > 1e-6 * w.max()).sum()}")
    err = err_hat
    draws = th[np.random.default_rng(a.seed).choice(len(th), size=n_pop, p=w / w.sum())]
    extra.update(loglik=ll, n_lik_evals=n_lik_tot, support=th[w > 1e-8 * w.max()], weights=w[w > 1e-8 * w.max()])
else:
    raise ValueError(meth["kind"])

seconds = time.time() - t_start
es_final = es(beta_hat, err, draws)
log(f"done: beta-hat {np.round(beta_hat, 3)}, err {np.round(err, 3)}, energy score {es_final:.5f}, {seconds / 60:.1f} min")
if meth["kind"] == "pk_cmc":
    extra["history"] = json.dumps(history)
np.savez_compressed(a.out, pop_draws=draws[None].astype(np.float32), beta_hat=np.asarray(beta_hat, float),
                    err_hat=np.asarray(err, float), seconds=seconds, energy_score=es_final, **extra)
