"""Data for one population-PK example (config/pk.yaml) and seed.

Real (`data: warfarin`): the 32 subjects' single oral doses, PK concentrations, weights, ages and sexes
from data/warfarin/warfarin_pk.csv. No known population (truth empty).

Synthetic: n individuals from cmc.pk.PKModel with the example's true beta, residual error and
population (Gaussian or bimodal on CL). Each individual gets a weight from the warfarin subjects,
jittered (x exp(N(0, 0.1^2))) so designs do not repeat, and the warfarin protocol's dose of
1.5 mg/kg (to 0.5 mg). Sampling times (`design`):
  shared    every individual at the rich warfarin schedule 0.5, 1, 2, 3, 6, 9, 12, 24, 36, 48, 72, 96, 120 h
  warfarin  the sampling times of a randomly drawn warfarin subject (sparse and irregular: 19 of the
            32 subjects are sampled only from 24 h on)
Writes the designs and observations, draws from the true population of eta, the true beta and error."""
import argparse

import numpy as np
import yaml

from cmc.pk import Designs, PKModel, read_warfarin_csv

SHARED_TIMES = [0.5, 1, 2, 3, 6, 9, 12, 24, 36, 48, 72, 96, 120]

ap = argparse.ArgumentParser()
ap.add_argument("--example", required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--csv", required=True, help="warfarin PK CSV (data, or the source of synthetic designs)")
ap.add_argument("--out", required=True)
a = ap.parse_args()

cfg = yaml.safe_load(open(a.config))
ex = cfg["examples"][a.example]


ids, warf, warf_times = read_warfarin_csv(a.csv)
if ex.get("data") == "warfarin":
    np.savez_compressed(a.out, truth_eta=np.zeros((0, 4)), beta_true=np.full(2, np.nan), err_true=np.full(2, np.nan),
                        ids=np.array(ids), **warf.to_npz())
    print(f"warfarin: {warf.n} subjects, {warf.n_obs} PK observations, up to {warf.K} per subject")
    raise SystemExit

rng = np.random.default_rng(1000 * a.seed + 23)
model = PKModel(**ex["model"])
n = int(ex["n"])
j = rng.integers(warf.n, size=n)
wt = np.round(warf.wt[j] * np.exp(0.1 * rng.standard_normal(n)), 1)
dose = np.round(1.5 * wt * 2) / 2
if ex["design"] == "shared":
    times = [SHARED_TIMES] * n
elif ex["design"] == "warfarin":
    times = [warf_times[k] for k in rng.integers(warf.n, size=n)]
else:
    raise ValueError(ex["design"])
des = Designs.from_lists(dose, wt, times)
eta = model.sample_population(n, rng)
des = des.with_y(model.simulate_designs(eta, des, np.arange(n), rng))
truth_eta = model.sample_population(int(cfg["settings"].get("n_truth", 20000)), rng)
np.savez_compressed(a.out, truth_eta=truth_eta, eta_individuals=eta, beta_true=model.beta, err_true=model.err,
                    **des.to_npz())
print(f"{a.example}: {n} individuals, {des.n_obs} observations, design {ex['design']}, population {model.pop}")
