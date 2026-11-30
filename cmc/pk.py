"""Population pharmacokinetics with per-individual designs (sparse, irregular sampling; covariates).

Model (one-compartment, first-order absorption with a lag time, single oral dose D at time 0):

    C(t) = D ka / (V (ka - k)) (exp(-k tau) - exp(-ka tau)),   tau = max(t - tlag, 0),  k = CL / V,

(V and CL are apparent, i.e. divided by the unknown bioavailability). Observations carry a combined
additive + proportional error, y = C + sqrt(a^2 + b^2 C^2) eps, eps ~ N(0, 1), with (a, b) shared by
all individuals (population-level, treated as known or estimated outside CMC; see notes/pk.md).

Individual parameters theta_i = log(ka, CL, V, tlag)_i depend on covariates through a fixed-effect
(allometric) shift and a random effect eta_i with a *nonparametric* population Q:

    log CL_i = eta_CL,i + beta_CL log(WT_i / 70),  log V_i = eta_V,i + beta_V log(WT_i / 70),
    log ka_i = eta_ka,i,  log tlag_i = eta_tlag,i,   eta_i ~ Q.

CMC's particles carry eta (the parameters of a 70 kg individual); beta is estimated by an outer profile.

Designs. Individual i has its own design d_i = (dose, covariates, sampling times); every design is a
row of `Designs`, with the sampling times padded to the largest number of samples and a mask. The
design-conditioned CMC path (cmc.infer.iterate_designs) needs from a model:

    simulate_designs(eta, designs, idx, rng)  observations of particle k at the design of individual idx[k]
    design_features(designs, idx, y)          classifier input: (design, observations) jointly
    loglik_matrix(eta, designs)               exact log p(y_i | eta_k, d_i), individuals x particles
    sample_prior, project_to_support          (from cmc.models.Model)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import Model

PK_PARAMS = ["log_ka", "log_CL", "log_V", "log_tlag"]
REF_WT = 70.0


@dataclass
class Designs:
    """Per-individual designs and observations. times/y/mask are (n, K), padded to K = the largest
    number of samples, sorted by time within each row (padding after the samples)."""
    dose: np.ndarray  # (n,) mg
    wt: np.ndarray  # (n,) kg
    times: np.ndarray  # (n, K) h, 0 where padded
    mask: np.ndarray  # (n, K) bool, True where sampled
    y: np.ndarray  # (n, K) mg/L, 0 where padded
    age: np.ndarray | None = None
    sex: np.ndarray | None = None  # 1 male, 0 female

    @property
    def n(self) -> int:
        return len(self.dose)

    @property
    def K(self) -> int:
        return self.times.shape[1]

    @property
    def n_obs(self) -> int:
        return int(self.mask.sum())

    def subset(self, idx):
        idx = np.asarray(idx)
        g = lambda a: None if a is None else a[idx]
        return Designs(self.dose[idx], self.wt[idx], self.times[idx], self.mask[idx], self.y[idx],
                       g(self.age), g(self.sex))

    def with_y(self, y):
        return Designs(self.dose, self.wt, self.times, self.mask, np.where(self.mask, y, 0.0), self.age, self.sex)

    def to_npz(self, prefix=""):
        d = dict(dose=self.dose, wt=self.wt, times=self.times, mask=self.mask, y=self.y)
        if self.age is not None:
            d["age"] = self.age
        if self.sex is not None:
            d["sex"] = self.sex
        return {prefix + k: v for k, v in d.items()}

    @classmethod
    def from_npz(cls, z, prefix=""):
        g = lambda k: z[prefix + k] if prefix + k in z else None
        return cls(z[prefix + "dose"], z[prefix + "wt"], z[prefix + "times"], z[prefix + "mask"].astype(bool),
                   z[prefix + "y"], g("age"), g("sex"))

    @classmethod
    def from_lists(cls, dose, wt, times, y=None, age=None, sex=None, K=None):
        """Ragged per-individual sampling times (and observations) -> padded, time-sorted arrays."""
        n = len(dose)
        K = K or max(len(t) for t in times)
        T, Y, M = np.zeros((n, K)), np.zeros((n, K)), np.zeros((n, K), bool)
        for i, t in enumerate(times):
            o = np.argsort(np.asarray(t, float), kind="stable")
            T[i, :len(t)] = np.asarray(t, float)[o]
            M[i, :len(t)] = True
            if y is not None:
                Y[i, :len(t)] = np.asarray(y[i], float)[o]
        arr = lambda a: None if a is None else np.asarray(a, float)
        return cls(np.asarray(dose, float), np.asarray(wt, float), T, M, Y, arr(age), arr(sex))


def read_warfarin_csv(path):
    """data/warfarin/warfarin_pk.csv -> (subject ids, Designs with observations, ragged sampling times)"""
    import csv

    rows = list(csv.DictReader(open(path)))
    ids = sorted({int(r["id"]) for r in rows})
    dose, wt, age, sex, times, ys = [], [], [], [], [], []
    for i in ids:
        r_i = [r for r in rows if int(r["id"]) == i]
        doses = [float(r["amt"]) for r in r_i if r["evid"] == "1"]
        assert len(doses) == 1 and float([r for r in r_i if r["evid"] == "1"][0]["time"]) == 0.0
        obs = [r for r in r_i if r["evid"] == "0"]
        dose.append(doses[0])
        wt.append(float(r_i[0]["wt"]))
        age.append(float(r_i[0]["age"]))
        sex.append(1.0 if r_i[0]["sex"] == "male" else 0.0)
        times.append([float(r["time"]) for r in obs])
        ys.append([float(r["dv"]) for r in obs])
    return ids, Designs.from_lists(dose, wt, times, ys, age, sex), times


def conc_1cpt(theta, dose, times):
    """Closed-form concentration. theta (m, 4) = log(ka, CL, V, tlag), dose (m,), times (m, K).
    Written in the symmetric form e^{-lo tau} tau (1 - e^{-(hi-lo) tau}) / ((hi-lo) tau) with
    lo = min(k, ka), which is stable when ka ~ k and for any ordering of the rates (flip-flop)."""
    ka, cl, v, tlag = (np.exp(theta[:, j])[:, None] for j in range(4))
    k = cl / v
    tau = np.maximum(times - tlag, 0.0)
    lo, hi = np.minimum(k, ka), np.maximum(k, ka)
    z = (hi - lo) * tau
    small = z < 1e-8
    rel = np.where(small, 1.0 - 0.5 * z, -np.expm1(-np.where(small, 1.0, z)) / np.where(small, 1.0, z))
    return (np.asarray(dose, float)[:, None] * ka / v) * np.exp(-lo * tau) * tau * rel


class PKModel(Model):
    """One-compartment oral PK with lag, allometric weight effects and combined residual error.
    Parameters (particles): eta = log(ka, CL, V, tlag) of a 70 kg individual.
    Prior (reference measure for CMC, initial candidates for the NPMLE): independent Gaussians.
    beta = (beta_CL, beta_V): exponents of WT/70 on CL and V. err = (a, b): additive (mg/L) and
    proportional error sd. pop: the data-generating population of eta for synthetic data,
    'gauss' (mean, sd) or 'bimodal' (log CL a two-component mixture, +-cl_shift around the mean,
    within-mode sd cl_mode_sd: e.g. poor / extensive metabolisers)."""

    def __init__(self, beta=(0.75, 1.0), err=(0.3, 0.1), prior_mean=(0.0, -2.0, 2.1, -0.3),
                 prior_sd=(1.5, 1.0, 1.0, 1.5), pop="gauss", pop_mean=(0.0, -2.0, 2.08, -0.29),
                 pop_sd=(0.5, 0.25, 0.15, 0.3), cl_shift=0.45, cl_mode_sd=0.12, cl_frac=0.5,
                 dose_normalise=True, features="raw"):
        super().__init__(name="pk1cpt", param_names=list(PK_PARAMS), lower=None, upper=None,
                         prior_mean=np.asarray(prior_mean, float), prior_sd=np.asarray(prior_sd, float),
                         blocks=[np.arange(1)], block_labels=["individuals"],
                         meta=dict(beta=list(beta), err=list(err)))
        self.beta = np.asarray(beta, float)
        self.err = np.asarray(err, float)
        self.pop, self.pop_mean, self.pop_sd = pop, np.asarray(pop_mean, float), np.asarray(pop_sd, float)
        self.cl_shift, self.cl_mode_sd, self.cl_frac = cl_shift, cl_mode_sd, cl_frac
        self.dose_normalise = dose_normalise
        self.features = features  # "raw" or "resid" (see design_features)

    def with_beta(self, beta, err=None):
        m = PKModel.__new__(PKModel)
        m.__dict__.update(self.__dict__)
        m.beta = np.asarray(beta, float)
        m.err = self.err if err is None else np.asarray(err, float)
        m.meta = dict(beta=list(map(float, m.beta)), err=list(map(float, m.err)))
        return m

    # ---- individuals
    def individual(self, eta, wt):
        """theta_i = eta + covariate shift, eta (m, 4), wt (m,)."""
        x = np.log(np.asarray(wt, float) / REF_WT)
        th = np.array(eta, float, copy=True)
        th[:, 1] += self.beta[0] * x
        th[:, 2] += self.beta[1] * x
        return th

    def sd(self, c):
        a, b = self.err
        return np.sqrt(a * a + (b * c) ** 2)

    def simulate_designs(self, eta, designs: Designs, idx, rng):
        """One observation vector for each row of eta at the design of individual idx[k] (padded)."""
        idx = np.asarray(idx)
        th = self.individual(eta, designs.wt[idx])
        c = conc_1cpt(th, designs.dose[idx], designs.times[idx])
        y = c + self.sd(c) * rng.standard_normal(c.shape)
        return np.where(designs.mask[idx], y, 0.0)

    def design_features(self, designs: Designs, idx, y):
        """Classifier input for (design of individual idx[k], observations y[k]): log dose, log(WT/70),
        then for each of the K (time-sorted, padded) sample slots: the mask, log1p(time) and
        asinh(y 100 / dose) (concentration per 100 mg; asinh is ~log for large values and keeps the
        zeros and negative values of the additive error). Masked slots are 0. Every map is a bijection
        given the design, so the density ratio of (design, observations) is unchanged."""
        idx = np.asarray(idx)
        M = designs.mask[idx]
        dose = designs.dose[idx]
        sc = (100.0 / dose[:, None]) if self.dose_normalise else 1.0
        z = np.arcsinh(y * sc)
        if self.features == "resid":
            # minus the same transform of a reference curve (the prior-mean individual with this design's dose
            # and weight): a fixed function of the design, so still a bijection given the design; it removes
            # most of the design-to-design variation, so the classifier can share information across designs
            ref = self.individual(np.tile(self.prior_mean, (len(idx), 1)), designs.wt[idx])
            z = z - np.arcsinh(conc_1cpt(ref, dose, designs.times[idx]) * sc)
        elif self.features != "raw":
            raise ValueError(self.features)
        feats = [np.log(dose)[:, None], np.log(designs.wt[idx] / REF_WT)[:, None], M.astype(float),
                 np.where(M, np.log1p(designs.times[idx]), 0.0), np.where(M, z, 0.0)]
        return np.hstack(feats)

    # ---- exact likelihood
    def individual_log_lik(self, eta, designs: Designs, idx, y=None):
        """log p(y_idx[k] | eta_k, d_idx[k]) for paired rows (block_log_lik-style)."""
        idx = np.asarray(idx)
        th = self.individual(eta, designs.wt[idx])
        c = conc_1cpt(th, designs.dose[idx], designs.times[idx])
        s = self.sd(c)
        yy = designs.y[idx] if y is None else y
        ll = -0.5 * ((yy - c) / s) ** 2 - np.log(s) - 0.5 * np.log(2 * np.pi)
        return np.sum(np.where(designs.mask[idx], ll, 0.0), axis=1)

    def loglik_matrix(self, eta, designs: Designs, chunk=2000):
        """log p(y_i | eta_k, d_i), individuals i x particles k (float64)."""
        out = np.empty((designs.n, len(eta)))
        for i in range(designs.n):
            for s in range(0, len(eta), chunk):
                e = eta[s:s + chunk]
                out[i, s:s + len(e)] = self.individual_log_lik(e, designs, np.full(len(e), i))
        return out

    # ---- synthetic population
    def sample_population(self, n, rng):
        eta = self.pop_mean + self.pop_sd * rng.standard_normal((n, 4))
        if self.pop == "bimodal":
            mode = np.where(rng.uniform(size=n) < self.cl_frac, -1.0, 1.0)
            eta[:, 1] = self.pop_mean[1] + mode * self.cl_shift + self.cl_mode_sd * rng.standard_normal(n)
        elif self.pop != "gauss":
            raise ValueError(self.pop)
        return eta


class PKObservations:
    """Adapter so that cmc.npmle.npmle (adaptive-grid exact NPMLE) runs on per-individual designs:
    one 'distinct observation' per individual, multiplicity 1."""

    def __init__(self, model: PKModel, designs: Designs):
        self.model, self.designs = model, designs
        self.c = np.ones(designs.n)

    def loglik_matrix(self, theta, chunk=2000):
        return self.model.loglik_matrix(theta, self.designs, chunk=chunk).astype(np.float32)


# ---------------------------------------------------------------------------------------------------
# simulation-based scores (no likelihood needed)
def predictive_draws(model: PKModel, eta_pop, designs: Designs, R, rng):
    """R replicate observation vectors per individual at its own design, each from an independent
    draw of eta from the fitted population eta_pop (rows). Returns (n, R, K)."""
    n = designs.n
    e = eta_pop[rng.integers(len(eta_pop), size=n * R)]
    idx = np.repeat(np.arange(n), R)
    return model.simulate_designs(e, designs, idx, rng).reshape(n, R, designs.K)


def energy_score(model: PKModel, eta_pop, designs: Designs, rng, R=100):
    """Mean over individuals of the energy score (Gneiting & Raftery 2007) of the fitted predictive
    distribution p_Q(y | d_i) at the observed y_i, on the asinh scale over the individual's sampled
    times: ES_i = E||Y - y_i|| - 0.5 E||Y - Y'||. A strictly proper scoring rule, so the true
    (Q, beta) minimises its expectation; it is computed per design, so it needs no repeated designs.
    Lower is better."""
    Y = np.arcsinh(predictive_draws(model, eta_pop, designs, R, rng))
    y = np.arcsinh(designs.y)
    M = designs.mask[:, None, :]
    d1 = np.sqrt(np.sum(np.where(M, (Y - y[:, None, :]) ** 2, 0.0), axis=2)).mean(1)
    d2 = np.empty(designs.n)
    for i in range(designs.n):
        Yi = Y[i][:, designs.mask[i]]
        D = np.sqrt(np.maximum(np.sum(Yi * Yi, 1)[:, None] + np.sum(Yi * Yi, 1)[None] - 2 * Yi @ Yi.T, 0.0))
        d2[i] = D.sum() / (R * (R - 1))
    return float(np.mean(d1 - 0.5 * d2))


def vpc_bins(times):
    """Time bins for VPC-style summaries (h): absorption, peak, distribution and elimination phases."""
    edges = np.array([0.0, 1.25, 2.5, 4.5, 7.5, 10.5, 18.0, 30.0, 42.0, 60.0, 84.0, 108.0, 1e9])
    return edges


def vpc_quantiles(designs: Designs, y, qs=(0.1, 0.5, 0.9), min_n=3):
    """Quantiles of concentrations in each time bin (nan where fewer than min_n samples).
    y: (n, K) or (S, n, K) replicates -> (n_bins, len(qs)) or (S, n_bins, len(qs))."""
    edges = vpc_bins(designs.times)
    b = np.digitize(designs.times, edges) - 1
    single = y.ndim == 2
    Y = y[None] if single else y
    out = np.full((len(Y), len(edges) - 1, len(qs)), np.nan)
    for k in range(len(edges) - 1):
        sel = designs.mask & (b == k)
        if sel.sum() >= min_n:
            out[:, k, :] = np.quantile(Y[:, sel], qs, axis=1).T
    return out[0] if single else out


def bin_centres(designs: Designs):
    edges = vpc_bins(designs.times)
    b = np.digitize(designs.times, edges) - 1
    return np.array([np.median(designs.times[designs.mask & (b == k)]) if np.any(designs.mask & (b == k))
                     else np.nan for k in range(len(edges) - 1)])
