# NLME baseline for the population-PK examples (config/pk.yaml): the same one-compartment model with
# first-order absorption and lag (closed form, as cmc/pk.py), fitted with nlmixr2 SAEM as a practitioner
# would: log-normal (Gaussian eta) population on ka, CL, V, tlag with diagonal covariance, allometric
# weight effects on CL and V with estimated exponents, combined additive + proportional error
# (variance a^2 + b^2 C^2, rxode2's combined2). On synthetic data the residual error is fixed at its true
# value (known to every method); on real data it is estimated.
#   Rscript fit_nlmixr2_pk.R data.csv saem seed out.json add_sd prop_sd fix|estimate
suppressPackageStartupMessages({library(nlmixr2); library(jsonlite)})
args <- commandArgs(TRUE)
d <- read.csv(args[1]); est <- args[2]; seed <- as.integer(args[3]); out <- args[4]
a0 <- as.numeric(args[5]); b0 <- as.numeric(args[6]); fix_err <- args[7] == "fix"
set.seed(seed)

mod <- function() {
  ini({
    lka <- 0; lcl <- -2; lv <- 2.1; ltlag <- -0.3
    bcl <- 0.75; bv <- 1
    eta.ka ~ 0.25; eta.cl ~ 0.1; eta.v ~ 0.05; eta.tlag ~ 0.1
    add.sd <- 0.3; prop.sd <- 0.1
  })
  model({
    ka <- exp(lka + eta.ka)
    cl <- exp(lcl + bcl * log(WT / 70) + eta.cl)
    v <- exp(lv + bv * log(WT / 70) + eta.v)
    tlag <- exp(ltlag + eta.tlag)
    k <- cl / v
    tau <- time - tlag
    if (tau < 0) tau <- 0
    lo <- k
    hi <- ka
    if (ka < k) {
      lo <- ka
      hi <- k
    }
    z <- (hi - lo) * tau
    # no if-branch for rel: rxode2 failed on one data set with 'parameter(s) required for solving: rel'.
    # z = 0 only before the lag (tau = 0, where cp = 0 anyway) or when ka = k exactly
    rel <- (1 - exp(-z)) / (z + 1e-12)
    cp <- DOSE * ka / v * exp(-lo * tau) * tau * rel
    cp ~ add(add.sd) + prop(prop.sd) + combined2()
  })
}

ui <- nlmixr2(mod)
if (fix_err) {
  ui <- eval(bquote(ini(ui, add.sd = fix(.(a0)), prop.sd = fix(.(b0)))))
} else {
  ui <- eval(bquote(ini(ui, add.sd = .(a0), prop.sd = .(b0))))
}
t0 <- proc.time()[["elapsed"]]
fit <- nlmixr2(ui, d, est = est, control = saemControl(seed = seed, print = 0))
secs <- proc.time()[["elapsed"]] - t0
print(fit)

th <- fit$theta  # every population parameter, fixed ones included
if (is.null(th)) th <- fixef(fit)
print(th)
err <- c(if ("add.sd" %in% names(th)) th[["add.sd"]] else a0, if ("prop.sd" %in% names(th)) th[["prop.sd"]] else b0)
etas <- c("eta.ka", "eta.cl", "eta.v", "eta.tlag")
om <- fit$omega[etas, etas]
write_json(list(mean = unname(th[c("lka", "lcl", "lv", "ltlag")]), omega = om,
                beta = unname(th[c("bcl", "bv")]), err = unname(err),
                err_fixed = fix_err, objf = fit$objf, seconds = secs, n_ids = length(unique(d$ID)), est = est,
                version = as.character(packageVersion("nlmixr2"))),
           out, digits = NA, auto_unbox = TRUE, matrix = "rowmajor")
