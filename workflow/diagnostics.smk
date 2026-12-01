"""Analyses of the transfection diagnosis (branch tf-diagnose; HANDOFF 4.9). The fits come from the
main Snakefile, run on GitHub Actions with config/tfdiag*.yaml and config/stability.yaml; this file
only summarises them (fits are read as params, so nothing here reruns a fit). Local:

    snakemake -s workflow/diagnostics.smk --use-conda --cores 1
"""

ENV = "envs/cmc.yaml"
CODE = ["cmc/models.py", "cmc/infer.py", "cmc/ratio.py", "cmc/metrics.py"]
ROUNDS = ["results_tfdiag", "results_tfdiag2", "results_tfdiag3", "results_tfdiag4", "results_tfdiag5",
          "results_tfdiag6", "results_tfdiag7"]


rule all_diagnostics:
    input:
        expand("{res}/report/report.md", res=ROUNDS),
        expand("data/transfection/residuals_{e}.npz", e=["egfp", "d2egfp"]),
        "results_tfdiag/figures/tf_fit_vs_data.png",
        "results_stability/report/stability.md",
        "results_misspec/report/report.md",
        expand("{res}/report/gof.md", res=["results_gof", "results_gof_k40", "results_gof_full"]),


# per round: data ED per sweep and its swing, theta ED, ESS after reweighting, clipped fraction
rule tfdiag_report:
    input:
        code=CODE + ["workflow/scripts/tfdiag_report.py"],
    output:
        "{res}/report/report.md",
        "{res}/report/traces.png",
    wildcard_constraints:
        res="results_tfdiag[0-9]*",
    params:
        fits="{res}/fits",
    conda:
        ENV
    shell:
        "PYTHONPATH=. python workflow/scripts/tfdiag_report.py --fits {params.fits} --out {wildcards.res}/report"


# real cells' residuals from their best ODE curve (input to the residual-transplant twins, tfdiag4/5)
rule tf_residuals:
    input:
        code=CODE + ["workflow/scripts/tf_residuals.py", "workflow/scripts/tf_common.py"],
        data="results_tfdiag/data/tf_{e}_seed1.npz",
        fits=expand("results_tfdiag/fits/tf_{{e}}/iter_exact_seed{k}.npz", k=[1, 2, 3]),
    output:
        "data/transfection/residuals_{e}.npz",
    conda:
        ENV
    shell:
        "PYTHONPATH=. python workflow/scripts/tf_residuals.py --data {input.data} --fits {input.fits} --out {output}"


rule tf_fit_vs_data:
    input:
        code=CODE + ["workflow/scripts/tf_fit_vs_data.py", "workflow/scripts/tf_common.py"],
        data=expand("results_tfdiag/data/{e}_seed1.npz", e=["tf_sim", "tf_egfp", "tf_d2egfp"]),
        fits=expand("results_tfdiag/fits/{e}/iter_exact_seed{k}.npz", e=["tf_sim", "tf_egfp", "tf_d2egfp"], k=[1, 2, 3]),
    output:
        "results_tfdiag/figures/tf_fit_vs_data.png",
    conda:
        ENV
    shell:
        "PYTHONPATH=. python workflow/scripts/tf_fit_vs_data.py --res results_tfdiag --out {output}"


# calibration of the instability flag: plain CMC in v3 and in the rerun with per-sweep diagnostics
rule stability:
    input:
        code=["workflow/scripts/stability.py"],
    output:
        "results_stability/report/stability.md",
    conda:
        ENV
    shell:
        "python workflow/scripts/stability.py --fits results_v3/fits results_stability/fits --out {output}"


# deliberate misspecification (config/misspec.yaml, branch misspec): plain CMC, the fallback and the
# exact NPMLE of the wrong model; stability statistics and fit against data
rule misspec_report:
    input:
        code=CODE + ["workflow/scripts/misspec_report.py"],
        cfg="config/misspec.yaml",
    output:
        "results_misspec/report/report.md",
        "results_misspec/report/traces.png",
        "results_misspec/report/fit_vs_data.png",
    conda:
        ENV
    shell:
        "PYTHONPATH=. python workflow/scripts/misspec_report.py --res results_misspec --config {input.cfg} "
        "--out results_misspec/report"


# goodness-of-fit test (branch feat-gof; notes/gof.md): observed statistic against its bootstrap nulls.
# results_gof (config/gof.yaml: warm-started refit, 10 sweeps), results_gof_k40 (40 sweeps), results_gof_full
# (full refit from the prior)
rule gof_report:
    input:
        code=["workflow/scripts/gof_report.py"],
        cfg=lambda w: "config/" + w.res.replace("results_", "") + ".yaml",
    output:
        "{res}/report/gof.md",
        "{res}/report/gof_auc.png",
        "{res}/report/gof_ess.png",
    wildcard_constraints:
        res="results_gof[a-z0-9_]*",
    conda:
        ENV
    shell:
        "python workflow/scripts/gof_report.py --res {wildcards.res} --config {input.cfg} --out {wildcards.res}/report"
