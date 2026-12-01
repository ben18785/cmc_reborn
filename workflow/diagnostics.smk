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
        "results_traj/report/report.md",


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


# trajectory features (config/traj.yaml, branch feat-traj; notes/traj.md): the classifier-only check
# and CMC with each feature map against the NPMLE; stability statistics, spread, fit against data
rule traj_report:
    input:
        code=CODE + ["workflow/scripts/traj_report.py"],
        cfg="config/traj.yaml",
    output:
        "results_traj/report/report.md",
        "results_traj/report/traces.png",
        "results_traj/report/fit_vs_data.png",
    conda:
        ENV
    shell:
        "PYTHONPATH=. python workflow/scripts/traj_report.py --res results_traj --config {input.cfg} "
        "--out results_traj/report"


# early stopping on validation log-loss over the v3 suite (config/stoploss.yaml, branch stop-loss)
rule stoploss_report:
    input:
        code=CODE + ["workflow/scripts/stoploss_report.py"],
        cfg="config/stoploss.yaml",
    output:
        "results_stoploss/report/report.md",
    conda:
        ENV
    shell:
        "PYTHONPATH=. python workflow/scripts/stoploss_report.py --res results_stoploss --config {input.cfg} "
        "--out results_stoploss/report"


# small n: exact-ratio oracle and loss stopping (config/smalln.yaml, branch stop-loss)
rule smalln_report:
    input:
        code=CODE + ["workflow/scripts/stoploss_report.py"],
        cfg="config/smalln.yaml",
    output:
        "results_smalln/report/report.md",
    conda:
        ENV
    shell:
        "PYTHONPATH=. python workflow/scripts/stoploss_report.py --res results_smalln --base results_smalln "
        "--config {input.cfg} --arms iter_exact,iter_mlp,mlp_loss,mlp_loss_bal --out results_smalln/report"


# regularising the exact update through the jitter (config/regular.yaml, branch stop-loss)
rule regular_report:
    input:
        code=CODE + ["workflow/scripts/stoploss_report.py"],
        cfg="config/regular.yaml",
    output:
        "results_regular/report/report.md",
    conda:
        ENV
    shell:
        "PYTHONPATH=. python workflow/scripts/stoploss_report.py --res results_regular --base results_regular "
        "--config {input.cfg} --arms exact_s95,exact_s80,exact_s50,exact_s00,exact_s95_truth,bal_s95,bal_s50 "
        "--out results_regular/report"


# loss stopping + balance, fallback on and off, misspecified and real data (config/fallback.yaml)
rule fallback_report:
    input:
        code=CODE + ["workflow/scripts/stoploss_report.py"],
        cfg="config/fallback.yaml",
    output:
        "results_fallback/report/report.md",
    conda:
        ENV
    shell:
        "PYTHONPATH=. python workflow/scripts/stoploss_report.py --res results_fallback "
        "--base results_misspec results_stability results_tfdiag7 results_stoploss --config {input.cfg} "
        "--arms iter_mlp,sa_rc10_growth,sa_rc10_bd,iter_mlp_sa_rc10,iter_mlp_sa_rc10x,mlp_loss_bal,bal,"
        "bal_sa_rc10_growth,bal_sa_rc10_bd,bal_sa_rc10_tf,bal_sa_rc10_tfssa,npmle --out results_fallback/report"


# sensitivity to the initial distribution p(theta) (config/init.yaml, branch stop-loss)
rule init_report:
    input:
        code=CODE + ["workflow/scripts/init_report.py"],
        cfg="config/init.yaml",
    output:
        "results_init/report/report.md",
    conda:
        ENV
    shell:
        "PYTHONPATH=. python workflow/scripts/init_report.py --res results_init --config {input.cfg} --out results_init/report"


# starts on real data (config/initreal.yaml) and bootstraps from several starts (config/initboot.yaml)
rule initreal_report:
    input:
        code=CODE + ["workflow/scripts/init_report.py"],
        cfg="config/initreal.yaml",
    output:
        "results_initreal/report/report.md",
    conda:
        ENV
    shell:
        "PYTHONPATH=. python workflow/scripts/init_report.py --res results_initreal --config {input.cfg} --out results_initreal/report"


rule initboot_report:
    input:
        code=CODE + ["workflow/scripts/initboot_report.py"],
        cfg="config/initboot.yaml",
    output:
        "results_initboot/report/report.md",
    conda:
        ENV
    shell:
        "PYTHONPATH=. python workflow/scripts/initboot_report.py --res results_initboot --config {input.cfg} --out results_initboot/report"
