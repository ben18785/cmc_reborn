# Population PK with per-individual designs (config/pk.yaml; branch feat-pk; notes/pk.md). Included by the
# main Snakefile. Examples are named pk_* (the generic `data` and `fit` rules exclude them). A PK fit is
#   pk_data -> pk_fit (design-paired CMC, exact NPMLE)  |  pk_nlme_csv -> pk_nlmixr2 (SAEM)  -> pk_score
# and lands at RES/fits/{example}/{method}_seed{seed}.json like every other fit.

WARFARIN_COMMIT = "f2cfb01ade88d4d30e66f56b19efce2a2c6e26bd"  # nlmixr2/nlmixr2data, 2026-08-27
WARFARIN_SHA256 = "331274f96ee87506c4360c7642f1d625735b6ebd14e5e1b2df5fece355438a51"
PK_CODE = ["cmc/pk.py", "cmc/infer.py", "cmc/ratio.py", "cmc/npmle.py", "cmc/metrics.py"]
PK_CSV = "data/warfarin/warfarin_pk.csv"


# public data: warfarin PK rows of nlmixr2data::warfarin at a pinned commit (GPL >= 3); the CSV is committed,
# so this only runs when it is deleted. No inputs on purpose (nothing triggers a re-download).
rule warfarin_csv:
    output:
        PK_CSV,
    params:
        url=f"https://raw.githubusercontent.com/nlmixr2/nlmixr2data/{WARFARIN_COMMIT}/data/warfarin.rda",
        sha=WARFARIN_SHA256,
    conda:
        "envs/rbase.yaml"
    shell:
        'T=$(mktemp -d) && curl -sSfL -o $T/warfarin.rda {params.url} && '
        'python -c "import hashlib,sys; h=hashlib.sha256(open(sys.argv[1],\'rb\').read()).hexdigest(); '
        'assert h == sys.argv[2], h" $T/warfarin.rda {params.sha} && '
        "Rscript workflow/scripts/warfarin_csv.R $T/warfarin.rda {output}"


rule pk_data:
    input:
        code=PK_CODE + ["workflow/scripts/make_data_pk.py"],
        csv=PK_CSV,
    output:
        RES + "/data/{example}_seed{seed}.npz",
    wildcard_constraints:
        example="pk_[A-Za-z0-9_]+",
    params:
        cfg=CFG,
    conda:
        ENV
    shell:
        "PYTHONPATH=. python workflow/scripts/make_data_pk.py --example {wildcards.example} --seed {wildcards.seed} "
        "--config {params.cfg} --csv {input.csv} --out {output}"


def pk_err_from(w):
    """real data: CMC takes the residual error estimated by the exact NPMLE (method `err_from`)"""
    src = C["methods"][w.method].get("err_from")
    if src and C["examples"][w.example].get("data"):
        return [RES + f"/external/pk/{w.example}/{src}_seed{w.seed}.npz"]
    return []


rule pk_fit:
    input:
        data=RES + "/data/{example}_seed{seed}.npz",
        code=PK_CODE + ["workflow/scripts/fit_pk.py"],
        err=pk_err_from,
    output:
        RES + "/external/pk/{example}/{method}_seed{seed}.npz",
    wildcard_constraints:
        example="pk_[A-Za-z0-9_]+",
    params:
        cfg=CFG,
        err=lambda w, input: f"--err-from {input.err}" if input.err else "",
    conda:
        ENV
    shell:
        "PYTHONPATH=. python workflow/scripts/fit_pk.py --example {wildcards.example} --method {wildcards.method} "
        "--seed {wildcards.seed} --config {params.cfg} --data {input.data} {params.err} --out {output}"


rule pk_nlme_csv:
    input:
        data=RES + "/data/{example}_seed{seed}.npz",
        code=["cmc/pk.py", "workflow/scripts/pk_nlme_csv.py"],
    output:
        RES + "/pk_nlme/{example}_seed{seed}.csv",
    wildcard_constraints:
        example="pk_[A-Za-z0-9_]+",
    conda:
        ENV
    shell:
        "PYTHONPATH=. python workflow/scripts/pk_nlme_csv.py --data {input.data} --out {output}"


def pk_err_args(w):
    """synthetic data: residual error fixed at the truth; real data: estimated from these starting values"""
    m = C["examples"][w.example].get("model", {})
    a, b = m.get("err", [0.3, 0.1])
    return f"{a} {b} " + ("estimate" if C["examples"][w.example].get("data") else "fix")


rule pk_nlmixr2:
    input:
        csv=RES + "/pk_nlme/{example}_seed{seed}.csv",
        code="workflow/scripts/fit_nlmixr2_pk.R",
    output:
        RES + "/external/pk/{example}/{method}_seed{seed}.json",
    wildcard_constraints:
        example="pk_[A-Za-z0-9_]+",
    params:
        est=lambda w: C["methods"][w.method]["est"],
        err=pk_err_args,
        rscript=config.get("nlmixr_rscript", "Rscript"),
    conda:
        "envs/nlmixr2.yaml"
    shell:
        'PATH="$(dirname $(command -v {params.rscript})):$PATH" '
        "{params.rscript} workflow/scripts/fit_nlmixr2_pk.R {input.csv} {params.est} {wildcards.seed} {output} {params.err}"


def pk_method_file(w):
    ext = "json" if C["methods"][w.method]["kind"] == "pk_nlmixr2" else "npz"
    return RES + f"/external/pk/{w.example}/{w.method}_seed{w.seed}.{ext}"


rule pk_score:
    input:
        data=RES + "/data/{example}_seed{seed}.npz",
        fit=pk_method_file,
        code=PK_CODE + ["workflow/scripts/pk_score.py"],
    output:
        json=RES + "/fits/{example}/{method}_seed{seed}.json",
        npz=RES + "/fits/{example}/{method}_seed{seed}.npz",
    wildcard_constraints:
        example="pk_[A-Za-z0-9_]+",
    params:
        cfg=CFG,
    conda:
        ENV
    shell:
        "PYTHONPATH=. python workflow/scripts/pk_score.py --example {wildcards.example} --method {wildcards.method} "
        "--seed {wildcards.seed} --config {params.cfg} --data {input.data} --fit {input.fit} "
        "--out-json {output.json} --out-npz {output.npz}"
