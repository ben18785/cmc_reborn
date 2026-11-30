# Warfarin pharmacokinetics (public data)

`warfarin_pk.csv`: the pharmacokinetic (PK) rows of the `warfarin` data set distributed with the R
package **nlmixr2data** (32 subjects, one oral dose each at time 0, 251 plasma warfarin concentrations).
The PD rows (prothrombin complex activity, `dvid == "pca"`) are dropped.

| column | meaning |
|---|---|
| id | subject (1-33; there is no subject 11) |
| time | h after the dose |
| amt | dose (mg; 1.5 mg/kg) on the dosing row (evid 1), else 0 |
| dv | plasma warfarin concentration (mg/L) on observation rows (evid 0); empty on dosing rows |
| evid | 1 dose, 0 observation |
| wt, age, sex | weight (kg), age (years), sex |

## Provenance
- Source file: `data/warfarin.rda` of https://github.com/nlmixr2/nlmixr2data at commit
  `f2cfb01ade88d4d30e66f56b19efce2a2c6e26bd` (2026-08-27),
  URL https://raw.githubusercontent.com/nlmixr2/nlmixr2data/f2cfb01ade88d4d30e66f56b19efce2a2c6e26bd/data/warfarin.rda,
  SHA-256 `331274f96ee87506c4360c7642f1d625735b6ebd14e5e1b2df5fece355438a51`.
- Converted by the Snakemake rule `warfarin_csv` (workflow/pk.smk): download, checksum, then
  `workflow/scripts/warfarin_csv.R` (base R, pinned environment workflow/envs/rbase.yaml). Rows are
  sorted by subject and time; values are unchanged.
- Licence: nlmixr2data is distributed under GPL (>= 3); this derived file is redistributed under the
  same licence.
- Original studies (as cited by nlmixr2data): O'Reilly RA, Aggeler PM, Leong LS (1963) J Clin Invest
  42:1542-1551; O'Reilly RA, Aggeler PM (1968) Circulation 38:169-177. Data set as assembled by Funaki T,
  Holford N, Fujita S (2018), Population PKPD analysis using nlmixr2 and NONMEM, PAGJA 2018.

## Notes on the data
- 13 subjects are sampled before 24 h (12 of them from 0.5-3 h on, the absorption phase); 19 only from 24 h on (6 samples each).
- Subject 9 has duplicate samples at 3, 6, 9 and 12 h; kept as separate observations.
- Concentrations of 0 at 0.5 h (subjects 1, 3, 9, 15) indicate an absorption lag.
