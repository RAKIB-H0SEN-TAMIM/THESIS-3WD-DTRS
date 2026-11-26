# Who Gets Rejected, Who Gets Reviewed? — code and results

Code for the paper

> R. H. Tamim and M. Z. Islam. *Who Gets Rejected, Who Gets Reviewed? Group Disparities and Reviewer-Aware Thresholds in Decision-Theoretic Three-Way Classification.* Manuscript submitted to the *International Journal of Approximate Reasoning*.

The paper audits decision-theoretic rough set (DTRS) three-way rules — accept, defer to a human reviewer, reject — for group disparities in false rejection, explains them in DTRS terms, and proposes reviewer-aware "no-harm" threshold rules. Every number in the paper is produced by the scripts in `src/` from public data; nothing is typed by hand.

## Quick start

**Colab, about 3 minutes:** open `notebooks/reproduce_audit_colab.ipynb` in Google Colab, choose *Runtime → Run all*. It re-fits the Adult models on the confirmatory splits and checks the Adult rows of the audit table against the paper. Set `FULL = True` to check all 180 confirmatory runs (about 30–40 minutes).

**Everything, about 30–60 minutes on a CPU:**

```bash
pip install -r requirements.txt
bash run_all.sh
```

This downloads the data, fits all models, runs all rules, regenerates every table (`results/tables/*.tex`) and figure (written to `results/figures/`), and finishes with `audit_check.py`, which prints `ALL MATCH` if the headline audit numbers equal those in the paper.

**Check the saved results without re-running anything:**

```bash
cd results && python ../src/audit_check.py conf
```

## Data

| Data | Source | Licence |
|---|---|---|
| Adult (UCI) | OpenML data set 1590, downloaded by `fit_cache.py` | CC BY 4.0, doi:10.24432/C5XW20 |
| ACS PUMS 2018, 1-year, person records (CA, TX, NY, FL) | U.S. Census Bureau, downloaded with [`folktables`](https://github.com/socialfoundations/folktables) by `get_acs.py` | U.S. Census Bureau public data; `folktables` is MIT-licensed |

No data are stored in this repository. Sex and race are used only to define groups and choose group-specific thresholds; they are never model features.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 0 | `get_acs.py` | Download ACS 2018 person files |
| 1 | `fit_cache.py` | Filter, split 60/20/20 (stratified by group × label), fit logistic regression and XGBoost, cache validation/test scores |
| 2 | `conf_pipeline.py` | For every run: audit (shared, group-calibrated), Proposition 1 decomposition, and all threshold rules (cost-optimal, FR parity, reviewer-aware, NH family with the corner check of Proposition 2); thresholds on validation, metrics on test |
| 3 | `make_tables.py` | All result tables and the in-text number macros (`numbers.tex`) |
| 4 | `make_figures.py` | Figures 1–2 |
| 5 | `make_datatable.py` | Data-set size table |
| 5b | `bootstrap_ci.py` | 95% cluster-bootstrap intervals (configurations resampled) for the headline rule comparison: `tab_ci.tex`, `numbers_ci.tex` |
| 5c | `sens_loss.py`, `sens_analyse.py` | **Post-hoc** loss-matrix sensitivity (four further losses on the confirmatory splits; not part of the analysis plan): `tab_loss_audit.tex`, `tab_loss_rules.tex`, `numbers_loss.tex` |
| 6 | `appendix_extra.py` | Exploratory appendix analyses (review-cost sweep, parity without no-harm, corner-only SE check) |
| – | `audit_check.py` | Compares the reproduced audit with the paper |
| – | `analyse.py` | Shared helpers: Yao thresholds, decision rule, metrics, threshold grid |

## Confirmatory protocol

The rules were developed on *exploratory* splits (ACS seeds 0–4, Adult seeds 0–9). Before any new split was evaluated, an analysis plan fixed the configurations, models, rules, tolerances, outcomes and fresh split seeds. All main-text results come from these *confirmatory* splits (ACS seeds 5–9, Adult seeds 10–19). Model randomness is fixed (seed 0), so runs differ only in the data split.


The text of the analysis plan is in [`docs/analysis_plan.md`](docs/analysis_plan.md). It was written before the confirmatory splits were evaluated but was **not publicly registered**; it was added to this repository afterwards, so the repository timestamp does not prove when it was written.
## Contents of `results/`

* `conf_audit_*.csv`, `expl_audit_*.csv` — one row per run: group metrics of the shared and group-calibrated rules, calibration bias, decomposition terms.
* `tables/` — the LaTeX tables and number macros used in the paper.

Per-rule result files (`*_rules_*.csv`, about 22 MB) are not stored; `run_all.sh` regenerates them.

## Use of generative AI

A generative AI assistant (Claude, Anthropic) was used to draft and debug these scripts and to run them; see the declaration in the paper. The full confirmatory pipeline was re-run from scratch, on a different machine and with newer library versions, and reproduced the reported numbers exactly.

## Citation

See `CITATION.cff`. Please cite the paper once it is published.

## Licence

MIT (see `LICENSE`).
