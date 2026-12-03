# Rule-comparison results from the 4 December 2026 rerun

`conf_rules_0.csv.gz` and `conf_rules_1.csv.gz` are the per-run rule results of the confirmatory analysis
(shards 0 and 1 of `src/conf_pipeline.py`). They are the input of `fig_rules` in `src/make_figures.py`.

**Where they come from.** The rule CSVs of the original confirmatory run were not kept (`src/*_rules_*.csv`
is in `.gitignore`). These files come from a from-scratch rerun on 4 December 2026: fresh ACS download,
`requirements.txt` versions, Linux, 2 CPU cores, `fit_cache.py` → `conf_pipeline.py 0 2 conf` and `1 2 conf`.

**How they relate to the paper.**
- The paper's figure `fig_rules` was drawn from these files, so it can be reproduced exactly from them.
- The paper's tables and in-text numbers come from the original confirmatory run. In this rerun the
  gradient-boosting runs are bit-identical; the logistic-regression fits differ slightly in floating point.
  All sign counts, both median implied-loss ratios and every conclusion are unchanged; 13 reported
  numbers move by one unit in their last digit, and a few group-optimal / FR-parity audit means for
  logistic regression by up to 0.7 pp. The paper (Section 7, last paragraph) states this.

**Use.**

```bash
gunzip -k results/rerun_2026-12-04/conf_rules_*.csv.gz
cp results/rerun_2026-12-04/conf_rules_*.csv src/
cp results/conf_audit_*.csv src/
cd src && python make_figures.py conf ../figures
```
