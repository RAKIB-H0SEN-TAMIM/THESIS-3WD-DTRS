#!/bin/bash
# Reproduce every table and figure of the paper. CPU only; about 30-60 minutes on a laptop or Colab.
# Usage: bash run_all.sh            (from the repository root)
set -euo pipefail
cd "$(dirname "$0")/src"
mkdir -p data
python get_acs.py CA TX NY FL                       # ACS 2018 1-year person files via folktables (~2.4 GB on disk)

CONFIGS="acs:CA:35000 acs:CA:50000 acs:CA:75000 acs:CA:100000 acs:CA:125000 acs:TX:50000 acs:NY:50000 acs:NY:100000
acs:FL:50000 acs:FL:100000 race:CA:50000 race:TX:50000 race:NY:50000 race:FL:50000"

# Confirmatory runs (split seeds fixed in the analysis plan): ACS 5-9, Adult 10-19
export CACHE_DIR=cache_conf
for c in $CONFIGS; do python fit_cache.py "$c" logreg,xgb 5-9; done
python fit_cache.py adult logreg,xgb 10-19
python fit_cache.py adult_noproxy logreg,xgb 10-19
python conf_pipeline.py 0 1 conf

# Exploratory (development) runs: ACS 0-4, Adult 0-9
export CACHE_DIR=cache_expl
for c in $CONFIGS; do python fit_cache.py "$c" logreg,xgb 0-4; done
python fit_cache.py adult logreg,xgb 0-9
python fit_cache.py adult_noproxy logreg,xgb 0-9
python conf_pipeline.py 0 1 expl

# Tables, figures and the exploratory appendix analyses
python make_tables.py conf expl ../results/tables
python make_figures.py conf ../results/figures
python bootstrap_ci.py conf ../results/tables          # cluster-bootstrap CIs for the headline rule comparison
# POST-HOC loss-matrix sensitivity on the confirmatory splits (not part of the analysis plan; ~10 min per loss)
export CACHE_DIR=cache_conf
for L in "4 2 0.5" "2 4 0.5" "2 2 0.5" "4 2 1.0" "4 2 0.25"; do python sens_loss.py $L; done
python sens_analyse.py ../results/tables
python make_datatable.py ../results/tables
CACHE_DIR=cache_expl python appendix_extra.py ../results/tables
python audit_check.py conf
