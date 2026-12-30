#!/usr/bin/env bash
# Reproduce the full analysis. Run from the repository root:  bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")/code"
PY=${PYTHON:-python}
$PY s01_download.py          # NPA open data 2019-2025 + prefecture boundaries (~450 MB)
$PY s02_build_riders.py      # rider-level analysis sample
$PY s03_aipw.py              # cross-fitted AIPW: main estimate + sensitivity runs
$PY s04_bias_or_qie.py       # ATT, adjusted logistic OR, misclassification bias analysis
$PY s06_descriptives.py      # descriptive tables
# s05 evaluates the locked 2025 test year ONCE; it refuses to run while outputs/reports/TEST_LOCK.json exists.
# Delete that file only to reproduce the evaluation from scratch.
if [ ! -f ../outputs/models/explain_lgbm.txt ]; then
  if [ -f ../outputs/reports/TEST_LOCK.json ]; then
    echo "Fresh clone: models are not shipped. Remove outputs/reports/TEST_LOCK.json to refit and re-score 2025"
    echo "(seeds are fixed, so the reported test metrics are reproduced), then run this script again."
    exit 1
  fi
  $PY s05_predict.py
fi
$PY s07_xai.py               # SHAP explanations (needs the model saved by s05)
$PY s08_spatial.py           # regional AIPW, Moran's I
$PY s10_extra_tables.py      # age x crash-type AIPW cells, hour table
$PY s09_figures.py           # results figures
$PY s11_graphical_abstract.py
$PY s12_workflow_flowchart.py
