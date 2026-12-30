# When Bicycle Crashes Turn Fatal: Comparing E-Assist and Conventional Bicycle Riders in Japan Using Doubly Robust Estimation and Explainable Machine Learning

**Authors:** Md Kamrul Islam and Mahbub Hassan

Code, protocol and results for the paper:

> Islam, M. K., & Hassan, M. (2026). *When Bicycle Crashes Turn Fatal: Comparing E-Assist and Conventional Bicycle Riders in Japan Using Doubly Robust Estimation and Explainable Machine Learning*.

![Workflow](outputs/figures/png/Fig00_workflow.png)

## What the study does
The study uses every police-recorded injury crash in Japan from 2019 to 2025, from the National Police Agency open data: 2,182,298 crashes.

- **Sample:** 515,785 bicycle riders. Of these, 33,241 rode electrically power-assisted (e-assist) bicycles and 2,504 died within 24 hours.
- **Effect:** a cross-fitted, doubly robust estimator (AIPW with LightGBM nuisance models) estimates the effect of riding an e-assist rather than a conventional bicycle on rider death.
- **Decomposition:** the excess is split into the part due to crash configuration and the part within the same kinds of crashes.
- **Checks:** seven sensitivity specifications, an E-value and a misclassification bias analysis test the main estimate.
- **Prediction:** a fatality model is selected on 2024 and evaluated once on the locked 2025 year, then explained with SHAP.

| Result | Value |
|---|---|
| Adjusted fatality, e-assist vs conventional | 1.20% vs 0.52% |
| Risk ratio (95% CI) | 2.30 (1.98 to 2.67) |
| Excess deaths per 1,000 crash-involved riders | 6.8 |
| Sensitivity specifications (risk ratios) | 1.94 to 2.72 |
| E-value | 4.03 |
| Share of the excess due to crash configuration | about one quarter |
| Absolute excess, riders aged 75+ | 2.71 percentage points |
| 2025 test (single evaluation) | ROC-AUC 0.945, PR-AUC 0.285, calibration slope 1.06 |

![Graphical abstract](outputs/figures/png/GraphicalAbstract.png)

## Repository layout
```
code/
  common.py                  paths, code maps, leakage guards (forbidden-feature assertions)
  s01_download.py            NPA open data 2019-2025 + geoBoundaries prefectures, SHA-256 manifest
  s02_build_riders.py        rider-involvement sample (one row per bicycle party A/B)
  s03_aipw.py                cross-fitted AIPW: main estimate, subgroups, sensitivity runs
  s04_bias_or_qie.py         ATT, adjusted logistic OR, misclassification bias analysis
  s05_predict.py             model selection on 2024, single locked evaluation on 2025
  s06_descriptives.py        descriptive and age-standardized tables
  s07_xai.py                 TreeSHAP explanations and counterfactual contrasts
  s08_spatial.py             regional AIPW, prefecture shares, Moran's I
  s10_extra_tables.py        age x crash-type AIPW cells, time-of-day table
  s09_figures.py             results figures (Fig01-Fig06)
  s11_graphical_abstract.py  graphical abstract
  s12_workflow_flowchart.py  methodology flowchart (Fig00)
  s13_manuscript_tables.py   LaTeX tables for the manuscript
  figstudio/                 plotting theme and helpers
configs/p7.yaml              seeds, splits, trimming bounds, fixed nuisance settings
docs/PROTOCOL.md             analysis protocol written before outcome modeling, with dated amendments
outputs/tables/              every result table (CSV) used in the paper
outputs/figures/             figures (PNG, PDF) and captions
outputs/reports/TEST_LOCK.json  record of the single evaluation of the 2025 test year
data/raw/MANIFEST.json       SHA-256 hashes of the downloaded source files
```

## Reproducing the analysis
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
rm outputs/reports/TEST_LOCK.json   # fresh clone only: models are not shipped
bash run_all.sh
```
`run_all.sh` downloads about 450 MB of open data and runs every step. Steps that fit models take several minutes each on a laptop. Seeds and model settings are fixed in `configs/p7.yaml`, so the published tables are reproduced.

## Leakage control and design decisions
- Only the 28 variables fixed before or at impact enter the models.
- The following are excluded by design, and code assertions enforce this:
  - fields derived from the outcome (crash severity class, death and injury counts, the other party's injury, vehicle damage);
  - fields assigned after the crash (party order, impact points), which are used only in a sensitivity analysis.
- Cross-fitting folds are grouped by crash, so a rider's nuisance predictions never use the other rider in the same crash.
- The 2025 test year was evaluated once, recorded in `TEST_LOCK.json`, and `s05_predict.py` refuses to run while the lock exists.
- Every deviation from the original protocol is dated and explained in `docs/PROTOCOL.md`. Two examples:
  - **Quasi-induced exposure withdrawn:** the open data order parties by a road-user hierarchy, not by responsibility.
  - **Regional estimates:** these replaced prefecture-level estimates, which were unstable after trimming.

## Data and licenses
- **Crash data:** National Police Agency of Japan, Traffic Accident Statistics Open Data (https://www.npa.go.jp/publications/statistics/koutsuu/opendata/index_opendata.html), Public Data License 1.0. The raw data are not redistributed here.
- **Prefecture boundaries:** geoBoundaries (Runfola et al., 2020), CC BY 4.0.
- **Code:** MIT License (see `LICENSE`).

## Citation
Please cite the paper above.
