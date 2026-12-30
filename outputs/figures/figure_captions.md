# Figure captions (P7)

All figures are built by `code/s09_figures.py` from saved tables (`outputs/tables/`), processed data and saved predictions (`outputs/models/`).

Style:
- Project theme `harbor`: Arial bold, badge panel letters, white panels.
- Conventional bicycle = ocean blue; e-assist bicycle = coral, throughout.
- Ember ramp for fatality, teal-navy ramp for shares and multipliers.
- 600 dpi PNG/TIFF/PDF/SVG.
- Boundaries: geoBoundaries ADM1 (CC BY 4.0).

## Workflow figure (Fig00_workflow; Figure 1 in the manuscript, other figures renumbered +1)
Methodological workflow. Built by `code/s12_workflow_flowchart.py`; all counts and estimates are read from the result tables.

Node types:
- Cylinder: data source.
- Rounded box: process.
- Diamond: decision.
- Parallelogram: dataset.
- Dashed box: records or variables excluded.
- Filled box: result.

Lanes:
- (A) Sample construction from the National Police Agency open data, 2019-2025, with exclusions at each decision.
- (B) Feature control.
  - Variables determined before or at impact enter the models.
  - Variables assigned after the crash are used only in sensitivity analyses.
  - Outcome-derived variables are excluded by design.
- (C) Three analysis tracks:
  - cross-fitted doubly robust (AIPW) estimation, with propensity-overlap trimming;
  - fatality prediction with model selection on 2024 and a single evaluation of the locked 2025 year;
  - SHAP explanation and regional estimation, retaining regions with at least 500 e-assist involvements whose confidence interval excludes 1.
- (D) Synthesis of the robustness checks.

## Graphical abstract (GraphicalAbstract)
Landscape story strip (180 × 76 mm, about 2.4:1, readable at small size). Built by `code/s11_graphical_abstract.py` from the result tables.
- (1) Nationwide data: locations of rider deaths and sample size.
- (2) The comparison: conventional against e-assist bicycles under the same crash conditions (28 pre-crash factors, doubly robust AIPW, explainable ML).
- (3) Findings: adjusted risk ratio, deaths per 1,000 crash-involved riders as an icon array (one figure per death; the light figure marks a fraction), and the absolute excess by rider age.
- Take-home ribbon along the bottom.

## Figure 1. E-assist and conventional bicycle riders in police-recorded injury crashes, Japan, 2019-2025 (515,785 rider involvements)
- (a) E-assist rider involvements by year, stacked by rider age group. Labels: e-assist share of all bicycle riders.
- (b) Crude rider fatality (death within 24 h) by year with Wilson 95% bands. Top labels: e-assist / conventional ratio.
- (c) Rider age distribution by bicycle type.
- (d) Crude fatality by age band (log scale) with Wilson 95% CIs and ratios.
- (e) Crude fatality by time of day.
- (f) The 391 e-assist rider deaths by crash type (one square per death).
- (g) Age-standardized fatality by crash type, conventional (blue) versus e-assist (coral). Standard: the conventional-rider age distribution. The right column gives each crash type's age-standardized share of involvements (conventional | e-assist).
- (h) Locations of rider deaths; Okinawa and remote islands not shown.

## Figure 2. Doubly robust effect of e-assist bicycles on rider death
- (a) Adjusted deaths per 1,000 crash-involved riders from cross-fitted augmented inverse probability weighting (AIPW). Setup: 5 folds grouped by crash, propensity trimmed to [0.01, 0.99]. The bracket gives the risk difference with its crash-clustered 95% CI.
- (b) Propensity of riding an e-assist bicycle by actual bicycle type; shaded zones are trimmed.
- (c) Quantitative bias analysis.
  - Plotted: the age-adjusted (Mantel-Haenszel) risk ratio if a share q of non-fatal e-assist riders had been recorded as conventional.
  - The vertical line marks the q at which the ratio reaches 1. Shading marks q ≤ 20%.
- (d) Risk ratios (95% CIs) across estimators and sensitivity analyses.
  - Coral: AIPW variants with the main adjustment set, and the ATT.
  - Gray: estimates without crash-configuration adjustment.
  - Blue: adjusted logistic-regression odds ratio.
- (e) E-value contours for the point estimate and the lower confidence limit.
- (f) Decomposition of the total excess (AIPW without counterpart, crash class or collision location) into the excess within the same crash configuration (main model) and the remainder associated with crash mix.

## Figure 3. Where the e-assist excess is concentrated
- (a) AIPW risk ratios by subgroup, using the same cross-fitted nuisance predictions. Levels with fewer than 200 e-assist involvements or 20 deaths are omitted.
- (b) Risk difference (percentage points) by rider age with 95% band.
- (c) Risk difference and risk ratio by rider age group and crash type. Cells with fewer than 300 e-assist involvements are not shown; this removed the heavy-vehicle row.
- (d) Risk difference by other party.
- (e) AIPW risk ratios for Japan's eight regions. Hatched regions are not estimated with useful precision: Hokkaido (24 e-assist involvements after trimming), Tohoku (516; 95% CI 0.38-1.95) and Shikoku (220).

## Figure 4. Explainable machine learning of rider death (LightGBM fitted on 2019-2024)
- SHAP values: native TreeSHAP on all 2,504 deaths plus 120,000 sampled non-fatal involvements, re-weighted to the full sample.
- (a) Global importance (mean |SHAP|, log-odds), colored by feature group.
- (b) Odds multiplier contributed by the e-assist indicator (exp SHAP) among e-assist riders, by age. Each row shows the density, interquartile range, median and a sample of points.
- (c) SHAP dependence for hour of day by bicycle type (points and weighted mean lines).
- (d-e) Model-predicted rider fatality by age and time of day, setting every rider to conventional (d) and to e-assist (e), all other features as observed. Log color scale.
- (f) Counterfactual contrast by age.
- (g) Mean e-assist odds multiplier by age group and crash type.
- (h) E-assist odds multiplier by other party (median, interquartile range).

## Figure 5. Prediction of rider death on the locked 2025 test year (70,487 riders; 301 deaths)
- Model: LightGBM, selected on 2024 validation log loss, refitted on 2019-2024 and evaluated once.
- (a) ROC curves overall and by bicycle type.
- (b) Precision-recall curve against the base rate.
- (c) Calibration by predicted-risk groups (cuts at the 50th, 80th, 90th, 95th, 98th, 99th and 99.5th percentiles), with Wilson 95% CIs; labels give deaths per group.
- (d) 2024 validation comparison of candidate models. Shading is by rank within each column (darker = better).
- (e) Test PR-AUC by age (labels: ROC-AUC) with base rates.
- (f) Decision curve (net benefit per 1,000 riders).

## Figure 6. Geography of e-assist riding and rider deaths
- (a) E-assist share of bicycle rider involvements by prefecture. Moran's I uses four nearest neighbors and 9,999 permutations. Boxes mark panels c and d.
- (b) Bivariate map of e-assist share and the share of e-assist riders aged 65+ (tertiles).
- (c) Rider deaths in the Greater Tokyo area.
- (d) Rider deaths in the Osaka-Kyoto-Kobe area.
- (e) E-assist share of rider deaths against e-assist share of riders by prefecture (marker size = deaths). Lines mark equal shares (1×) and twice the share (2×).
- (f) Moran scatter of standardized e-assist share against its spatial lag, colored by quadrant.
