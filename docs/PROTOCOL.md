# P7 Protocol: E-assist versus conventional bicycle rider fatality in Japan

Version 1.0, written November 10, 2026, before any outcome model was fitted.
Changes after this date are logged in the Amendment log at the end, with date and reason.

## 1. Question and estimands

Working title: *Why are e-assist bicycle crashes deadlier? Explainable and doubly robust evidence from two million police-recorded crashes in Japan, 2019-2025.*

- **RQ1 (effect).** Among bicycle riders involved in police-recorded injury crashes, is riding an electrically power-assisted bicycle (e-assist) associated with a higher probability of death within 24 hours than riding a conventional bicycle, after adjustment for rider age, counterpart, road, time and place?
  - Estimand: average treatment effect on the risk difference scale (ATE-RD) and the risk ratio (ATE-RR), plus the effect among e-assist riders (ATT-RD). Estimated by cross-fitted augmented inverse probability weighting (AIPW, a doubly robust estimator).
- **RQ2 (heterogeneity and mechanisms).** For whom and in which circumstances is the e-assist excess largest?
  - Subgroup AIPW estimates by rider age band, counterpart type, speed limit, terrain and light condition.
  - Explainable ML: SHAP values and SHAP interaction values from the best predictive model.
- **RQ3 (involvement).** Are e-assist riders more often the primary party (party A, the party judged most responsible) than conventional riders of the same age?
  - Quasi-induced exposure: relative involvement ratio (RIR) by bicycle type and age band.
- **RQ4 (prediction and transfer).** How well does a fatality model trained on 2019-2023 data predict 2025?
  - The 2025 test year is locked and evaluated once.
- **Spatial description.** Where are fatal e-assist crashes, and how does the adjusted excess vary across prefectures?

Interpretation rule: the data contain crashes only. Results describe severity given a police-recorded injury crash, and at-fault involvement relative to not-at-fault involvement. They do not describe crash risk per kilometer.

## 2. Data

- Source: National Police Agency (NPA), Traffic Accident Statistics Open Data (交通事故統計情報のオープンデータ), 2019-2025.
  - Main record (honhyo) has one row per injury crash.
  - Licence: Public Data License 1.0, compatible with CC BY 4.0.
  - SHA-256 manifest: `data/raw/MANIFEST.json`.
- Supplementary record (hojuhyo) covers parties beyond A and B. It is not used for the rider sample, because the main record carries the full field set only for parties A and B. This is a limitation: riders who were a third or later party are excluded.
- Codebooks: per year in `data/raw/<year>/`.
  - Core fields are identical 2019-2025.
  - Fields added in 2022 (sunrise and sunset, ADAS "support car" flag, cognitive test days, automatic transmission, driving practice) are used only in supplementary analyses on 2022-2025.

## 3. Unit, treatment, outcome

- **Unit:** a rider involvement, meaning one party (A or B) whose party type is 51 (conventional bicycle) or 52 (e-assist bicycle). A crash between two bicycles yields two rows. The crash key is year + prefecture code + police station code + record number.
- **Treatment:** `T = 1` for e-assist (52), `T = 0` for conventional (51). Pedal-free throttle e-bikes are legally mopeds and are coded elsewhere. Possible miscoding is a stated limitation.
- **Outcome:** `Y = 1` if the rider's personal injury code is 1 (death within 24 hours). Otherwise `Y = 0` (injured, code 2, or no injury, code 4).
- **Exclusions**, all recorded in a flow table:
  1. Rider injury code 0 ("not applicable").
  2. Rider age code 00 ("unknown").
  3. Rows with invalid date or coordinates (coordinates are needed for maps only, so invalid coordinates do not exclude a row from modelling).

## 4. Covariates (adjustment set X)

Only variables fixed before or at the moment of the crash, and not produced by its severity:

| Group | Variables |
|---|---|
| Rider | age band (0-24, 25-34, 35-44, 45-54, 55-64, 65-74, 75+); stop-sign regulation (sign and marking) facing the rider |
| Counterpart | type (grouped: none or object, pedestrian, conventional bicycle, e-assist bicycle, e-scooter, moped and motorcycle, passenger car, light passenger car, small truck, medium and large truck, bus, special vehicle, train or tram, other); counterpart age band; counterpart vehicle use (commercial or private); counterpart designated speed limit; stop-sign regulation facing the counterpart |
| Crash configuration | crash class (vehicle-to-vehicle, single vehicle, vehicle-to-pedestrian, train); collision location (link, intersection, other) |
| Road | terrain (densely inhabited urban, other urban, non-urban); road shape (intersection, near intersection, tunnel, bridge, curve, other link, level crossing); carriageway width; alignment (curve or straight by up, down or flat gradient); median or centerline type; footway separation; signal type; Zone 30 |
| Environment | weather; road surface; light (day, dawn, dusk, night) |
| Time and place | year; month; day of week; holiday; hour of day; prefecture (47) |

**Excluded by design (leakage or post-outcome):**
- crash severity class (事故内容), death and injury counts;
- counterpart injury;
- vehicle damage degree, both parties;
- airbag fields.

**Held out from the main adjustment set and used in sensitivity analyses only:**
- **Party role (A or B).** The role is assigned after the crash. A deceased rider cannot give an account, which may shift the role assignment.
- **Impact points.** These are crash mechanics that can lie on the causal path from bicycle type to fatality.

Code asserts that no forbidden column enters any feature matrix.

## 5. Splits and validation

- **Effect estimation (RQ1, RQ2):**
  - AIPW on 2019-2025 with 5-fold cross-fitting, folds grouped by crash key and stratified by year.
  - Nuisance models: LightGBM classifiers, with hyperparameters fixed in `configs/p7.yaml` before the first run.
  - Primary trimming: propensity in [0.01, 0.99]. Overlap is reported.
- **Prediction (RQ4):**
  - Train 2019-2023. Validation 2024 for model selection, early stopping and calibration choice. Test 2025 evaluated once, locked in `outputs/reports/TEST_LOCK.json`.
  - Candidates: logistic regression (main effects, one-hot); LightGBM; CatBoost.
  - Selection metric: validation log loss. Reported: PR-AUC (primary for a rare event), ROC-AUC, Brier score, calibration slope and intercept.
  - The final model is refit on 2019-2024 with the selected settings before the single test evaluation.
- **Leakage checks** (asserts in code):
  - no crash key shared across train, validation and test;
  - years strictly ordered;
  - encoders, imputation and category levels learned on training data only;
  - forbidden columns absent.

## 6. Analyses

1. **Descriptives:** sample flow; counts and crude fatality by type, year, age band and counterpart.
2. **RQ1:**
   - Crude risk ratio.
   - Adjusted logistic regression odds ratio with crash-clustered standard errors.
   - AIPW ATE-RD, ATE-RR and ATT-RD with influence-function 95% confidence intervals.
   - E-value for the risk ratio.
3. **RQ2:**
   - AIPW by subgroup, with the same cross-fitted nuisance predictions restricted to the subgroup.
   - SHAP global importance; SHAP interaction values for e-assist with age, counterpart and speed limit; dependence plots.
4. **RQ3:**
   - Two-party crashes in which the rider and the counterpart are both identified road users.
   - RIR(type, age) = [share of party-A involvements] / [share of party-B involvements], with bootstrap 95% CI resampling crashes.
   - Assumption stated: not-at-fault involvement is proportional to exposure.
5. **RQ4:** model comparison on validation; single test evaluation; calibration curve; performance by year and by age band.
6. **Spatial:**
   - Decode coordinates (packed degrees, minutes, seconds).
   - Maps of e-assist fatal crashes and prefecture-level AIPW excess.
   - Moran's I on prefecture estimates, with a queen-contiguity-like neighbor list from the prefecture adjacency (islands linked to their nearest neighbor).
7. **Sensitivity:**
   - (a) add party role and impact points;
   - (b) drop counterpart variables;
   - (c) exclude 2020-2021 (pandemic years);
   - (d) single-bicycle crashes only and two-party crashes only;
   - (e) alternative trimming [0.05, 0.95];
   - (f) logistic-regression nuisances instead of LightGBM;
   - (g) 2022-2025 subset adding the ADAS flag of the counterpart car.

## 7. Reporting

- US English and US dates throughout.
- Figures use a theme not used by any other paper of the author (`nature` theme of figure-studio, white panels, multi-panel), 600 dpi, each inspected.
- All manuscript numbers are generated by scripts in `code/` and verified against `outputs/tables/`.

## Amendment log

- **November 10, 2026 (after the main AIPW run, before any sensitivity or prediction run).**
  - **Added: quantitative bias analysis for differential exposure misclassification.** E-assist status may be recorded more completely in fatal crashes, which receive fuller investigation, than in non-fatal ones. We compute the risk ratio corrected for a share q (0 to 40%) of true e-assist riders in non-fatal involvements being coded as conventional, and report the q at which the corrected risk ratio reaches 1.
    - Reason: a reviewer-relevant threat that was not anticipated in version 1.0.
    - The primary estimand is unchanged.
  - **Added: ATT with upper-only trimming (propensity <= 0.99).** The two-sided primary trim removed 101,915 conventional involvements with propensity < 0.01. ATT does not require that lower bound.
    - Reported alongside the primary estimate; the primary estimate is unchanged.
  - **Pre-modeling grouping:** counterpart levels with fewer than 400 involvements (other light vehicle, e-scooter, special vehicle, train or tram) were merged into "other". This decision was based on counts only.
- **November 10, 2026: RQ3 (quasi-induced exposure) withdrawn.**
  - Reason:
    - The open-data documentation does not define party A as the primary (most responsible) party.
    - The data show a road-user hierarchy instead. In 2019-2025 a bicycle is never party A when the other party is a motor vehicle (0 of 387,540 crashes) or a motorcycle or moped (0 of 22,257).
    - Party order therefore cannot identify fault, and any quasi-induced exposure estimate would be an artifact.
    - Exploratory QIE output produced before this check was deleted and is not reported.
  - Consequences:
    - Party role is close to redundant given counterpart type. It stays only in sensitivity run (a).
    - Counterpart speed limit and vehicle use are recorded whenever the counterpart is a motor vehicle; they are not role proxies.
  - **Replacement RQ3: crash-configuration decomposition.**
    - Total effect: AIPW adjusting only for rider age, road, environment, time and place, without counterpart, crash class or collision location.
    - Controlled direct effect: the primary model.
    - The difference is described as the part of the excess associated with crash configuration (for example, more single-bicycle or heavy-vehicle crashes).
    - Also reported: age-standardized crash-configuration composition by bicycle type.
- **November 10, 2026: spatial analysis revised.**
  - Prefecture-level AIPW excess is not reported. After two-sided trimming, several prefectures retain fewer than 50 e-assist involvements. The pseudo-outcome means were unstable (between-prefecture SD of about 3.3 percentage points, against a national estimate below 1 point), and empirical-Bayes shrinkage could not stabilize them.
  - Replaced by:
    1. AIPW estimates for Japan's eight conventional regions;
    2. a prefecture map of e-assist share, with Moran's I;
    3. a point map of fatal crashes.
  - Spatial weights: four nearest prefecture centroids, row-standardized. This replaces the contiguity weights, because Hokkaido, Shikoku, Kyushu and Okinawa are not contiguous by land.
