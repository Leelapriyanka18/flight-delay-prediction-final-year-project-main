ARCHIVED ACADEMIC NARRATIVE ? CURRENT RESULTS NOTICE (13 November 2026)
This document preserves earlier project material and may describe historical XGBoost results or older verification. The current selected models are corrected-v2 LightGBM (flight-only threshold 0.20; weather threshold 0.23). Use README.md and the linked corrected-v2, final Q2 and calibration reports for current results and limitations. Independent Q2 evaluation is completed; Docker and GitHub publication remain unverified.

# Presentation Content

Step 3 audit update (2026-10-11): PARTIAL. The current sandbox test run passed 86 tests, with 0 failures and 0 skips. One PytestCacheWarning concerns permission to write the existing pytest cache; it is not a model warning. Streamlit AppTest verified startup, both prediction outcomes, results, methodology, About, summary download, explicit legacy selection, and model-loading errors. Threshold remains 0.21. Earlier 40-test results and unavailable-Python statements below describe the archived 2026-10-03 review. Git metadata is absent and Docker is unavailable.

## Final review status and interpretation

**ACADEMIC PROJECT — COMPLETE WITH DOCUMENTED EXTERNAL VALIDATION LIMITATION.** The saved Q1 2024 experiment compares the same 313,584 flights with complete weather (99.996% of selected BTS flights). At the selected thresholds, weather XGBoost improves F1, ROC-AUC, PR-AUC, and several other metrics, while recall is lower. This single-period test does not establish generalization. The test report records 40 passed, 0 failed, 0 skipped, 0 warnings; this review could not rerun it because Python is unavailable. No live weather, airline integration, calibrated probabilities, year-round validation, or cloud deployment is implemented.

## Slide 1 — Title

**Flight Delay Prediction Using Machine Learning with Weather Data Integration**  
B.Tech Major Project — real historical flight/weather evaluation.

## Slide 2 — Research question

Does adding weather observations available before scheduled departure improve delay classification compared with a flight-only model on the same flights and chronological partitions?

## Slide 3 — Existing system and project gap

- Earlier demo workflow used synthetic data and was useful for demonstrating the interface.
- Synthetic metrics do not establish real airline performance.
- The research extension uses public BTS flights and NOAA historical observations.
- Main challenge: prevent future or stale weather from entering predictions; only 13 selected flights lack an eligible complete observation.

## Slide 4 — Proposed system

- Compare schedule-only and schedule-plus-weather classifiers.
- Predict departure delay of at least 15 minutes.
- Evaluate on identical weather-matched flights and chronological periods.
- Show a manually supplied prediction in a local Streamlit application.

## Slide 5 — System architecture

```text
BTS flights + NOAA observations
             ↓
cleaning, timezone conversion, point-in-time weather join
             ↓
shared chronological cohort → training and validation selection
             ↓
frozen test evaluation → model artifact → Streamlit UI
```

The application has no live weather or flight service connection.

## Slide 6 — Sources and cohort

- BTS monthly On-Time Reporting Carrier Performance files, January–March 2024.
- NOAA NCEI Global Hourly observations at six verified airport stations: ATL, ORD, DFW, JFK, LAX, SFO.
- 313,597 selected BTS flights before weather coverage filtering; 20,673 processed NOAA observations, of which 19,992 have all four required weather fields; 313,584 of 313,597 selected flights join (99.996% coverage).
- Coverage is visibility-limited: temperature, humidity, and wind individually cover 99.996%, after correcting the VIS sentinel parser, complete-weather coverage is 99.996%.
- Target: BTS `DepDelay >= 15` minutes. Joined target has 65,269 delayed, 248,315 on time.
- BTS public-data terms and NOAA open data policy; source hashes and station/timezone map in the manifest.

## Slide 7 — Point-in-time weather

Prediction time is scheduled departure minus 60 minutes. Origin-local BTS time is converted to UTC. The join uses the latest complete same-station NOAA observation at or before that instant and no older than six hours. Temperature, wind, visibility, and humidity are required. Humidity is derived from same-time temperature and dew point; NOAA RH1 is omitted because it is a 24-hour summary. Leakage check found zero future matches.

## Slide 8 — Shared chronological experiment

| Split | Dates | Rows |
|---|---|---:|
| Train | Jan 1–Mar 3, 2024 | 211,644 |
| Validation | Mar 4–17, 2024 | 50,472 |
| Test | Mar 18–31, 2024 | 51,468 |

Both systems use the same rows and split. The flight + weather system adds temperature, derived humidity, wind speed, and visibility.

## Slide 9 — Models and imbalance handling

Both systems evaluate Logistic Regression, Random Forest, XGBoost, LightGBM, and Stacking Ensemble. A small randomized search uses chronological training folds. SMOTENC is fit only inside training folds, before one-hot encoding. Stacking generates meta-features from expanding earlier time prefixes. Test records are not used for tuning, selection, or threshold choice.

A fixed majority-class baseline predicts on-time using training prevalence and a 0.50 threshold. It reaches 78.1% accuracy but 0% recall/F1, showing why accuracy is not a useful selection target by itself.

## Slide 10 — Selected held-out results

Validation F1 selected XGBoost for both systems. Frozen thresholds are 0.23 flight-only and 0.21 flight + weather.

| System | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flight-only | 0.4013 | 0.2517 | 0.8781 | 0.2675 | 0.3912 | 0.6434 | 0.3225 |
| Flight + weather | 0.5212 | 0.2870 | 0.7989 | 0.4433 | 0.4223 | 0.6900 | 0.3770 |

Weather raises accuracy, precision, F1, ROC-AUC, PR-AUC, specificity, balanced accuracy, and MCC, and lowers Brier score; recall is lower. This is a single-period result, not external validation.

## Slide 11 — Application

The Streamlit app loads the real-data-trained pipeline when available and shows manually supplied weather inputs for interactive prediction. NOAA history was used in the experiment, but no historical lookup or live weather service is connected. Displayed probabilities are uncalibrated.

## Slide 12 — Limitations and next work

The study covers one quarter and six origins; complete weather matches retain 99.996% of selected flights because the prior visibility loss came from sentinel misclassification. A validation-only missingness comparison favored complete-case for F1/recall, while imputation improved Brier/accuracy/PR-AUC. A chronological sigmoid/isotonic calibration check did not improve Brier, so probabilities remain uncalibrated. Extend across years and stations, investigate coverage selection, add archived forecasts available at prediction time, and validate on a later independent season. Do not present the current result as deployed or operational.

## References

- BTS TranStats On-Time archives: https://transtats.bts.gov/PREZIP/
- NOAA NCEI Global Hourly: https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database
- NOAA ISD format and quality flags: https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf
- Data provenance, hashes, counts: `data/real/processed/source_manifest.json`
- All model results: `reports/results/real/flight_only_vs_weather.csv`
