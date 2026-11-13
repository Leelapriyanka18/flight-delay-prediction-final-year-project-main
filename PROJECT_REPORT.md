ARCHIVED ACADEMIC NARRATIVE ? CURRENT RESULTS NOTICE (13 November 2026)
This document preserves earlier project material and may describe historical XGBoost results or older verification. The current selected models are corrected-v2 LightGBM (flight-only threshold 0.20; weather threshold 0.23). Use README.md and the linked corrected-v2, final Q2 and calibration reports for current results and limitations. Independent Q2 evaluation is completed; Docker and GitHub publication remain unverified.

# Flight Delay Prediction Using Machine Learning and Weather Data

Step 3 audit update (2026-10-11): PARTIAL. The current sandbox test run passed 86 tests, with 0 failures and 0 skips. One PytestCacheWarning concerns permission to write the existing pytest cache; it is not a model warning. Streamlit AppTest verified startup, both prediction outcomes, results, methodology, About, summary download, explicit legacy selection, and model-loading errors. Threshold remains 0.21. Earlier 40-test results and unavailable-Python statements below describe the archived 2026-10-03 review. Git metadata is absent and Docker is unavailable.

## Project Report

**Project type:** B.Tech major project / academic research prototype  
**Study period:** January 1–March 31, 2024  
**Current evidence status:** Academic project; additional temporal and external validation is required.

## Abstract

This project builds and evaluates a machine-learning system for predicting whether a scheduled flight will depart at least 15 minutes late. It asks whether adding weather observations available before departure improves prediction compared with using flight schedule and route information alone. Public BTS on-time records for six U.S. origin airports in Q1 2024 are joined to NOAA NCEI hourly surface observations. Weather is matched to each scheduled flight using the latest complete observation from the same airport station at or before 60 minutes before departure, with a six-hour maximum age. A shared cohort and chronological train, validation, and final test periods are used for both feature systems. Five classifiers are evaluated, with validation-only model and threshold selection; SMOTENC is confined to training folds. On the March 18–31 test period, validation-selected XGBoost with weather has higher F1 (0.4223 vs 0.3912), ROC-AUC (0.6900 vs 0.6434), and PR-AUC (0.3770 vs 0.3225) than flight-only XGBoost, but lower recall (0.7989 vs 0.8781). The comparison is limited to one quarter, six airports, and flights with complete matched weather. Weather measurements are historical observations, not archived forecasts, and the local application has no live data feed.

## 1. Introduction

Flight delays affect travelers, airline operations, airport resources, and connecting itineraries. A pre-departure classifier can help identify flights that merit closer attention, but a model is only useful when evaluated without information that would be unavailable at prediction time. Weather conditions are a plausible source of predictive information, yet a historical weather join can introduce leakage if it uses observations recorded after the decision point.

This project develops a reproducible research pipeline and local Streamlit interface, then compares two systems on identical flights: one using flight features and another adding four weather features. The goal is to measure predictive differences under a point-in-time rule, not to claim causal effects or production readiness.

### 1.1 Research question

For flights with complete eligible weather observations, does adding pre-departure weather improve classification of departures delayed by at least 15 minutes compared with a flight-only system evaluated on the same records and dates?

### 1.2 Objectives

1. Process BTS flight records and NOAA hourly observations for six major U.S. airports.
2. Match only weather known by the defined prediction time and audit timestamp ordering.
3. Train and compare five classifiers on flight-only and flight-plus-weather features.
4. Control class imbalance and prevent validation/test data from entering training transformations.
5. Evaluate with a chronological holdout, multiple classification metrics, and paired uncertainty intervals.
6. Package the selected weather model in a local interactive application and document its limitations.

## 2. Data and cohort

### 2.1 Sources

Flight records are the January, February, and March 2024 monthly archives from the [Bureau of Transportation Statistics On-Time Reporting Carrier On-Time Performance](https://transtats.bts.gov/PREZIP/). Weather is from [NOAA NCEI Integrated Surface Database / Global Hourly](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database). NOAA station history was used to identify the airport stations. The NOAA ISD format documentation defines the weather fields and quality codes. BTS and NOAA are public U.S. government data sources; source archive hashes and detailed provenance are recorded in `data/real/processed/source_manifest.json` and `reports/results/real/experiment_manifest.json`.

The selected airports are Atlanta (ATL/KATL), Chicago O’Hare (ORD/KORD), Dallas/Fort Worth (DFW/KDFW), New York JFK (JFK/KJFK), Los Angeles (LAX/KLAX), and San Francisco (SFO/KSFO). Local scheduled departure times are converted to UTC using the relevant IANA timezone.

### 2.2 Cohort construction

The three BTS archives contain 1,658,259 rows. Filtering to the six origin airports leaves 318,396 records; required-field and Q1 date cleaning leaves 313,597. Invalid schedule-time and prediction-time records were not lost after this stage. NOAA processing yields 20,673 Q1 station observations, of which 19,992 have all four required model weather fields together. After the temporal join and complete-weather rule, 313,584 flights remain (99.996% of the selected BTS subset); 13 flights are unmatched. The matched cohort includes 65,269 delayed and 248,315 on-time flights.

The visibility parser audit found and corrected a sentinel-handling defect that previously discarded valid visibility distances. The corrected cohort is used throughout this report. Coverage details are available in `reports/results/real/weather_coverage_analysis.csv` and its companion JSON.

### 2.3 Target and features

The binary target is 1 when BTS `DepDelay` is at least 15 minutes and 0 otherwise. Flights without a usable departure delay or required scheduled fields are excluded; canceled flights without an actual departure delay are not assigned an invented label. Actual departure delay, arrival outcomes, actual times, and other post-departure fields are excluded from model predictors. No target-derived historical delay aggregates are used in the real-data experiment.

Scheduled departure and arrival hour, calendar fields, distance, scheduled elapsed duration, and categorical route/carrier-related fields form the flight predictors. BTS distance in miles is converted to kilometers. The weather system adds temperature (°C), relative humidity (%), wind speed (km/h), and visibility (km). Humidity is computed from temperature and dew point from the same observation. NOAA quality flags and missing-value sentinels are handled; the RH1 24-hour summary is not used.

## 3. Weather integration and leakage controls

For each flight, prediction time is scheduled origin-local departure minus 60 minutes, converted to UTC. A backward as-of match selects the latest eligible observation from the same airport station whose timestamp is no later than prediction time. Observations older than six hours are rejected. The leakage audit found zero future-weather matches. Flights lacking any one of the four required weather fields in an eligible observation are excluded from both model systems, so the flight-only comparator uses exactly the same records as the weather model.

This design prevents future observations from entering the weather predictors, but it uses historical observed weather as a proxy. The project does not have archived weather forecasts that would have been available operationally at the prediction time.

## 4. Methodology

### 4.1 Chronological split

Rows are ordered by flight date and separated into fixed date windows. Both feature systems use the same partitions.

| Partition | Dates (inclusive) | Flights | Delayed | On time |
|---|---|---:|---:|---:|
| Train | 2024-01-01–2024-03-03 | 211,644 | 42,574 | 169,070 |
| Validation | 2024-03-04–2024-03-17 | 50,472 | 11,420 | 39,052 |
| Final test | 2024-03-18–2024-03-31 | 51,468 | 11,275 | 40,193 |

### 4.2 Preprocessing and class imbalance

Missing-value imputation, categorical encoding, numerical scaling where required, and sampling are fit within training pipelines. SMOTENC handles mixed numerical and categorical inputs and is applied only inside training folds. Validation and final test data are never resampled. In the temporal stacking workflow, base learners generate out-of-time meta-features from earlier training prefixes.

### 4.3 Models, tuning, and selection

The five classifiers are Logistic Regression, Random Forest, XGBoost, LightGBM, and a Stacking Ensemble. Randomized search uses a reproducible, chronologically selected sample of up to 20,000 training records and two expanding `TimeSeriesSplit` folds. The selected pipelines are refit using training plus validation data after selection. Thresholds are selected using validation F1 from a 0.10–0.90 grid in 0.01 increments; ties favor a value near 0.50. Final test data are held for evaluation and are not used to choose models, parameters, or thresholds.

Validation F1 selected XGBoost for both systems. The frozen thresholds are 0.23 for flight-only and 0.21 for flight plus weather. The saved production research artifact is `models/real_flight_weather.joblib` (version `real-1.0.0`).

### 4.4 Evaluation measures and uncertainty

Reported metrics include accuracy, precision, recall, specificity, F1, ROC-AUC, PR-AUC, balanced accuracy, Matthews correlation coefficient (MCC), and Brier score. A fixed majority-class baseline is included to show why accuracy alone can be misleading. Paired nonparametric bootstrap intervals use 500 resamples of identical test-flight indices for both systems (seed 42). They are descriptive uncertainty summaries, not a causal estimate or model-selection procedure. Probability calibration was examined on validation data; no calibration method was applied to the released artifact.

## 5. Results

### 5.1 Selected-model test comparison

| Selected model | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | PR-AUC | Balanced accuracy | MCC | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Flight-only XGBoost (threshold 0.23) | 0.4013 | 0.2517 | 0.8781 | 0.2675 | 0.3912 | 0.6434 | 0.3225 | 0.5728 | 0.1419 | 0.1758 |
| Flight + weather XGBoost (threshold 0.21) | 0.5212 | 0.2870 | 0.7989 | 0.4433 | 0.4223 | 0.6900 | 0.3770 | 0.6211 | 0.2054 | 0.1612 |

At the frozen operating points, adding weather improves accuracy, precision, specificity, F1, ROC-AUC, PR-AUC, balanced accuracy, and MCC, and lowers Brier score. Recall decreases. The model therefore presents a trade-off: the weather model identifies fewer delayed flights but has stronger overall discrimination and F1 on this test cohort.

The paired bootstrap 95% interval for the weather-minus-flight-only difference is 0.0281 to 0.0341 for F1, 0.0427 to 0.0501 for ROC-AUC, 0.0493 to 0.0594 for PR-AUC, and −0.0153 to −0.0140 for Brier score. The recall difference is −0.0859 to −0.0735. Full intervals for all metrics are in `reports/audit/final_model_selection_report.md` and `reports/results/real/statistical_evaluation.json`.

The majority-class baseline predicts every flight on time. It achieves 0.7809 accuracy and 1.0000 specificity, but 0 recall and 0 F1; ROC-AUC is 0.5000. Its high accuracy results from the majority on-time class and is not evidence of useful delay detection.

### 5.2 Other models and diagnostics

All five models for both systems, plus the majority baseline, are tabulated in `reports/results/real/evaluation_metrics.json` and the comparison CSV artifacts. In the weather system, LightGBM has the highest test F1 among the five fitted model rows (0.4399) at its validation-selected threshold; XGBoost remains the selected production artifact because the documented model-selection process selected by validation F1. The test scores are reported for comparison and do not replace the validation-only selection decision.

Validation-only comparison of missing-weather handling found trade-offs between complete-case training and median imputation with missingness indicators; complete case was retained for the primary F1-oriented experiment. A chronological validation calibration comparison did not show a Brier improvement from sigmoid or isotonic calibration, so raw probabilities are retained. The application labels them uncalibrated. Airport and hour breakdowns, feature importance, weather coverage, and cohort analyses are descriptive; feature importance does not establish causation.

## 6. Application and implementation

The project is implemented in Python with pandas, NumPy, scikit-learn, imbalanced-learn, XGBoost, LightGBM, joblib, and Streamlit. The Streamlit application in `app/app.py` loads the real model when available and provides manual flight/weather input, prediction and risk indicators, model results, and methodology information. Weather is entered by the user. The app does not retrieve live weather, live flight status, or airline data; it is a local research application, not an operational alerting or deployed service.

The repository also retains an earlier synthetic demo pipeline and outputs. Those demonstration artifacts are separate from the real BTS/NOAA experiment and are not evidence for the findings in this report.

## 7. Verification and reproducibility

The project test report records 40 passed, 0 failed, 0 skipped, and 0 warnings. Data processing, target and feature rules, temporal weather matching, leakage checks, model/prediction behavior, and application interactions have associated tests or audits. A headless Streamlit server health check also passed. Reproduction commands, dependency versions, source hashes, and generated result files are documented in the repository. Run the test suite with `python -m pytest tests/ -q` from the project root.

Important artifacts include:

- `data/real/processed/source_manifest.json` — source files, hashes, station mapping, and processing counts.
- `reports/results/real/experiment_manifest.json` — experiment configuration and provenance.
- `reports/results/real/split_report.json` — date boundaries and partition counts.
- `reports/results/real/evaluation_metrics.json` — metrics for all model/system rows.
- `reports/results/real/statistical_evaluation.json` — paired bootstrap estimates and intervals.
- `reports/audit/feature_leakage_audit.csv` and `reports/results/real/leakage_audit.json` — feature and timestamp audits.
- `reports/audit/test_report.md` — test verification record.

## 8. Limitations and future work

The evidence covers one quarter of 2024 and six U.S. origin airports, with the final test limited to March 18–31. It does not establish performance across other seasons, years, carriers, or airports. Complete-weather filtering leaves 13 of 313,597 selected flights unmatched, and results apply to the matched cohort; even a small missing share can differ systematically. Historical observations are not archived forecasts, so this experiment does not prove operational value from forecast inputs. The selected probabilities are uncalibrated. There is no live data integration, cloud hosting, monitoring, rollback automation, or production deployment.

Future work should evaluate additional years, seasons, airports, and carriers; use archived forecasts available at the prediction time; test on an independent later period; continue examining weather-availability selection; and assess calibration on a later validation period. Operational deployment would require separate reliability, latency, monitoring, and governance work.

## 9. Conclusion

This project delivers a real-data flight-delay research pipeline, a point-in-time NOAA weather integration, a shared-cohort chronological comparison, model and missing-data audits, a local Streamlit interface, and reproducibility artifacts. On the held-out March period, weather-enhanced XGBoost improves F1 and ranking metrics while reducing recall relative to flight-only XGBoost. The paired results support a measured conclusion for the observed Q1 2024 cohort, not a claim that weather will improve predictions for all flights or in live operations. Broader external and temporal validation remains necessary.

## References

1. Bureau of Transportation Statistics, *On-Time Reporting Carrier On-Time Performance*. https://transtats.bts.gov/PREZIP/
2. NOAA National Centers for Environmental Information, *Integrated Surface Database / Global Hourly*. https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database
3. NOAA NCEI, *Integrated Surface Database Format Documentation*. https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf
4. Government data terms and public-domain reference: USA.gov, *Copyright and the U.S. Government*. https://www.usa.gov/government-works

Current byte-level provenance finding: the merged CSV uses LF line endings and has SHA-256 ef8458cb1f1cd6b6b2c1d39078085c3191a6e5efd44695abb80a74922b399047. Replacing LF with CRLF in memory produces the recorded hash 46e3245726177ea4482dfe5de8f155d4f98d7f43149523d6e32549e3472f43d6. All raw source hashes match. The dataset and historical manifest were preserved; exact byte-level verification remains qualified by this newline difference.

## Implementation modules and classifier roles

| Module | Responsibility |
|---|---|
| src/real_data/acquire.py | BTS/NOAA parsing, station/timezone mapping and temporal matching |
| src/real_data/train.py | Fold-local preprocessing/SMOTENC, five classifiers, temporal splits and selection |
| src/prediction/predict.py | Saved pipeline loading, input validation and threshold-based inference |
| app/app.py | Manual input, explicit model source selection, results and summary export |
| tests/ | Data, leakage, artifact, prediction and Streamlit regression checks |

Logistic Regression is the linear classification baseline. Random Forest combines decision trees to model nonlinear relationships. XGBoost and LightGBM are gradient-boosted tree classifiers. Temporal stacking combines predictions from earlier-prefix base learners with a logistic-regression meta-model. All five are evaluated for both feature systems; their measured results are reported above.

The application now defaults to the real artifact and the verified ON TIME demonstration. Legacy synthetic use requires explicit selection. Scheduled arrival hour is supplied by the user in destination-local time, rather than inferred from duration. The example is a model demonstration, not a verified airline timetable.
