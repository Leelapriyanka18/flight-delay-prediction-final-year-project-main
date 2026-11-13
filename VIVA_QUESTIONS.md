ARCHIVED ACADEMIC NARRATIVE ? CURRENT RESULTS NOTICE (13 November 2026)
This document preserves earlier project material and may describe historical XGBoost results or older verification. The current selected models are corrected-v2 LightGBM (flight-only threshold 0.20; weather threshold 0.23). Use README.md and the linked corrected-v2, final Q2 and calibration reports for current results and limitations. Independent Q2 evaluation is completed; Docker and GitHub publication remain unverified.

# Viva Questions and Answers

Step 3 audit update (2026-10-11): PARTIAL. The current sandbox test run passed 86 tests, with 0 failures and 0 skips. One PytestCacheWarning concerns permission to write the existing pytest cache; it is not a model warning. Streamlit AppTest verified startup, both prediction outcomes, results, methodology, About, summary download, explicit legacy selection, and model-loading errors. Threshold remains 0.21. Earlier 40-test results and unavailable-Python statements below describe the archived 2026-10-03 review. Git metadata is absent and Docker is unavailable.

### 1. What is the project question?
It tests whether adding historical airport weather observations to scheduled flight data improves prediction of departures delayed at least 15 minutes.

### 2. Which flight data did you use?
BTS On-Time Reporting Carrier records for Jan–Mar 2024, restricted to flights departing ATL, ORD, DFW, JFK, LAX, and SFO. The acquisition manifest identifies monthly archives and SHA-256 hashes.

### 3. What is the weather source?
NOAA NCEI Integrated Surface Database / Global Hourly. NOAA station identifiers are matched to airport ICAO codes through NOAA's station-history file.

### 4. What is the dataset size?
313,597 selected BTS rows before weather filtering; 20,673 processed NOAA observations, 19,992 with all four weather variables at once; 313,584 flights with a complete point-in-time weather match. The shared model target has 65,269 delayed and 248,315 on-time flights.

### 5. How is the target created?
`is_delayed = 1` for BTS `DepDelay >= 15` minutes, otherwise `0`. Rows with missing departure delay are excluded. `DepDelay` is not a predictor.

### 6. How do you avoid future weather leakage?
For each flight, prediction time is scheduled departure minus 60 minutes, converted from the origin airport's local timezone to UTC. I select the latest same-station observation with `weather_timestamp <= prediction_timestamp`; observations older than six hours are excluded. The automated audit found zero future matches.

### 7. How is humidity sourced?
The NOAA RH1 field in these records is a 24-hour summary, so it is excluded from hourly matching. Relative humidity is calculated from temperature and dew point reported at the same timestamp.

### 8. Why do both experiments use the weather matched cohort?
The scientific comparison should change the feature set while holding records and partitions fixed. Flights with no complete point-in-time weather match are excluded from both systems; 313,584 of 313,597 selected BTS rows match (99.996%).

### 9. What are the chronological partitions?
Train: Jan 1–Mar 3, 2024 (211,644); validation: Mar 4–17 (50,472); test: Mar 18–31 (51,468). Dates do not cross partitions.

### 10. Which models were evaluated?
Logistic Regression, Random Forest, XGBoost, LightGBM, and a Stacking Ensemble, each on flight-only and flight + weather features.

### 11. How is class imbalance handled?
SMOTENC is used inside imbalanced-learn model pipelines. It runs only when fitting training folds. Categorical columns are represented categorically during resampling and one-hot encoded afterward. Validation and test are never resampled.

### 12. How is Stacking kept chronological?
Base learners train on earlier prefixes and generate predictions for later rows. The meta logistic-regression learner is trained only on those out-of-time predictions. Each base pipeline applies SMOTENC only to its earlier prefix.

### 13. How were hyperparameters selected?
A small reproducible RandomizedSearchCV evaluates a deterministic chronological subset of up to 20,000 training rows using two expanding TimeSeriesSplit folds. Selected configurations are refit on all training plus validation records.

### 14. How was the decision threshold selected?
Each model's threshold maximizes validation F1 over 0.10–0.90 in 0.01 steps, with ties preferring values near 0.50. It is frozen before test evaluation. Selected XGBoost thresholds are 0.23 baseline and 0.21 weather model.

### 15. Was the final test set used during tuning?
No. The March 18–31 test period is used only to produce final held-out metrics.

### 16. What did the selected models achieve?
Flight-only XGBoost: accuracy .4013, precision .2517, recall .8781, F1 .3912, ROC-AUC .6434, PR-AUC .3225. Flight + weather XGBoost: accuracy .5212, precision .2870, recall .7989, F1 .4223, ROC-AUC .6900, PR-AUC .3770.

### 17. Did weather improve performance?
On this test period weather XGBoost improves several metrics, while recall decreases. This result needs independent later-period validation before generalization claims.

### 18. Were probabilities calibrated?
No calibration method was applied. Brier scores and validation calibration curves are reported. App probabilities are labelled uncalibrated, not confidence scores.

### 19. What does the Streamlit app use?
It defaults to the saved real weather-enhanced pipeline. Users enter weather manually; historical data are not automatically looked up, and there is no live API connection. A missing or unreadable real model produces an error. The legacy synthetic demo requires explicit selection.

### 20. What are the main limitations?
Only one quarter and six origin airports; complete weather matches 313,584 of 313,597 selected flights (99.996%); actual observations are not forecasts available operationally; and there is no independent later-season evaluation. More years, forecast data, broader airports, and coverage-bias analysis are needed.

### 21. Why use XGBoost when LightGBM has higher test F1?
XGBoost had the highest validation F1 (0.4363 versus LightGBM's 0.4354). LightGBM's test F1 is higher (0.4399 versus 0.4223), but choosing a replacement from final test scores would use the holdout for model selection.
