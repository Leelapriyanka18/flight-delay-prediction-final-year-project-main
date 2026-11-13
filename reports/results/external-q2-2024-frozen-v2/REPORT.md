# Independent April-June 2024 generalization assessment

Frozen experiment: `full-training-frozen-v2-20261106T130244181300Z`. Both selected LightGBM models used their saved thresholds with no fitting, calibration or threshold selection on Q2.

Cohort: 347,036 matched flights, 2024-04-01 through 2024-06-30. Complete weather coverage: 99.9338%. Both models use exactly the same matched cohort.

| System | Threshold | Accuracy | Precision | Recall | F1 | Specificity | ROC-AUC | PR-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| flight_only | 0.20 | 0.6078 | 0.3465 | 0.5839 | 0.6161 | 0.4349 | 0.6375 | 0.3653 | 0.1862 |
| flight_plus_weather | 0.23 | 0.6430 | 0.3726 | 0.5575 | 0.6728 | 0.4466 | 0.6552 | 0.3764 | 0.1829 |

## Changes from the March test

- flight_only: F1 change +0.0082; recall change -0.0474; ROC-AUC change -0.0409; Brier change +0.0273 (lower Brier is better).
- flight_plus_weather: F1 change +0.0119; recall change -0.0482; ROC-AUC change -0.0302; Brier change +0.0249 (lower Brier is better).

## Coverage, shift and interpretation

Delay prevalence: Q2 25.85%, eligible Q1 training 20.01%. See numeric_distribution_shift.csv for calendar/weather/schedule shifts, unseen_categories.json for unseen carrier/destination values and their frequencies, weather_coverage.csv for monthly/airport/class coverage, and monthly_airport_metrics.csv for stratified results.

Unseen categories use the frozen encoder unknown-category policy; no categories are learned from Q2. Month/season values outside the original training range are explicitly recorded.

This is a later-period evaluation independent of model fitting and threshold selection, not evidence of year-round or operational performance. Public historical observations do not establish actual publication-time availability. Complete-case weather matching selects a cohort. Group results require at least 100 flights and 20 examples of each class; smaller groups are marked insufficient. No significance claim is made: date/airport dependence, seasonal shift and changing prevalence limit inference. Probabilities remain uncalibrated. Do not tune thresholds or refit models using this evaluation while calling it an untouched holdout.

![Confusion matrices](external_confusion_matrices.png)

![March comparison](march_vs_external.png)

## Reproduce

`python -B -m src.real_data.later_period --evaluate-data data/real/q2_2024 --out-dir <new-output-directory>`

All source hashes, frozen identities, software versions and cohort policies are in evaluation_manifest.json. The original corrected experiment was verified unchanged.
