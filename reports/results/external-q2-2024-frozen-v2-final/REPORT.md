# Independent April-June 2024 generalization assessment

Frozen experiment: `full-training-frozen-v2-20261106T130244181300Z`. Both selected LightGBM models used their saved thresholds with no fitting, calibration or threshold selection on Q2.

Cohort: 347,036 matched flights, 2024-04-01 through 2024-06-30. Complete weather coverage: 99.9338%. Both models use exactly the same matched cohort.

| System | Threshold | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | PR-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| flight_only | 0.20 | 0.6078 | 0.3465 | 0.5839 | 0.6161 | 0.4349 | 0.6375 | 0.3653 | 0.1862 |
| flight_plus_weather | 0.23 | 0.6430 | 0.3726 | 0.5575 | 0.6728 | 0.4466 | 0.6552 | 0.3764 | 0.1829 |

## Changes from the March test

- flight_only: F1 change +0.0082; recall change -0.0474; ROC-AUC change -0.0409; Brier change +0.0273 (lower Brier is better).
- flight_plus_weather: F1 change +0.0119; recall change -0.0482; ROC-AUC change -0.0302; Brier change +0.0249 (lower Brier is better).

Both models have higher Q2 F1 but lower recall/ROC-AUC and worse Brier score than March. This is mixed temporal generalization, not uniform improvement. Changing class prevalence affects precision and F1. The weather model retains higher Q2 F1/ROC-AUC and lower Brier than flight-only, with lower recall at the frozen thresholds. Cross-period differences compare different flights and are descriptive, not paired significance tests.

## External confusion counts

| System | TN | FP | FN | TP | Total |
|---|---:|---:|---:|---:|---:|
| flight_only | 158551 | 98786 | 37325 | 52374 | 347036 |
| flight_plus_weather | 173129 | 84208 | 39695 | 50004 | 347036 |

## Monthly and airport performance

| Group | System | Rows | Precision | Recall | F1 | ROC-AUC | Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| 2024-04 | flight_only | 112342 | 0.2964 | 0.5755 | 0.3912 | 0.6441 | 0.1590 |
| 2024-05 | flight_only | 117515 | 0.3824 | 0.5824 | 0.4617 | 0.6362 | 0.2039 |
| 2024-06 | flight_only | 117179 | 0.3547 | 0.5917 | 0.4435 | 0.6295 | 0.1945 |
| ATL | flight_only | 87301 | 0.3063 | 0.4066 | 0.3494 | 0.6219 | 0.1633 |
| DFW | flight_only | 77007 | 0.4353 | 0.6396 | 0.5180 | 0.6335 | 0.2311 |
| JFK | flight_only | 30466 | 0.3222 | 0.5928 | 0.4175 | 0.6609 | 0.1630 |
| LAX | flight_only | 48761 | 0.2696 | 0.6920 | 0.3881 | 0.6481 | 0.1575 |
| ORD | flight_only | 71888 | 0.3599 | 0.4629 | 0.4050 | 0.6306 | 0.1926 |
| SFO | flight_only | 31613 | 0.3268 | 0.9222 | 0.4826 | 0.6703 | 0.1917 |
| 2024-04 | flight_plus_weather | 112342 | 0.3125 | 0.6092 | 0.4131 | 0.6709 | 0.1567 |
| 2024-05 | flight_plus_weather | 117515 | 0.4209 | 0.5512 | 0.4773 | 0.6630 | 0.1982 |
| 2024-06 | flight_plus_weather | 117179 | 0.3868 | 0.5256 | 0.4456 | 0.6434 | 0.1928 |
| ATL | flight_plus_weather | 87301 | 0.3723 | 0.3380 | 0.3543 | 0.6522 | 0.1608 |
| DFW | flight_plus_weather | 77007 | 0.4530 | 0.6298 | 0.5270 | 0.6496 | 0.2235 |
| JFK | flight_plus_weather | 30466 | 0.3290 | 0.5948 | 0.4236 | 0.6780 | 0.1600 |
| LAX | flight_plus_weather | 48761 | 0.2850 | 0.6321 | 0.3929 | 0.6502 | 0.1590 |
| ORD | flight_plus_weather | 71888 | 0.4039 | 0.4520 | 0.4266 | 0.6643 | 0.1857 |
| SFO | flight_plus_weather | 31613 | 0.3271 | 0.9194 | 0.4825 | 0.6633 | 0.1981 |

## Coverage, shift and interpretation

Delay prevalence: Q2 25.85%, eligible Q1 training 20.01%. See numeric_distribution_shift.csv for calendar/weather/schedule shifts, unseen_categories.json for unseen carrier/destination values and their frequencies, weather_coverage.csv for monthly/airport/class coverage, and monthly_airport_metrics.csv for stratified results.

Unseen categories use the frozen encoder unknown-category policy; no categories are learned from Q2. Month/season values outside the original training range are explicitly recorded.

- Unseen destination_airport: 627 rows (0.181%); values: ACK, FAI, GTF, HHH, HYA, ISP, JLN, MHT, MVY, RFD, SGU, SLN.
- month: training mean 1.52, Q2 mean 5.01; 100.00% of Q2 values fall outside the training range.
- season: training mean 1.02, Q2 mean 2.34; 33.77% of Q2 values fall outside the training range.
- temperature_c: training mean 8.49, Q2 mean 20.83; 3.09% of Q2 values fall outside the training range.

Weather-unmatched flights: 230. 2024-04: 99.796% coverage; 2024-05: 100.000% coverage; 2024-06: 100.000% coverage.

This is a later-period evaluation independent of model fitting and threshold selection, not evidence of year-round or operational performance. Public historical observations do not establish actual publication-time availability. Complete-case weather matching selects a cohort. Group results require at least 100 flights and 20 examples of each class; smaller groups are marked insufficient. No significance claim is made: date/airport dependence, seasonal shift and changing prevalence limit inference. Probabilities remain uncalibrated. Do not tune thresholds or refit models using this evaluation while calling it an untouched holdout.

![Confusion matrices](external_confusion_matrices.png)

![March comparison](march_vs_external.png)

![Monthly performance](monthly_performance.png)

## Reproduce

`python -B -m src.real_data.later_period --evaluate-data data/real/q2_2024 --out-dir <new-output-directory>`

All source hashes, frozen identities, software versions and cohort policies are in evaluation_manifest.json. The original corrected experiment was verified unchanged.
