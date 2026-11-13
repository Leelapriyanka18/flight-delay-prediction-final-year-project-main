# Corrected LightGBM threshold and calibration research

Experiment: `full-training-frozen-v2-20261106T130244181300Z`. No model, application threshold or production probabilities changed.

## Method

All inputs were checked against saved SHA-256 evidence. Only validation labels chose thresholds. The original 0.10-0.90 grid and deterministic tie policy reproduce the saved F1 thresholds. Additional research policies maximize validation F0.5 or validation F1 subject to FPR <= 0.10 on a 0-1 grid. These are illustrative policies, not airline cost requirements. The analysis plan was persisted before reading test predictions.

Sigmoid-logit and isotonic calibrators fit only the first five validation dates. The last five dates form a chronological calibration check; boundary dates are purged using the original assumed label latency. Calibration-check Brier selects among raw and both transforms before test access. No calibrator is refitted on the full validation set. All three fixed methods are reported on test, without test-based reselection.

## flight_only

Calibration fit: {'rows': 17978, 'delayed': 3762, 'first_date': '2024-03-04', 'last_date': '2024-03-08', 'flight_ids_sha256': 'a1d2cbac5f3501de7733414d700c678d1b2ccb6f70b68412188ed1ac5c1ab2ed'}. Check: {'rows': 18505, 'delayed': 3957, 'first_date': '2024-03-11', 'last_date': '2024-03-15', 'flight_ids_sha256': '45e2937a8757eed7d3288cdd6b7c5cc3963270a69f38ce9b2707cb1487a135ea'}. Excluded boundary rows: 6924.

| Split / policy | Threshold | Precision | Recall | F1 | Specificity | FPR | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| validation / saved_validation_f1 | 0.20 | 0.3213 | 0.6198 | 0.4232 | 0.6284 | 0.3716 | 21244 | 12565 | 3649 | 5949 |
| validation / validation_f0_5 | 0.27 | 0.3791 | 0.3840 | 0.3815 | 0.8214 | 0.1786 | 27771 | 6038 | 5912 | 3686 |
| validation / validation_f1_with_fpr_at_most_0_10 | 0.34 | 0.4250 | 0.2342 | 0.3020 | 0.9100 | 0.0900 | 30767 | 3042 | 7350 | 2248 |
| test / saved_validation_f1 | 0.20 | 0.3222 | 0.6313 | 0.4267 | 0.6275 | 0.3725 | 25220 | 14973 | 4157 | 7118 |
| test / validation_f0_5 | 0.27 | 0.3792 | 0.4383 | 0.4066 | 0.7987 | 0.2013 | 32104 | 8089 | 6333 | 4942 |
| test / validation_f1_with_fpr_at_most_0_10 | 0.34 | 0.4269 | 0.2725 | 0.3327 | 0.8974 | 0.1026 | 36068 | 4125 | 8202 | 3073 |

At the saved threshold, 67.8% of delay alerts are false; 36.9% of actual delays are missed.
- validation_f0_5: false alerts change by -6884; missed delays change by +2176. The validation FPR constraint is not guaranteed on test.
- validation_f1_with_fpr_at_most_0_10: false alerts change by -10848; missed delays change by +4045. The validation FPR constraint is not guaranteed on test.

| Split | Method | Brier (lower is better) | ECE (10 bins) | Rows |
|---|---|---:|---:|---:|
| full_validation_raw | raw | 0.162118 | 0.022463 | 43407 |
| calibration_check | raw | 0.158651 | 0.018287 | 18505 |
| calibration_check | sigmoid_logit | 0.158508 | 0.008967 | 18505 |
| calibration_check | isotonic | 0.159027 | 0.014990 | 18505 |
| test | raw | 0.158816 | 0.010437 | 51468 |
| test | sigmoid_logit | 0.158849 | 0.008952 | 51468 |
| test | isotonic | 0.159578 | 0.006602 | 51468 |

Pre-test calibration choice: **sigmoid_logit**. Test Brier change relative to raw: +0.000033. The chosen method does not improve observed test Brier.

![Validation threshold curves](flight_only_validation_thresholds.png)

![Reliability diagrams](flight_only_reliability.png)

## flight_plus_weather

Calibration fit: {'rows': 17978, 'delayed': 3762, 'first_date': '2024-03-04', 'last_date': '2024-03-08', 'flight_ids_sha256': 'a1d2cbac5f3501de7733414d700c678d1b2ccb6f70b68412188ed1ac5c1ab2ed'}. Check: {'rows': 18505, 'delayed': 3957, 'first_date': '2024-03-11', 'last_date': '2024-03-15', 'flight_ids_sha256': '45e2937a8757eed7d3288cdd6b7c5cc3963270a69f38ce9b2707cb1487a135ea'}. Excluded boundary rows: 6924.

| Split / policy | Threshold | Precision | Recall | F1 | Specificity | FPR | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| validation / saved_validation_f1 | 0.23 | 0.3256 | 0.6576 | 0.4355 | 0.6133 | 0.3867 | 20734 | 13075 | 3286 | 6312 |
| validation / validation_f0_5 | 0.32 | 0.3774 | 0.4181 | 0.3967 | 0.8042 | 0.1958 | 27188 | 6621 | 5585 | 4013 |
| validation / validation_f1_with_fpr_at_most_0_10 | 0.39 | 0.4061 | 0.2263 | 0.2906 | 0.9060 | 0.0940 | 30632 | 3177 | 7426 | 2172 |
| test / saved_validation_f1 | 0.23 | 0.3390 | 0.6057 | 0.4347 | 0.6688 | 0.3312 | 26880 | 13313 | 4446 | 6829 |
| test / validation_f0_5 | 0.32 | 0.4050 | 0.3941 | 0.3995 | 0.8376 | 0.1624 | 33664 | 6529 | 6831 | 4444 |
| test / validation_f1_with_fpr_at_most_0_10 | 0.39 | 0.4410 | 0.2503 | 0.3193 | 0.9110 | 0.0890 | 36616 | 3577 | 8453 | 2822 |

At the saved threshold, 66.1% of delay alerts are false; 39.4% of actual delays are missed.
- validation_f0_5: false alerts change by -6784; missed delays change by +2385. The validation FPR constraint is not guaranteed on test.
- validation_f1_with_fpr_at_most_0_10: false alerts change by -9736; missed delays change by +4007. The validation FPR constraint is not guaranteed on test.

| Split | Method | Brier (lower is better) | ECE (10 bins) | Rows |
|---|---|---:|---:|---:|
| full_validation_raw | raw | 0.161247 | 0.022727 | 43407 |
| calibration_check | raw | 0.155154 | 0.027781 | 18505 |
| calibration_check | sigmoid_logit | 0.156639 | 0.031106 | 18505 |
| calibration_check | isotonic | 0.157017 | 0.031780 | 18505 |
| test | raw | 0.158081 | 0.013392 | 51468 |
| test | sigmoid_logit | 0.159207 | 0.032323 | 51468 |
| test | isotonic | 0.159452 | 0.034830 | 51468 |

Pre-test calibration choice: **raw**. Test Brier change relative to raw: +0.000000. The chosen method does not improve observed test Brier.

![Validation threshold curves](flight_plus_weather_validation_thresholds.png)

![Reliability diagrams](flight_plus_weather_reliability.png)


## Limits and interpretation

- Calibration fit/check dates were already used in the original model-family/threshold selection. They are disjoint for calibrator fitting/checking, but are not a pristine independent model-selection holdout; selection optimism remains.
- Only five local flight dates per calibration subset, one quarter and six airports are represented. Large row counts do not remove date/airport correlation or seasonal shift. Sparse high-probability bins are unstable; bin counts are exported.
- The retained test was inspected historically. This is descriptive research, not new independent external validation. No significance claim or confidence interval is made.
- Brier combines calibration and probability resolution; ECE depends on binning. A lower Brier alone does not prove universal reliability. Reliability diagrams are descriptive; calibrated outputs are not guaranteed probabilities.
- Publication/label availability is an assumption from v2, not measured operational latency.
- Calibrating probabilities changes their scale; raw-model thresholds must not be reused blindly. This analysis evaluates calibration reliability only and proposes no calibrated deployment threshold.
- Models and production outputs remain unchanged. A deployment change requires separate evaluation on a later untouched period.

## Reproduce

`python -B -m src.evaluation.threshold_calibration --out-dir <new-research-directory>`

See frozen_analysis_plan.json for pre-test choices, analysis_manifest.json for hashes/configuration, operating_points.csv for confusion counts, calibration_scores.csv and reliability_bins.csv for calibration evidence.
