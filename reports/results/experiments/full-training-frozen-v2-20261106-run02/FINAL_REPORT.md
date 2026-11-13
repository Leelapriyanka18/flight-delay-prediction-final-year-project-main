# Corrected training protocol: final report

Experiment: `full-training-frozen-v2-20261106T130244181300Z`.

## 1. Files modified

- `src/real_data/protocol_v2.py`: fail-closed temporal checks, complete estimator parameters, automatic source snapshots and historical inventories.
- `src/real_data/verify_protocol_v2.py`: independently verify the historical inventory.
- `tests/test_protocol_v2.py`: missing-time and inventory coverage tests; actual weather-column coverage for every model family.
- `tests/test_protocol_v2_artifacts.py`: support an explicit experiment directory through `FLIGHT_EXPERIMENT_DIR`.
- `reports/PROTOCOL_V2.md`: protocol, commands, evidence and limitations.
- This versioned directory: ten artifacts, twenty prediction CSVs, model comparison, manifests, provenance, source snapshots, test evidence, hashes and this report.

Existing v2 support in the training entry point and predictor was reviewed and exercised. No frontend changes were made. This workspace has no Git metadata, so this is an edit inventory, not a Git diff.

## 2. Training protocol

All five families in both configurations use training-only randomized search (up to 20,000 deterministic sampled rows, two configurations, average-precision scoring, seed 42, no search refit). Clone the winning settings, fit on every eligible training row, serialize and reload that exact fitted state, predict validation, and choose the validation-F1 threshold. No fitting follows threshold selection. Model-family selection uses validation F1, then lower validation Brier score, then family name. Both winners were persisted before any test predictions or metrics.

Thresholds retain the historical 0.10–0.90 grid. Classification uses probability >= threshold; ties favor the threshold closest to 0.50, then the larger threshold. All ten exact fitted payloads were exported. Fitted-state identity is SHA-256 of the immutable joblib pipeline payload, distinct from the enclosing artifact hash.

## 3. Temporal validation

**Actual label reporting timestamps are unavailable.** Availability is explicitly assumed at scheduled departure +24 hours, equivalent to prediction timestamp +25 hours. This is not an observed timestamp or a verified latency bound. Temporal conclusions are conditional on this policy.

The nominal historical chronological split and entire cohort are retained. Whole local flight dates are purged from fit-side partitions until maximum assumed label availability is strictly earlier than the minimum evaluation prediction timestamp. This applies to train/validation, validation/test, search CV and stacking folds. Equal timestamps and flight dates cannot cross fit/evaluation boundaries. Missing temporal fields fail closed.

| Partition | Start flight date | End flight date | Eligible rows |
|---|---|---|---:|
| training | 2024-01-01 | 2024-03-01 | 204,776 |
| validation | 2024-03-04 | 2024-03-15 | 43,407 |
| test | 2024-03-18 | 2024-03-31 | 51,468 |

Training exclusions: 6,868 rows on 2024-03-02, 2024-03-03. Validation exclusions: 7,065 rows on 2024-03-16, 2024-03-17. All excluded IDs remain recorded in partition_membership.csv; test membership is unchanged.

## 4. Tests

The initial protocol/integrity run passed 51 tests. After the added checks and weather-column coverage, the focused suite and regression suite produced the evidence below. Counts overlap the initial run and should not be summed with it.

| Saved suite | Tests | Failures | Errors | Skipped |
|---|---:|---:|---:|---:|
| protocol_v2_tests.xml | 29 | 0 | 0 | 0 |
| protocol_v2_regression_tests.xml | 86 | 0 | 0 | 0 |
| artifact_tests.xml | 5 | 0 | 0 | 0 |

Coverage includes full-training fit before validation prediction; no later refit; frozen fitted identity; exact export/reload probabilities; threshold equality and ties; test-score reversal cannot alter selection; embargo, date and timestamp isolation; all five real estimator families; both feature configurations; missing-time rejection; source snapshots; selected-artifact inference; and historical preservation. The optimized, read-only quality gate reproduced all ten artifacts, saved probabilities and metrics, checked raw-source/dataset hashes, and verified validation-only selection.

The first test invocation used an environment missing joblib; another used an inaccessible default temporary directory. Successful runs used the populated .venv environment and workspace-local temporary directories. These setup failures are not counted as passing tests.

## 5–7. Model comparison, thresholds and new test metrics

All family winners below were selected using validation evidence only. The test set was previously inspected historically and is not independent external validation.

| Features | Family | Selected | Threshold | Validation F1 | Test accuracy | Test precision | Test recall | Test F1 | ROC AUC | PR AUC | Brier |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| flight_only | Logistic Regression | False | 0.490000 | 0.409838 | 0.663422 | 0.332298 | 0.531441 | 0.408913 | 0.660784 | 0.348226 | 0.212946 |
| flight_only | Random Forest | False | 0.420000 | 0.414915 | 0.629692 | 0.315300 | 0.589268 | 0.410795 | 0.659779 | 0.349078 | 0.197539 |
| flight_only | XGBoost | False | 0.170000 | 0.416766 | 0.550595 | 0.289289 | 0.721774 | 0.413034 | 0.666672 | 0.358471 | 0.161040 |
| flight_only | LightGBM | True | 0.200000 | 0.423236 | 0.628313 | 0.322213 | 0.631308 | 0.426662 | 0.678443 | 0.371013 | 0.158816 |
| flight_only | Stacking Ensemble | False | 0.240000 | 0.413626 | 0.685338 | 0.349468 | 0.506519 | 0.413586 | 0.669313 | 0.361118 | 0.160711 |
| flight_plus_weather | Logistic Regression | False | 0.360000 | 0.409387 | 0.574532 | 0.298295 | 0.696674 | 0.417730 | 0.667767 | 0.359980 | 0.188658 |
| flight_plus_weather | Random Forest | False | 0.390000 | 0.422188 | 0.591960 | 0.308814 | 0.696674 | 0.427937 | 0.679257 | 0.362287 | 0.189703 |
| flight_plus_weather | XGBoost | False | 0.280000 | 0.419080 | 0.651181 | 0.327460 | 0.562040 | 0.413818 | 0.663940 | 0.347066 | 0.163004 |
| flight_plus_weather | LightGBM | True | 0.230000 | 0.435536 | 0.654951 | 0.339043 | 0.605676 | 0.434733 | 0.685349 | 0.378184 | 0.158081 |
| flight_plus_weather | Stacking Ensemble | False | 0.200000 | 0.420586 | 0.640864 | 0.327544 | 0.607184 | 0.425535 | 0.677652 | 0.368411 | 0.159405 |
| flight_only | Majority-Class Baseline | False | 0.500000 | 0.000000 | 0.780932 | 0.000000 | 0.000000 | 0.000000 | 0.500000 | 0.219068 | 0.171439 |

The weather-selected model has higher observed test F1 here. This run does not establish a statistically significant improvement, a causal weather benefit, or improvement over the historical methodology: the embargo also changes eligible training/validation records. No test-score-based model selection was performed.

## 8. Artifact hashes

Dataset SHA-256: `ef8458cb1f1cd6b6b2c1d39078085c3191a6e5efd44695abb80a74922b399047`.

| Model artifact | SHA-256 |
|---|---|
| flight_only_logistic_regression.joblib | `e25adc89dbfe519a9ccf7c79bf4b4b5d9e5ec6cccd58b4075d87b49bdb684eea` |
| flight_only_random_forest.joblib | `108ebaf876c046d3f35097ea6816092eefa5395a4bcec6cd57ba3b179628fc6e` |
| flight_only_xgboost.joblib | `aaccc0ea8a32c373a4a725c786d521377d3aecb7ffe75e17630a7908d5c0555f` |
| flight_only_lightgbm.joblib | `989faa97b7fda7a1129353c6da8a9f5db231763c3fcbf467d7b01fd004fb5621` |
| flight_only_stacking_ensemble.joblib | `cb7a825b180434ba3f85521bb2a39290d25ba5101b9f67d214aba05e41da2103` |
| flight_plus_weather_logistic_regression.joblib | `769b49168e617a8291ae923ff1da1a26da594c11234322e96a4b8ce93161fac9` |
| flight_plus_weather_random_forest.joblib | `af134626b2933b282581c0a2f7a673acf433e301c3c25ac7c348250f9b43cd83` |
| flight_plus_weather_xgboost.joblib | `f3f5ba60f0a5cfda2bfc652129fc4070e35a61806c6accf1205ab933a6f074c2` |
| flight_plus_weather_lightgbm.joblib | `4bf58422cedc9c5e613431b3b891f1fe764ba42bc5bb582de66a79bfbc1e092b` |
| flight_plus_weather_stacking_ensemble.joblib | `c6bd15935edb84bd1f270177de652f74c99b182e5082cabfdf400b25f86e2fb1` |

Selected fitted-payload identities:

- flight_only: `d29224e311a4663262e56bea85814743b2313e2ddf77241c486b240d5b76cf5c`.
- flight_plus_weather: `aa92e6fde23a021cb465de9f681c7451ae285925c6cc4155e752b1b068f631fb`.

Each artifact contains experiment/protocol IDs, family/configuration, dates and row counts, training/validation provenance, selected threshold and optimization metric, tuned and complete pipeline parameters, dataset hash, fitted identity, search-fold provenance and the declared availability policy. SHA256SUMS.txt covers the generated experiment files.

## 9. Historical preservation

All 62 inventoried historical files have identical before/after SHA-256 values. The acceptance verifier independently checked the current files against both inventories. Coverage includes all files under models/, reports/results/real/ and reports/results/final/, including historical models, manifests, test predictions, metrics and the unmodified dataset integrity contract. The dataset and raw source hashes were also verified. Neither historical outputs nor the earlier incomplete experiment directory were overwritten.

## 10. Remaining limitations

- Label availability is an explicit assumption; observed reporting latency is still required for operational temporal validation.
- The Q1 2024 six-origin cohort and historically inspected test set limit generalization; later-time independent evaluation is needed.
- Search remains limited to 20,000 training rows and two sampled configurations per family; probabilities are not claimed calibrated.
- Existing fold-local SMOTENC was retained. Test fixtures were never added to the real cohort or source data.
- The run gives no within-fit progress or recoverable per-candidate checkpoints; completed candidates are held until final export. This caused poor observability during the long Random Forest fit. Machine memory pressure and paging were observed.
- Passing protocol and artifact tests does not establish production readiness. The application continues to use its historical default artifact; explicit deployment was not performed.
