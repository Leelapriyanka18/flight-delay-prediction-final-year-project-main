# Corrected threshold-selection and model-refit report

Report date: 6 November 2026 (Asia/Calcutta).  
Experiment: `full-training-frozen-v2-20261106T124446974100Z`.  
Protocol: `full-training-frozen-v2`.  
Training/export completed: 2026-11-06T19:33:37.928003+05:30 (India time).

## Outcome

All ten real-data candidate fits completed, all ten frozen models were exported, and every export reproduced its validation probabilities exactly after reload. The final full suite passed **144 tests, zero failures and zero skips, in 260.88 seconds**. The read-only acceptance gate passed for all ten artifacts. Optimized-Python gate tests passed and confirmed unchanged file hashes and exact Python-integer modification timestamps during verification.

LightGBM was selected for both feature configurations using validation evidence only. Flight-only threshold: **0.20**. Flight-plus-weather threshold: **0.23**. The winners were persisted before test scoring. No candidate was refitted after threshold selection.

The original CSV, all three historical model artifacts, historical experiment evidence and dataset-integrity contract remain byte-for-byte unchanged. No frontend code was changed and no new model was activated in the app.

## 1. Files modified and added

Existing files modified:

- `src/real_data/train.py`: default training entry now routes to the versioned corrected protocol; explicit individual model output paths are rejected. Legacy helper/class definitions remain for historical artifact compatibility.
- `src/real_data/export_flight_only_artifact.py`: reads/verifies an already frozen companion artifact; independent refitting is removed.
- `src/prediction/predict.py`: supports verified frozen payloads and explicit threshold/protocol provenance while preserving historical artifact support.
- `src/real_data/quality_gate.py`: dispatches to a read-only versioned-experiment verifier through `--experiment-dir`.
- `tests/test_integration.py`: corrects a stale table selector to check the existing key/value input summary. Arrival-time/date assertions are retained; the frontend was not changed.
- `README.md`: distinguishes the corrected active entry point from historical experiment descriptions.

New source, tests and documentation:

- `src/real_data/protocol_v2.py`
- `src/real_data/verify_protocol_v2.py`
- `tests/test_protocol_v2.py`
- `tests/test_protocol_v2_artifacts.py`
- `docs/TRAINING_PROTOCOL_V2.md`

New experiment outputs include ten model artifacts, ten validation prediction CSVs, ten test prediction CSVs, full cohort partition membership, frozen selection, model comparison, protocol plan, experiment manifest, source snapshots, preservation evidence and this report. All reside in this separate experiment directory.

## 2. Corrected training workflow

For each of five families and two feature configurations:

1. Search hyperparameters using training data only: up to 20,000 deterministic evenly spaced rows, two sampled configurations, average-precision scoring, and two purged expanding temporal folds.
2. Disable search refitting; clone the winning configuration.
3. Fit that clone on every eligible row of the complete effective training partition.
4. Capture the fitted pipeline as an immutable joblib byte payload and reload that exact snapshot for validation.
5. Generate validation probabilities and select the threshold maximizing validation F1 on the existing approximately 0.10?0.90 grid in 0.01 steps. Ties prefer proximity to 0.50, then the higher threshold.
6. Select the family by validation F1, validation Brier as tie-break, then family name for deterministic final ties.
7. Persist the winners, evaluate frozen snapshots on the test partition, and export the same snapshots and thresholds. No subsequent fitting occurs.

Preprocessing and SMOTENC stay inside the estimator pipelines and see fit rows only. No separate synthetic demonstration dataset was introduced into real training. Validation/test records are not resampled. The stacking family retains Logistic Regression, bounded Random Forest and LightGBM bases with two chronological out-of-time meta-feature partitions.

## 3. Temporal validation and assumed label availability

Actual label publication/ingestion timestamps are absent. The policy **assumes label availability 24 hours after scheduled departure**, equivalently prediction timestamp plus 25 hours. These are explicitly assumed timestamps; they are not claimed to be observed reporting times.

At main boundaries, search folds and stacking folds, complete local flight dates are retained only when maximum assumed fit-label availability is strictly earlier than the minimum evaluation prediction timestamp. Prediction timestamps are strictly earlier, dates are disjoint, and equal timestamps never cross the boundary. Embargo selection depends on schedules and the declared policy, not observed delay outcomes.

| Partition | Nominal dates | Effective dates | Effective records |
| --- | --- | --- | ---: |
| Training | January 1?March 3 | January 1?March 1 | 204,776 |
| Validation | March 4?17 | March 4?15 | 43,407 |
| Test | March 18?31 | March 18?31, unchanged | 51,468 |

March 2?3 contributes 6,868 embargo-excluded training records. March 16?17 contributes 7,065 embargo-excluded validation records. All remain in the original dataset and are listed in partition membership. Effective sets plus exclusions cover all 313,584 source records. The test IDs, ordering and labels match the preserved historical paired test cohort.

Temporal claims are conditional on this research policy. Actual real-time label availability and publication-time weather availability remain unverified. No later-period data were acquired or invented.

## 4. Provenance and fitted identity

Each artifact records experiment/protocol IDs, model family and feature configuration, training/validation dates and counts, selected threshold and optimization metric, tuned hyperparameters (`best_params`), dataset SHA-256, ordered-row provenance and an immutable fitted-payload identity. Complete estimator configuration is also contained in the serialized pipeline state. The payload is the exact snapshot used to generate validation probabilities; its SHA-256 is distinct from the outer artifact file SHA-256.

Concurrent source edits added fail-closed timestamp checks and historical bookkeeping while training was running. The actual running source was preserved under `source_snapshot/`. An AST comparison confirmed that candidate construction, fitting, selection, stacking, fold construction, date purging and boundary checks are identical between that source and the current implementation. Additional guards/bookkeeping were tested separately. Historical baseline inventories were captured before implementation/training by the audit orchestrator and persisted transparently; their origin is recorded in the inventory evidence.

Selected fitted-payload identities:

| System | Fitted payload SHA-256 |
| --- | --- |
| flight_only | `d29224e311a4663262e56bea85814743b2313e2ddf77241c486b240d5b76cf5c` |
| flight_plus_weather | `aa92e6fde23a021cb465de9f681c7451ae285925c6cc4155e752b1b068f631fb` |

## 5. Tests and acceptance results

- Pre-training corrected protocol plus real-data tests: **39 passed in 35.63 seconds**.
- Current protocol-only tests, including later guards and inference without temporal metadata: **29 passed in 65.89 seconds**.
- Final complete suite: **144 passed in 260.88 seconds; zero failures/skips**. These are overlapping validation runs, not additive test counts.
- Normal new-experiment quality gate: **passed; ten artifacts verified**.
- Optimized-Python historical and new-experiment gate tests: **passed**.
- Read-only tests compare contents and exact Python integer modification timestamps before and after verification.
- New-artifact predictor tests verify both selected models against actual held-out rows.
- Export/reload tests cover all five model families and both feature configurations.
- Tests enforce full-training fit before validation prediction, no post-selection fitting, threshold boundaries, embargoes, grouped dates/equal timestamps, and test-score reversals that cannot change validation selection.

The earlier full regression run exposed three stale UI test selectors. The test was updated to the frontend's existing key/value table, targeted cases passed, and the final entire suite passed. No UI assertions were removed to hide an application error.

Runtime: Python 3.13.9; pytest 8.4.2 from the base installation. Model-library versions are recorded in the experiment manifest. The available packaged environment lacks pytest, so validation appended `C:/AnacondaInstall/Lib/site-packages` to the test process's path; model dependencies came from the existing project environment. No model dependency was installed or upgraded for this run.

## 6. All model comparisons and thresholds

Selection is by validation evidence. The table follows family/configuration order, not test ranking.

| System | Family | Selected | Threshold | Validation F1 | Test F1 | Test ROC-AUC | Test PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| flight_only | Logistic Regression | False | 0.49 | 0.4098 | 0.4089 | 0.6608 | 0.3482 |
| flight_only | Random Forest | False | 0.42 | 0.4149 | 0.4108 | 0.6598 | 0.3491 |
| flight_only | XGBoost | False | 0.17 | 0.4168 | 0.4130 | 0.6667 | 0.3585 |
| flight_only | LightGBM | True | 0.20 | 0.4232 | 0.4267 | 0.6784 | 0.3710 |
| flight_only | Stacking Ensemble | False | 0.24 | 0.4136 | 0.4136 | 0.6693 | 0.3611 |
| flight_plus_weather | Logistic Regression | False | 0.36 | 0.4094 | 0.4177 | 0.6678 | 0.3600 |
| flight_plus_weather | Random Forest | False | 0.39 | 0.4222 | 0.4279 | 0.6793 | 0.3623 |
| flight_plus_weather | XGBoost | False | 0.28 | 0.4191 | 0.4138 | 0.6639 | 0.3471 |
| flight_plus_weather | LightGBM | True | 0.23 | 0.4355 | 0.4347 | 0.6853 | 0.3782 |
| flight_plus_weather | Stacking Ensemble | False | 0.20 | 0.4206 | 0.4255 | 0.6777 | 0.3684 |
| flight_only | Majority-Class Baseline | False | 0.50 | 0.0000 | 0.0000 | 0.5000 | 0.2191 |

## 7. Selected models: fresh test metrics

| Test metric | Flight-only LightGBM | Weather LightGBM |
| --- | --- | --- |
| accuracy | 0.628313 | 0.654951 |
| precision | 0.322213 | 0.339043 |
| recall | 0.631308 | 0.605676 |
| specificity | 0.627472 | 0.668773 |
| f1 | 0.426662 | 0.434733 |
| roc_auc | 0.678443 | 0.685349 |
| pr_auc | 0.371013 | 0.378184 |
| balanced_accuracy | 0.629390 | 0.637225 |
| mcc | 0.216249 | 0.232591 |
| brier_score | 0.158816 | 0.158081 |

Confusion counts:

| System | TN | FP | FN | TP |
| --- | --- | --- | --- | --- |
| flight_only | 25220 | 14973 | 4157 | 7118 |
| flight_plus_weather | 26880 | 13313 | 4446 | 6829 |

The weather system has higher F1 and precision but lower recall on this historical test. This is a descriptive comparison, not a demonstrated general performance improvement or statistical-significance claim. Approximately 66.1% of its delay alerts are false positives, and it misses approximately 39.4% of actual delayed flights. Thresholds optimize research F1 rather than an airline cost function.

The majority baseline has accuracy 0.7809 but zero delay recall/F1. It is context for class imbalance and was not eligible to replace the five trained families in selection. Probabilities remain uncalibrated.

## 8. New artifact hashes

These whole-file hashes were checked against the manifest after training and after the regression suite.

| New artifact | Bytes | SHA-256 |
| --- | --- | --- |
| flight_only_logistic_regression.joblib | 5840311 | `f61471eb861875a576021ef2edf6f22650895dc3a7838cd6dc1993be9f7ac117` |
| flight_only_random_forest.joblib | 8283128 | `1fa3a0adddfb243e4af9d43cd3febf6bec1b7e32cbd50806621c492f298681a7` |
| flight_only_xgboost.joblib | 6234544 | `39bd886297a614e35790bf4cb2371a01751b1ddfdbdfc102fff5434bbf2ab004` |
| flight_only_lightgbm.joblib | 6420193 | `10c4288d333c7805905ba7f26c31c2b4883f955935e4f569f35ead6429cf1070` |
| flight_only_stacking_ensemble.joblib | 20951067 | `98493fee763b7d74a09a347abf89bcd7b14fa38dc5bce12fd2a7aa726f005756` |
| flight_plus_weather_logistic_regression.joblib | 7772943 | `b120a662ee17cb7bcb79152f9b199016916c27d2b5b2c3e66ffb7799fe3b5015` |
| flight_plus_weather_random_forest.joblib | 162494127 | `696f28d26899b0b67a41f279ad00abab8595fafca0d51277f59ed58ea40c764e` |
| flight_plus_weather_xgboost.joblib | 8186322 | `7bce76023686b30f4f9c76577442b9ab3027ac8e86167b52c8f2bf8fbfd1367c` |
| flight_plus_weather_lightgbm.joblib | 8352860 | `8bf9e90603b21d9a281c229055d05be884f5a3c82c57ae5f50d24ff02c047d96` |
| flight_plus_weather_stacking_ensemble.joblib | 26806995 | `945aa5f19b8a6985194e59bce71281be7ecec89729d562e7d04a0e9edcc37cdf` |

## 9. Historical preservation

All **106 pre-existing protected data/model/report file hashes** match their pre-implementation/pre-training values. The integrated historical-output subset contains 62 files. See `historical_preservation_full.json`, `historical_preservation.json`, and the baseline capture-origin record.

Current dataset SHA-256:

`ef8458cb1f1cd6b6b2c1d39078085c3191a6e5efd44695abb80a74922b399047`

Historical CRLF representation SHA-256, retained unchanged in historical evidence:

`46e3245726177ea4482dfe5de8f155d4f98d7f43149523d6e32549e3472f43d6`

Historical models:

| Preserved historical model | SHA-256 before and after |
| --- | --- |
| models\proposed_model.joblib | `c359200f1f430e2f221a992bef3aa684e1d19a9a1af149aacf1f683d2912c5b9` |
| models\real_flight_only.joblib | `27902647be6b4798aa3f2b5589f8d1ca289555dc7ff9bfc1a6e6b485c1e6ea48` |
| models\real_flight_weather.joblib | `0e3866bcdb1c220f006e83b6b2f7d6228cc52460315dfa68607be4d6b1dcea6b` |

Preservation across the entire training task is certified by exact SHA-256, not rounded timestamps. One baseline timestamp lost 100 ns during JavaScript numeric transport; no corresponding byte change occurred. Dedicated read-only gate tests avoid that transport and compare exact Python integer timestamps within one process. Verification itself does not write models, manifests or reports. This report/evidence generation is a separate authorized action performed after those tests completed.

## 10. Remaining limitations and recommendation

- Label availability is assumed, not observed. Real operational publication/ingestion history is unavailable.
- The Q1 six-airport cohort and previously inspected March holdout do not establish independent later-period or year-round generalization.
- Historical observations are not archived forecasts or proof of publication-time availability.
- Raw probabilities are uncalibrated. F1-oriented thresholds require cost and alert-volume review.
- Search budget remains two parameter configurations per family. No new confidence intervals, latency study or operational monitoring were established.
- New models are not activated in the app; historical models and UI remain in use.

The corrected model?threshold protocol and its ten-model historical experiment are implemented and verified. Next, freeze this bundle and evaluate on a later untouched period with an agreed availability policy and operational costs. Do not declare production readiness from passing tests or these historical metrics.
