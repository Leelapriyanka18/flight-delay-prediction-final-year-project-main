> **Final publication review (13 November 2026): LOCAL PREPARATION COMPLETE; GITHUB BLOCKED.** README and publication policies are refreshed; original research evidence is preserved. The supplied folder originally had no Git metadata. After explicit authorization, a new local `main` repository was initialized; GitHub creation and push await authentication. Fresh final verification passed 274 tests. See [final review](verification/FINAL_REVIEW.md), [publication audit](verification/publication-audit.json) and [fresh verification](verification/final-github-20261113/REPORT.md). Docker remains unavailable. Earlier status paragraphs below are historical.

# Project Status and Validation

**Testing/deployment verification (13 November 2026): HOST CHECKS PASSED; DOCKER BLOCKED.** A fresh full suite passed **274 tests**, with zero failures/errors/skips. All five application pages, ON TIME/DELAYED predictions, explicit legacy models, invalid inputs and missing/corrupt/incompatible artifacts passed. The actual host server returned HTTP 200 and health `ok` on port 8501. All ten corrected artifacts passed the read-only gate; 270 saved data/model/research files retained their bytes and modification times. Dependencies were not reinstalled or changed. Docker CLI/runtime is unavailable, so no image build or container health/import verification is claimed. See [the report](verification/task6-20261113/REPORT.md), logs and JUnit evidence. Older test counts below describe historical reviews.

**Later-period evaluation update (13 November 2026): EXECUTED.** The selected corrected frozen LightGBM models were evaluated on official April-June 2024 BTS/NOAA data: 347,036 shared matched flights, 99.9338% weather coverage, saved thresholds 0.20/0.23. No preprocessors, resamplers, classifiers or calibrators were fitted, and no thresholds were chosen on Q2. Monthly, airport and month-by-airport metrics, unseen categories, distribution shifts and source/model hashes are recorded in [the independent assessment](reports/results/external-q2-2024-frozen-v2-final/REPORT.md). Generalization is mixed: F1 increases slightly, recall/ROC-AUC decrease, and Brier worsens against March. The corrected original experiment and application remain unchanged. Earlier unexecuted-external-validation statements below remain historical evidence.

Step 3 audit update (2026-10-11): PARTIAL. The current sandbox test run passed 86 tests, with 0 failures and 0 skips. One PytestCacheWarning concerns permission to write the existing pytest cache; it is not a model warning. Streamlit AppTest verified startup, both prediction outcomes, results, methodology, About, summary download, explicit legacy selection, and model-loading errors. Threshold remains 0.21. Earlier 40-test results and unavailable-Python statements below describe the archived 2026-10-03 review. Git metadata is absent and Docker is unavailable.

**Status (2026-10-03): ACADEMIC PROJECT — COMPLETE WITH DOCUMENTED EXTERNAL VALIDATION LIMITATION.** The implementation and Q1 2024 experiment are documented and previously verified. Independent later-period validation is not executed; no production readiness or generalization beyond this cohort is claimed.

## COMPLETED

- BTS Q1 2024 ingestion and cleaning for ATL, DFW, JFK, LAX, ORD, SFO.
- NOAA Global Hourly parsing and point-in-time same-station joins. Corrected visibility parsing yields 313,584 complete matches from 313,597 selected flights (99.9959%); 13 remain unmatched.
- Leakage controls, chronological train/validation/test partitions, fold-local preprocessing and SMOTENC, model comparison, and validation-only model/threshold selection.
- Weather and flight-only models, statistical comparisons, weather coverage and missingness analyses, calibration comparison, feature audit, and local Streamlit application.
- Documentation, source/experiment manifests, frozen later-period evaluator, completion matrix, final audit, model artifact manifest, and static Dockerfile.

## VALIDATED (persisted execution evidence)

- Original test period: March 18–31, 2024, 51,468 flights. Train: January 1–March 3 (211,644); validation: March 4–17 (50,472).
- Selected model: XGBoost. Flight-only threshold 0.23; flight-plus-weather threshold 0.21.
- Flight-only: accuracy .4013, precision .2517, recall .8781, specificity .2675, F1 .3912, ROC-AUC .6434, PR-AUC .3225, balanced accuracy .5728, MCC .1419, Brier .1758.
- Flight plus weather: accuracy .5212, precision .2870, recall .7989, specificity .4433, F1 .4223, ROC-AUC .6900, PR-AUC .3770, balanced accuracy .6211, MCC .2054, Brier .1612.
- Prior test report records 40 passed, 0 failed, 0 skipped, 0 warnings. Prior Streamlit AppTest and server health checks are recorded as passed.
- Model artifact exists; SHA-256 is recorded in `reports/results/real/model_artifact_manifest.json`.

These runtime checks are repository-recorded prior results. In the current review shell, Python, Docker, and Git executables were unavailable, so they could not be rerun.

## LIMITED

- Results apply to the Q1 2024 six-airport matched cohort and March 18–31 test interval.
- NOAA measurements are historical observations, not archived forecasts. Model probabilities remain uncalibrated.
- Weather cohort selection may affect represented flights. Statistical results are descriptive and noncausal.
- External temporal evaluation is unexecuted because later BTS/NOAA data could not be obtained; see `reports/audit/temporal_validation_report.md`.
- Dockerfile is statically provided but not built or run. The current shell lacks Docker.

## NOT IMPLEMENTED

- Live flight/weather feeds, cloud deployment, airline integration, monitoring, service-level objectives, and automated rollback.
- Independent later-period empirical validation.

## FUTURE WORK

- Evaluate a later untouched period with the frozen evaluator and thresholds.
- Extend to more seasons, years, airports, and archived forecast inputs.
- Reassess calibration and cohort robustness on later data; build and verify the Docker image in a Docker-enabled environment.

See `reports/audit/final_completion_matrix.md`, `reports/audit/final_completion_report.md`, and `reports/results/real/final_quality_gate.json` for requirement-level evidence.

Current byte-level provenance finding: the merged CSV uses LF line endings and has SHA-256 ef8458cb1f1cd6b6b2c1d39078085c3191a6e5efd44695abb80a74922b399047. Replacing LF with CRLF in memory produces the recorded hash 46e3245726177ea4482dfe5de8f155d4f98d7f43149523d6e32549e3472f43d6. All raw source hashes match. The dataset and historical manifest were preserved; exact byte-level verification remains qualified by this newline difference.
