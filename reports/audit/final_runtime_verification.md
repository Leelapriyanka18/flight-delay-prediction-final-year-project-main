# Final Runtime Verification

Review date: 2026-10-03 (Asia/Calcutta)

## 1. Environment

Windows PowerShell workspace. `python --version` failed because `python` is not recognized. Checks found no `python`, `python3`, `python3.13`, `py`, `uv`, `conda`, or `mamba` command and no Python 3.13 or project virtual environment at the checked standard paths. Node is available but is not a Python runtime. Git and Docker commands are also unavailable. Therefore, no Python-based project stage could be launched in this session.

## 2. Dependency Verification

`requirements.txt` specifies Python 3.13 validated dependency pins; `requirements-dev.txt` adds pytest 9.1.1. Installed versions/imports could not be verified because Python and pip are unavailable. The repository's prior `reports/audit/test_report.md` records Python 3.13.7 and pytest 9.1.1; this is historical persisted evidence, not a live environment check.

## 3. Data Verification

Raw BTS January–March 2024 ZIP archives, six NOAA station files plus ISD station history, processed CSVs, and a source manifest are present. Persisted provenance reports 1,658,259 raw BTS rows, 313,597 selected/cleaned flights, 20,673 processed NOAA observations, and 313,584 weather-matched flights. The processed shared-cohort SHA-256 was independently computed as `46e3245726177ea4482dfE5de8f155d4f98d7f43149523d6e32549e3472f43d6` (case-insensitive) and matches the experiment manifest. Row-level schema and date checks were not rerun.

## 4. Data Pipeline Execution

BLOCKED in this session: `python -m src.real_data.acquire` was not executable without Python. The repository contains raw and processed inputs and a persisted acquisition manifest with matching cohort hash; that demonstrates prior recorded execution, not a fresh pipeline run.

## 5. Weather Pipeline Execution

BLOCKED in this session: weather ingestion/matching was not rerun. Persisted audit evidence records 313,584/313,597 flights matched (99.9959%), 13 unmatched, no future observations, and maximum observation age 360 minutes. `reports/audit/visibility_coverage_investigation.md` documents the prior valid-visibility sentinel fix and regression coverage. Timezone, join uniqueness, and weather values were not independently recomputed here.

## 6. Model Training

BLOCKED in this session: no training command ran. Persisted manifest records the selected weather-enhanced XGBoost model, trained on the chronological training/validation process, plus frozen validation threshold 0.21. Existing model files are present.

## 7. Model Evaluation

Persisted results in `reports/results/real/final_model_comparison.csv` report the March 18–31, 2024 held-out test. The selected weather-enhanced XGBoost row records: accuracy 0.5212, precision 0.2870, recall 0.7989, specificity 0.4433, F1 0.4223, ROC-AUC 0.6900, PR-AUC 0.3770, balanced accuracy 0.6211, MCC 0.2054, and Brier score 0.1612, at threshold 0.21. These are persisted outputs and were not recomputed in this session. Ten model/system configurations and a fixed majority baseline are recorded in the comparison CSV.

## 8. Statistical Analysis

BLOCKED in this session: no statistical script ran. Persisted reports include paired bootstrap, McNemar, confidence intervals, missing-weather cohort/strategy, robustness, threshold, and validation calibration analyses. Their prior results were not regenerated here.

## 9. Test Suite

BLOCKED for this session: `python -m pytest -W default -rw` could not run because Python is absent. The existing test report records 40 passed, 0 failed, 0 skipped, 0 warnings, in 9.52 seconds under Python 3.13.7 / pytest 9.1.1. Do not interpret that recorded result as a rerun in this shell.

## 10. Model Artifact Verification

`models/real_flight_weather.joblib` exists and its SHA-256 was independently computed as `0e3866bcdb1c220f006e83b6b2f7d6228cc52460315dfa68607be4d6b1dcea6b`, matching the persisted artifact manifest. Deserialization, feature-schema introspection from the loaded object, and real inference could not be run without Python. The manifest and previous quality report record those checks as passed previously.

## 11. Streamlit Verification

BLOCKED for a fresh check: Streamlit is unavailable as a command and Python is absent. The persisted `streamlit_server_smoke.json` records a previous headless launch, health endpoint `ok`, and clean server stop. The prior test report also records AppTest prediction/results flows. No current UI launch or input-to-real-model prediction was verified.

## 12. Docker Verification

BLOCKED: Docker is unavailable. The Dockerfile and deployment instructions are present, but image build, container startup, health, and logs were not verified.

## 13. Reproducibility

Commands and pinned dependencies are documented in README and data/deployment guides. Raw source files, source manifest, processed cohort, experiment manifest, and matching data/model hashes provide persisted provenance. Reproduction was not demonstrated in this shell because the Python runtime and package installer are absent. Later-period source acquisition remains unexecuted per `temporal_validation_report.md`.

## 14. Security/Secrets Check

The project describes no current API credentials and documented scans/reviews found no required credentials. A fresh automated secret scan could not be run here. No secret values were printed. The manual inspection of the small set of setup/configuration files did not identify a credential requirement.

## 15. Documentation Synchronization

The README, project status/report, deployment guide, data guide, experiment manifest, test report, and audit documents consistently label results as Q1 2024, distinguish saved/prior verification from checks that can be rerun, and avoid a production-readiness claim. The recorded README/table and manifest values agree on the selected model metrics and 0.21 weather-model threshold.

## 16. Failures Encountered

- `python --version`: command not recognized; Python absent from PATH.
- Python launcher, virtual environment, common Python 3.13 paths, pytest, Streamlit, Docker, and Git were unavailable.
- The `app_smoke_test.json` path named in one exploratory read did not exist; the actual server evidence is `streamlit_server_smoke.json`. No project change was needed.

## 17. Fixes Applied

No application, data, or model code was changed in this session because runtime diagnosis/fix verification was impossible. This session added a truthful execution log, final runtime report, and quality gate that distinguish current checks from persisted prior evidence. Earlier documented parser/doc fixes remain described in their audit records.

## 18. Remaining Limitations

- Fresh pipeline, tests, model deserialization/inference, and Streamlit checks require a Python 3.13 environment with the pinned dependencies.
- Docker runtime is unavailable here.
- Only the Q1 2024 cohort for six airports is present; independent later-period validation is not executed.
- Probabilities are uncalibrated; the app is a local manual-input research interface without live data, monitoring, cloud deployment, or operational validation.

## 19. Final Completion Matrix

See `reports/audit/final_completion_matrix.md` for per-area status and evidence. Current-session runtime statuses are BLOCKED where the needed executable is missing; persisted earlier evidence is labeled separately.

## 20. Final Status

**PASS WITH LIMITATIONS (repository artifacts and hashes verified; fresh runtime verification blocked).** The Q1 2024 research results and prior execution evidence remain recorded, but this session cannot establish that the end-to-end pipeline still runs. Runtime verification completion is estimated at 45% for this session: repository/data/artifact inventory and two hash checks were performed, while executable pipeline, model inference, tests, app, and Docker checks were not. Academic implementation appears complete based on repository evidence; external validation is limited, and production readiness is not established.
