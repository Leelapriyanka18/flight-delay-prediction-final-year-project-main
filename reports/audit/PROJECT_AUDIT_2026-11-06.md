# Project audit report

Audit date: 6 November 2026 (Asia/Calcutta).

## Verdict

The project is a substantial academic research prototype with a real BTS/NOAA experiment, explicit synthetic-demo separation, chronological evaluation, useful input validation, and a working-interface test suite in source. It is **not ready for operational flight-delay decisions**. Reproducibility evidence currently has a confirmed dataset hash mismatch; runtime and container verification could not be repeated in this environment. Earlier statements that the project is “complete” must be read with these qualifications.

This audit reviewed the active nested project (`flight-delay-prediction-final-year-project-main/`), rather than treating the sibling submission ZIP and extracted copies as the authoritative application. It made no code, data, model, or metric changes. This report is the only new deliverable.

## Scope and verification limits

Reviewed: Streamlit app, prediction interface, real-data acquisition and training protocol, temporal features, quality gate, statistical evaluation method, test inventory, dependency specifications, Dockerfile, deployment documentation, experiment manifest, saved comparison metrics, and previous audit reports.

Verified during this audit: source-level findings, file presence, exact joined-dataset SHA-256, manifest disagreement, executable availability, and absence of usable Git metadata at the project location.

Not rerun: pytest, Streamlit AppTest, model deserialization/inference, acquisition, training, metric reproduction from predictions, and Docker build/run. `py -0p` returned “No installed Pythons found!”; the `python` command resolves to the WindowsApps alias. Docker was not found. `git status --short` returned “not a git repository.” These are verification limitations, not evidence that the tests or model necessarily fail.

No external dependency vulnerability database, package registry, source website, or deployed service was checked. Package existence, current vulnerability status, and upstream source availability are therefore unverified. This is not a penetration test or exhaustive secret scan.

## Architecture and project inventory

| Area | Implementation | Assessment |
|---|---|---|
| User interface | `app/app.py`, local Streamlit application | Manual prediction, simulator, saved comparisons, methodology, summary export |
| Inference | `src/prediction/predict.py` | Loads real or explicitly selected legacy artifact; validates inputs and probabilities |
| Real data | `src/real_data/acquire.py` | BTS flights, NOAA observations, airport timezone conversion, historical matching |
| Training | `src/real_data/train.py` | Two feature systems, five model families, temporal CV, SMOTENC, validation threshold selection |
| Evaluation | `reports/results/real/`, statistical evaluation modules | Saved metrics, plots, paired predictions, uncertainty and subgroup outputs |
| Synthetic workflow | `src/training/`, `src/data_generator.py` | Separate demonstration; must remain excluded from real-world claims |
| Tests | Five source test modules | Data, weather join, inference, errors, Streamlit flows, sampling |
| Packaging | Requirements files and Dockerfile | Direct versions pinned; container unverified |
| Governance | Manifests, audit reports, deployment guide | Extensive evidence, but stale and contradictory summaries |

## Prioritized findings

### F01 — High: current dataset fails the manifest integrity requirement

Evidence: `reports/results/real/experiment_manifest.json:163` records:

`46e3245726177ea4482dfe5de8f155d4f98d7f43149523d6e32549e3472f43d6`

PowerShell `Get-FileHash` on `data/real/processed/flights_with_weather.csv` currently returns:

`ef8458cb1f1cd6b6b2c1d39078085c3191a6e5efd44695abb80a74922b399047`

`src/real_data/quality_gate.py:31` requires exact equality. Consequently, with ordinary Python assertions enabled, the current dataset cannot pass this check. Prior saved “passed” files are not proof that these exact current bytes pass.

The README attributes the difference to LF versus CRLF serialization. This audit verified the mismatch, but did not independently reproduce that newline explanation or establish semantic identity of all records. Do not simply replace the expected hash to obtain a green check. First verify parsed records, ordering, types, and source provenance; then adopt a documented serialization policy and regenerate the matching evidence bundle.

### F02 — High for operational use: validation does not establish deployment performance

Evidence: README, `src/real_data/acquire.py:22`, experiment and split manifests. The saved experiment covers January–March 2024 and six origin airports. Final test covers only March 18–31. The app accepts dates outside that period and offers additional origins.

An untouched later period, seasonal coverage, archived forecast inputs, and live operational integration are not demonstrated. Historical observation timestamps also do not prove the observations were published and available to an airline at the simulated cutoff; an observation-time join is useful but does not establish an archived real-time availability history.

Remediation: freeze the current model and protocol, evaluate later periods without selecting on them, measure airport and seasonal performance, and validate the intended input source before operational claims.

### F03 — Medium: threshold is selected using a different fitted model from the exported model

Evidence: `src/real_data/train.py:220-235`. Hyperparameter search fits its best estimator on at most 20,000 sampled training rows. Validation probabilities, F1, and the threshold are computed from that estimator. The same estimator is subsequently refitted on all training plus validation records before test prediction and export.

The held-out test is still independent of fitting; this is not evidence of test leakage. However, training volume and fitted probability distributions change after threshold selection. Validation F1 does not directly validate the exported model/threshold combination, and model rankings come from the smaller training fit.

Remediation: after search, fit candidates on the full training partition before validation selection. Either retain that fitted model or use a separate chronological calibration/threshold holdout or temporal out-of-fold procedure when refitting for export. Document the final protocol precisely.

### F04 — Medium: quality checking mutates artifacts and overstates acquisition evidence

Evidence: `src/real_data/quality_gate.py:48-54` edits metadata and rewrites the model with `joblib.dump`. Later code updates the experiment timestamp and manifest; line 101 sets `rerun_performed: True` without executing acquisition. The gate also reads an existing server-smoke JSON rather than starting a server itself.

A verification run can therefore change the file it verifies, and its generated evidence can imply work that this invocation did not perform. It can also rewrite the model before later UI checks fail.

Remediation: make verification read-only; move metadata migrations to an explicit command. Record separate acquisition, training, server-smoke, and verification execution IDs/timestamps/hashes, and only claim actions actually performed.

### F05 — Medium: critical quality checks use removable assertions

Evidence: `src/real_data/quality_gate.py:26-84`. Integrity and pass/fail checks are implemented with Python `assert`, which is disabled under optimized Python execution.

Remediation: use explicit conditions raising descriptive exceptions for acceptance criteria, and ensure optimized execution cannot emit a success report after bypassing checks.

### F06 — Medium: app permits unsupported origin categories without a specific scope warning

Evidence: `app/app.py:168` includes MIA, SEA, DEN, and CLT as origins, while acquisition limits origin airports to ATL, ORD, DFW, JFK, LAX, and SFO. `src/real_data/train.py` uses one-hot encoding with unknown categories ignored; `tests/test_prediction.py:137` explicitly accepts unknown categories.

Encoding an unknown category prevents a crash, but does not establish validity for that origin. The app's general research disclaimer does not identify that particular unsupported input.

Remediation: restrict origins to the trained scope or display a clear per-input warning, track unknown categories, and persist supported categories/date scope in artifact metadata. Destinations require their own category inventory rather than assuming the origin list describes all trained destinations.

### F07 — Medium: uncertainty estimates assume independent flight rows

Evidence: `src/real_data/statistical_evaluation.py:143` describes a paired nonparametric row bootstrap. Flights share dates, airports, congestion and weather events, creating plausible within-group dependence.

The method preserves paired model comparisons, which is good, but its intervals do not account for this dependence and may be too narrow. This is a methodological concern, not a newly computed alternative interval.

Remediation: add paired date-block or operational-event bootstrap sensitivity analysis. Present significance as conditional on the evaluated period; avoid treating it as proof of future generalization.

### F08 — Medium: reported verification and completion statements are inconsistent

Evidence: README's October 11 update reports 86 tests and PARTIAL status; `reports/audit/test_report.md` and the older entire-project audit report 40 tests on October 3. Some documents retain “complete” and unavailable-runtime statements beside newer updates.

Remediation: publish one current status with an execution timestamp, interpreter and package versions, source fingerprint, test totals, warnings, and explicit outstanding items. Label earlier reports as historical. No fresh test count is certified by this audit.

### F09 — Low: inference contract has avoidable ambiguity

Evidence: `src/prediction/predict.py:136-139` requires all four weather fields for every real artifact, even though training also exports `real_flight_only.joblib`. The public return object still calls an uncalibrated predicted-class probability `confidence_pct`; textual labels correctly qualify it. Probability indexing assumes binary class order rather than checking estimator classes.

Remediation: derive required fields from artifact features, rename the output field with a compatibility migration, and validate class labels/order explicitly. Add a flight-only-artifact interface check if that artifact is intended for this predictor.

### F10 — Low: deployment packaging is not fully reproducible or verified

Evidence: Dockerfile uses `python:3.13-slim`, upgrades pip without a pin, installs direct requirements without a transitive lock/hashes, and does not declare a non-root user. No CI configuration was present in the inspected project root. Docker execution could not be checked.

Remediation: verify a clean installation and container prediction; record an image digest, resolve transitive dependencies, run as a non-root user, and automate the necessary checks. Do not infer a security vulnerability solely from the absence of these hardening measures.

## Saved data and model results

The following figures are **saved experiment evidence**, not metrics recomputed today.

Selected cohort: 313,584 matched flights from 313,597 cleaned selected flights; 65,269 delayed and 248,315 on time. Train: 211,644; validation: 50,472; final test: 51,468. Target: departure delay at least 15 minutes. Saved matching coverage is approximately 99.996%.

| Test metric | Flight-only XGBoost | Weather XGBoost |
|---|---:|---:|
| Threshold | 0.23 | 0.21 |
| Accuracy | 0.4013 | 0.5212 |
| Precision | 0.2517 | 0.2870 |
| Recall | 0.8781 | 0.7989 |
| Specificity | 0.2675 | 0.4433 |
| F1 | 0.3912 | 0.4223 |
| ROC-AUC | 0.6434 | 0.6900 |
| PR-AUC | 0.3225 | 0.3770 |
| Brier score | 0.1758 | 0.1612 |

Weather improves saved F1 by approximately 0.0311 and ROC-AUC by 0.0466, while recall drops by approximately 0.0792. The selected weather model has 9,008 true positives, 22,376 false positives, 2,267 false negatives, and 17,817 true negatives. Approximately 71.3% of its delay alerts are false positives. It misses approximately 20.1% of actual delayed flights. These operating characteristics need a cost/benefit justification before any alerting use.

The majority baseline has 78.09% accuracy but zero delay recall/F1. Its higher accuracy does not make it a useful delay detector; equally, the selected model's accuracy should not be presented as an overall operational improvement over that baseline. The weather model's Brier score improves over the baseline's saved 0.1714, but its probabilities remain uncalibrated.

LightGBM has a higher saved weather test F1 (0.4399) than selected XGBoost (0.4223). Retaining validation-selected XGBoost is methodologically appropriate; switching models because of these final-test results would consume the test as selection data.

## Positive controls observed in source

- Real-data acquisition and training do not silently substitute synthetic data.
- Predictor columns explicitly exclude departure-delay targets and post-flight outcomes.
- Whole flight dates are separated across train, validation, and test.
- Weather joins enforce same-station, past-observation matching with freshness limits; DST ambiguity is handled explicitly.
- SMOTENC and preprocessing are inside estimator pipelines. Temporal stacking uses expanding past prefixes.
- Threshold and model selection use validation evidence rather than selecting the highest test score.
- Inference validates required fields, numerical finiteness, ranges, model schema, threshold bounds, and returned probabilities.
- Real artifact errors are surfaced rather than automatically loading the synthetic model.
- UI labels manual weather, uncalibrated outputs, hypothetical scenarios, and handwritten warning indicators.
- Test sources cover weather parser regression, time cutoffs, chronological splitting, invalid inputs, missing/corrupt models, and UI flows.

These controls were inspected statically; their current runtime behavior remains unverified here.

## Security, maintainability, and reproducibility assessment

The reviewed app loads a fixed trusted-local joblib artifact rather than exposing model uploads. Deserializing an untrusted joblib file is unsafe, so model-file provenance remains a trust boundary. No authentication, authorization, live provider, or production monitoring is demonstrated; the present scope is a local academic demo. No exploitable public endpoint or confirmed leaked credential is established by this review.

The code separates acquisition, training, prediction, and presentation reasonably well. Maintainability is weakened by a large UI module, repeated static experiment facts, a mixed verification/migration quality gate, duplicate packaged project copies, and multiple inconsistent status narratives. Shared artifact-driven metadata and a single evidence index would reduce drift.

Direct package versions are pinned, but a clean install was not attempted because there is no usable Python interpreter. Cached bytecode and old pytest temporary directories are present. They should not be treated as source evidence or included in a clean release package. No deletion was performed.

## Recommended completion sequence

1. Reconcile the dataset hash through a verified serialization/provenance investigation; retain historical manifests.
2. Provision the documented Python runtime and clean dependency environment, then run the existing suite and record actual results.
3. Make the quality gate read-only, non-bypassable by optimization, and accurate about which actions it executed.
4. Correct the threshold/refit protocol and regenerate a versioned, internally consistent model/result bundle.
5. Add input-scope handling and assess clustered uncertainty and alert costs.
6. Run frozen later-period validation; verify Docker build, model load, prediction, and health behavior.
7. Replace conflicting completion claims with a current evidence-linked status and publish a clean package inventory.

Academic presentation can describe a real historical comparison with documented limitations. Operational readiness requires additional evidence and engineering work. No fresh test pass, deployment certification, security clearance, or independent replication is claimed by this report.
