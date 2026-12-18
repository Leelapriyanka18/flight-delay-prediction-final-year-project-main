# Local demonstration and verification | 18 December 2026

[Detailed prediction diagnosis](PREDICTION_DIAGNOSIS.md) | [All 40 flight comparisons](../verification/diagnosis-20261218/matched.csv) | [Research candidate](../reports/research/demo-v1-20261218T070832Z/README.md)

## Status

The academic demo is ready locally at http://127.0.0.1:8502. A subjective 93% of the original checklist is complete for this local scope (13 of 14 phases with deployment only partially verified). This is unrelated to predictive accuracy. No public deployment, data expansion, credentialed schedule subscription, model replacement or GitHub push was made.

- Phase 1 recorded the previous 274-test run at 2f63034 and 60 baseline prediction and activation tests. The app had a selector, historical feature importance, warnings, simulator and separate evidence files. Automatic inputs, current model explanations and an independent-period dashboard were missing.
- Phases 2-4 now use the selected LightGBM model, local BTS schedules and automatic historical or forecast weather. [Aviationstack](https://aviationstack.com/documentation) requires an access key. The user chose historical lookup plus manual entry. No credentials are stored. Live forecast access succeeded with standard HTTPS trust after an initial certificate failure with another client. [Forecast example](../verification/diagnosis-20261218/forecast.txt) records a pre-default-correction run. Its score is not a fixed reference.
- Phase 5 ran an approved separate CPU experiment, 12 class-weighted configurations, chronological folds and separate calibration, threshold and review windows. No fitting occurred during the subsequent diagnosis. The active performance before and after is unchanged at 65.50% accuracy, 33.90% precision, 60.57% recall, 43.47% F1 and 68.53% ROC-AUC. The experimental results are exploratory. No new independent holdout is available.
- Phases 6-10 provide local TreeSHAP contributions checked for additivity, separate warnings, full text summaries, adverse weather control, mobile layout, comparisons and distinct evaluation periods. The application supports the six original airports and rejects unsupported categories.
- Phases 11-14 include the test evidence, static Docker mapping, current README, deployment notes and local demonstration. The historical selector tests were changed to check internal access and absence of the UI selector. Navigation, optional precipitation and AppTest path failures from intermediate runs were fixed. Test cases also cover corrupt artifacts, exact threshold boundaries, invalid numbers, incomplete weather, timezone transitions and changed UI inputs.

## Verification evidence

- [299 tests passed](../verification/diagnosis-20261218/tests.txt), zero failures or skips. The full run took 278.03 seconds. [All ten frozen pipelines](../verification/diagnosis-20261218/gate.json) reproduced probabilities and metrics.
- [114 targeted tests](../verification/diagnosis-20261218/clone.txt) passed on a fresh GitHub baseline with the changed application and tests copied into that checkout. All 52 LFS paths were hashed against their pointers using 46 unique local objects. The changed code is unpublished. Remote LFS redownload and an independent clean environment were not exercised.
- [Chrome](../verification/diagnosis-20261218/browser.txt) verified the corrected manual prediction at desktop and mobile widths, with no page exceptions or horizontal overflow. A hot-reloaded server initially retained a stale predictor, so the demo was restarted. Windows logged a connection reset after the headless browser disconnected. Health and the submission succeeded after restart. Use the new port instead of an older session. Report generation was tested programmatically, not browser file saving.
- One DL555 March 20 schedule scan took 8.34 seconds before caching. Median direct inference over 20 calls was 33.16 ms, maximum 90.03 ms during local test activity. A separate live forecast fetch and render took 1.67 seconds. These are single-machine observations, not service commitments.

## Scope for future validation

The [BTS reporting carrier series](https://transtats.bts.gov/TableInfo.asp?QO_fu146_anzr=b0-gvzr&V0s1_b0yB=D&gnoyr_VQ=FGJ) and [NOAA Global Hourly](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database) provide the natural US extension path. Retain attribution, review source-specific redistribution conditions and document station quality and licenses before expansion. Evaluate additional seasons and airports with the same six-hour limit, UTC cutoff, feature definitions and training-only transformations. Reserve a later, uninspected test window. Do not use Q2 as a new holdout for models chosen after its inspection.

For India, [public traffic summaries](https://data.gov.in/catalog/international-air-traffic-data) do not supply the flight-level scheduled and actual departure times required here. No appropriate licensed flight-level source was established. Verify rights, local reporting times, station coverage, airline codes and actual publication latency before a separate model study. No new origins were enabled.

Docker was unavailable. Allow approximately 1-2 hours once a Docker host is available to build, check health and run a sample prediction. A provider or external validation study needs a separate data and permissions review. See [deployment notes](DEPLOYMENT.md).

## Files

- Updated app/app.py, src/prediction/predict.py, scripts/verify_project.py, tests/test_integration.py, tests/test_deployment.py, Dockerfile, .dockerignore, README.md and docs/DEPLOYMENT.md.
- Added src/weather/automatic.py, src/prediction/schedules.py, scripts/demo_experiment.py, scripts/diagnose_predictions.py, scripts/replay_ui.py, tests/test_demo.py, docs/DEMO_CHECKLIST.md, docs/PREDICTION_DIAGNOSIS.md, this report, reports/research/demo-v1-20261218T070832Z and verification/diagnosis-20261218.
- Additional test logs, the full test CSV, clone, browser test profile and temporary test files are in the sibling demo-check directory outside the Git repository.

## Restart

Run these PowerShell commands from the outer VS Code folder only when the existing demo has stopped.

~~~powershell
Set-Location .\flight-delay-prediction-final-year-project-main
& ..\.venv\Scripts\python.exe -B -m streamlit run app/app.py --server.address 127.0.0.1 --server.port 8502
~~~

For the demonstration, select DL on 20 March 2024, enable historical search, enter 555, choose ATL to LAS and automatic weather, then predict. A score of 13.27% is expected with the archived observation. Compare this with an actual false alert in the diagnostic table. Use the simulator to demonstrate sensitivity without implying a causal effect.
