# Deployment guide for the December demo

Run from the repository root with hydrated Git LFS files and Python 3.13. Install requirements.txt, run python -m pip check and start python -m streamlit run app/app.py --server.address 127.0.0.1 --server.port 8502. Check /_stcore/health and submit the manual and historical examples from the [README](../README.md). No credentials are required. Keep future secrets in host-managed environment variables.

## Container verification pending

The image needs the selected pipeline and comparison evidence, the later metrics CSV, both processed weather tables and six BTS ZIPs (about 173 MB compressed). The build must run from a hydrated checkout. The runtime needs outbound HTTPS and trusted CA certificates for Open-Meteo. Keep certificate verification enabled. No network is needed for the historical example.

~~~sh
git lfs pull
git lfs fsck
docker build -t flight-delay:demo .
docker run --rm -p 127.0.0.1:8502:8501 flight-delay:demo
~~~

Use an unused local port. Visit http://127.0.0.1:8502/_stcore/health then http://127.0.0.1:8502. Confirm LightGBM at 23%, DL555, automatic weather and both comparison periods. Check container logs and memory while several users search dates. Keep the previous image tag for rollback. Static checks passed locally. Docker is unavailable on this host.

## Hosting assessment

[Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app) could support a small demonstration after verifying LFS hydration, memory limits, archive parsing and a cold start on the target. The full repository includes about 1.21 GB of unique LFS content. Prefer a curated container if quotas are tight. [Azure Container Apps](https://learn.microsoft.com/en-us/azure/container-apps/ingress-overview) supports WebSocket ingress and allows a private container deployment. Route traffic to port 8501, test session continuity, check resource costs and review provider terms before provisioning. Neither host was provisioned or verified.

## Historical deployment notes

The following records describe earlier model choices and interfaces. Use the instructions above for the updated demo.

# Deployment and Operations Guide

> **Historical verification (13 November 2026):** Python 3.13.9 in the populated sibling `.venv` matches all pinned direct dependencies; `pip check` passes. The full suite freshly passed **274 tests**. All five pages, both prediction outcomes, explicit legacy selection and real artifact-failure fixtures passed. A real local server returned HTTP 200 and `ok` from `/_stcore/health` on port 8501, then stopped after verification. Docker is absent, so image build, container startup, container health and Linux-image dependency execution remain blocked. Dockerfile source mappings and artifact inclusion were checked statically. See the [verification report](../verification/task6-20261113/REPORT.md). Older audit statements below are historical.

Step 3 audit update (2026-10-11): PARTIAL. The current sandbox test run passed 86 tests, with 0 failures and 0 skips. One PytestCacheWarning concerns permission to write the existing pytest cache; it is not a model warning. Streamlit AppTest verified startup, both prediction outcomes, results, methodology, About, summary download, explicit legacy selection, and model-loading errors. Threshold remains 0.21. Earlier 40-test results and unavailable-Python statements below describe the archived 2026-10-03 review. Git metadata is absent and Docker is unavailable.

## Status

Deployment, monitoring, rollback automation, and a live forecast service are **planned/documented, not currently deployed**. The validated interface is a local Streamlit research prototype. Do not present this document as evidence of a cloud deployment.

Current review status (2026-10-03): the repository test report records 40 passing cases, Streamlit AppTest prediction/results flow, and a standalone health endpoint returning `ok`. These prior results could not be rerun in this shell because Python is unavailable. A Dockerfile is provided, but Docker is unavailable here, so its build/run/health checks are unverified. No `.env.example` is needed for the current app because it has no credentials or configurable provider secrets; future credentialed integrations must use environment variables and a placeholder-only example file.

## Local startup

The current workspace already has a populated Python 3.13.9 environment one directory above the project root. Reuse it without reinstalling:

```powershell
..\.venv\Scripts\python.exe -m pip check
..\.venv\Scripts\python.exe -B -m streamlit run app/app.py --server.port 8501
```

On a clean host, create a Python 3.13 virtual environment and install `requirements-dev.txt` for development/testing or `requirements.txt` for runtime. Do not replace the current working environment just to perform verification. The sibling `.venv-1` is Python 3.10 and lacks the model dependencies.

The application defaults to `reports/results/experiments/full-training-frozen-v2-20261106-run02/flight_plus_weather_lightgbm.joblib`, verifying its manifest and payload and reading its saved threshold. Historical XGBoost and synthetic demonstration artifacts require explicit selection; loading failures never trigger fallback. Weather is supplied manually, with no live feed.

The live smoke helper now prints results without changing historical research reports. To save new evidence, use fresh paths:

```powershell
..\.venv\Scripts\python.exe -B -m src.real_data.streamlit_smoke --port 8501 --output-path verification/new-smoke.json --log-path verification/new-server.log
..\.venv\Scripts\python.exe -B scripts/verify_project.py --out-dir verification/new-full-check
```

The smoke helper checks HTTP startup/health and stops the server afterward. AppTest separately executes the five pages and predictions; HTTP health alone does not exercise model inference.

## Configuration and secrets

The current app requires no API credentials. Do not commit `.env`, Streamlit secrets, credentials, or machine-specific configuration. If a future weather provider is added, read its credential from an environment variable or secret manager, document it in an untracked `.env.example` with placeholder values, and never log the value. Load only trusted local joblib model artifacts; do not accept user-uploaded model files.

## Data, training, and model update

The documented real-data workflow is:

```powershell
python -m src.real_data.acquire
python -m src.real_data.train
python -m src.real_data.audit
python -m src.real_data.quality_gate
```

Acquisition uses public BTS and NOAA resources and may require network access. Training must preserve chronological partitions, validation-only selection, point-in-time weather joins, and the feature leakage audit. Review the new experiment manifest, source hashes, cohort counts, validation threshold analysis, test report, and app smoke results before replacing a model. Keep the previous versioned artifact and its manifest for manual rollback; no automated registry or rollback mechanism exists.

## Logging and failure handling

Streamlit displays input and prediction errors to the user. The current application does not send telemetry to a centralized logging service. On startup failure, inspect the local terminal output, verify package installation and model-file presence, and run the test suite. If the artifact cannot load, treat the app as unavailable and restore the last reviewed artifact; do not silently substitute the synthetic demo model for real results.

## Monitoring and rollback

**Planned / documented, not currently deployed:** request/latency/error monitoring, data drift, delayed-label performance, calibration tracking, alert-volume review, model registry, automated rollback, and service-level objectives. Before deployment, define owners, thresholds, privacy retention, review cadence, and a tested rollback process. A candidate update should be evaluated on a later untouched time period before release.

## Docker (provided, runtime unverified)

The root `Dockerfile` packages the app, pinned runtime requirements, historical artifacts and selected corrected models plus their exact comparison evidence. It declares the native OpenMP runtime, exposes port 8501, defines a health check and includes a build-time model/comparison probe. `.dockerignore` excludes datasets, research outputs and verification scratch files while retaining the required selected evidence. Docker was unavailable during current verification: the following commands are instructions, not successful build/run evidence. Native library and wheel compatibility inside Linux remain unverified.

```powershell
docker build -t flight-delay-research:local .
docker run --rm -p 8501:8501 --name flight-delay-research flight-delay-research:local
```

Open `http://localhost:8501`, confirm a prediction succeeds, then check health from another terminal:

```powershell
docker inspect --format='{{.State.Health.Status}}' flight-delay-research
docker stop flight-delay-research
```

Use a Docker-enabled host to perform these checks before relying on the container. Cloud deployment is not implemented or verified in this academic project.
