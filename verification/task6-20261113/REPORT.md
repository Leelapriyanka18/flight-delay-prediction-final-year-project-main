# Project testing and deployment verification

Status: **passed_host_checks_docker_blocked**.

Interpreter: `C:\flight-delay-prediction-final-year-project-main\.venv\Scripts\python.exe`. Python: `3.13.9`. No dependencies installed or versions changed.

Full test totals: `{'tests': 274, 'failures': 0, 'errors': 0, 'skipped': 0}`.

Protected data/models/research: 270 files; unchanged: True.

## Executed commands

```text
C:\flight-delay-prediction-final-year-project-main\.venv\Scripts\python.exe -m pip check
Exit 0; 1.35s; log: pip-check.log
C:\flight-delay-prediction-final-year-project-main\.venv-1\Scripts\python.exe -B -c "import sys,importlib.util,json; print(json.dumps({'python':sys.version,'executable':sys.executable,'available':{n:importlib.util.find_spec(n) is not None for n in ['pandas','numpy','joblib','streamlit','pytest']}}))"
Exit 0; 0.18s; log: alternate-environment.log
C:\flight-delay-prediction-final-year-project-main\.venv\Scripts\python.exe -B -m pytest tests/ -q -p no:cacheprovider --basetemp C:\flight-delay-prediction-final-year-project-main\flight-delay-prediction-final-year-project-main\verification\task6-20261113\pytest-temp --junitxml C:\flight-delay-prediction-final-year-project-main\flight-delay-prediction-final-year-project-main\verification\task6-20261113\pytest.xml
Exit 0; 281.59s; log: pytest-full.log
C:\flight-delay-prediction-final-year-project-main\.venv\Scripts\python.exe -B -m src.real_data.quality_gate --experiment-dir C:\flight-delay-prediction-final-year-project-main\flight-delay-prediction-final-year-project-main\reports\results\experiments\full-training-frozen-v2-20261106-run02
Exit 0; 52.32s; log: corrected-model-gate.log
```

## Application and live server

See verification.json for every page, deliberate fault case, model gate and live HTTP health result. application.log contains healthy-page logs; expected_faults.log contains intentional artifact failures. streamlit-server.log records the actual local server startup and shutdown. AppTest executes page code; HTTP health alone does not prove model inference.

## Docker

{'executable': None, 'status': 'blocked', 'reason': 'Docker executable not installed or not available on PATH', 'build': 'blocked', 'container_start': 'blocked', 'container_port_8501': 'blocked', 'container_health': 'blocked', 'dependencies_in_running_image': 'blocked'}

Dockerfile COPY sources, required model/evidence files, native runtime, port and health declaration were inspected statically. Static verification is not an image build or container runtime result. The image contains a build-time artifact/comparison probe; its execution remains unverified when Docker is absent.

The Dockerfile explicitly provides libgomp1 for the slim Linux base. LightGBM documents its default OpenMP-based build in the [official installation guide](https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html#build-threadless-version-not-recommended). Native-library execution inside the image remains unverified.

## Limits

Host verification does not establish Linux container compatibility, cloud deployment or operational reliability. Probabilities remain uncalibrated. Healthy-page warnings and full pytest warning output are retained in the logs. Expected artifact-failure tracebacks are isolated from healthy-page logs.

## Verified outcomes

- Full suite: **274 passed, 0 failed, 0 errors, 0 skipped**, in **278.40 seconds** reported by pytest (281.59 seconds subprocess wall time). No pytest warning summary was emitted. Seven new deployment regression tests are included in this total.
- All pinned direct runtime/test versions match in `.venv` (Python 3.13.9); `pip check` returned `No broken requirements found`. `.venv-1` is Python 3.10.11 and lacks pandas, NumPy, joblib and Streamlit. Neither environment was modified.
- Corrected artifact gate: **10 artifacts passed** in 52.32 seconds. Frozen probabilities and metrics reproduced; source hashes matched; no acquisition or refitting occurred.
- **270 protected data/model/research files** retained identical SHA-256 values and exact modification timestamps.

| Streamlit page | Execution result |
|---|---|
| Manual-Input Predictor | Passed; ON TIME and DELAYED outcomes |
| What-If Weather Simulator | Passed |
| Existing vs Proposed Results | Passed; 2 tables and 3 figures |
| Academic Methodology | Passed |
| About Project | Passed |

Explicit historical XGBoost and synthetic selection both passed; switching back restored corrected LightGBM. Actual missing, corrupt and incompatible artifact files were supplied through isolated fixtures. Each failed closed with clear UI errors and no automatic fallback. Invalid numerical values, unsupported categorical values, airport scope, feature order and saved threshold boundaries passed in the full suite.

## Live HTTP verification

The actual host server started on **127.0.0.1:8501**. `GET /` returned **200** and `GET /_stcore/health` returned **200 / ok**. It was stopped after the check. Its exact command was:

```text
C:\flight-delay-prediction-final-year-project-main\.venv\Scripts\python.exe -B -m streamlit run app/app.py --server.headless true --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

The healthy application log was empty; the live server log contained startup messages and no warnings/errors. Deliberate failure tests produced two expected tracebacks in `expected_faults.log`. AppTest/cache use also emitted the expected bare-mode `ScriptRunContext` console warning; it was not an inference or live-server error. See `log_review.json`.

## Code and deployment fixes

- `src/real_data/streamlit_smoke.py`: no longer overwrites historical smoke evidence; fresh output/log paths are explicit, root HTTP is checked, and the managed server is stopped after verification.
- `src/prediction/predict.py`: malformed frozen payloads and incomplete selection metadata now produce clear classified errors; integrity checks remain intact.
- `Dockerfile`: explicit native OpenMP runtime, pinned-requirements installation without upgrading pip, and a build-time artifact/comparison probe.
- `.dockerignore`: omits datasets, research exports and test/verification scratch files while retaining the selected model and report inputs.
- `scripts/verify_project.py`: repeatable environment, page, fault, server, full-suite, artifact-gate and preservation verification with optional Docker execution.
- `tests/test_deployment.py`: regression coverage for these changes. No tests were disabled.

## Blocked Docker checks

`where.exe docker` found no executable; `docker version` was unavailable, and `C:/Program Files/Docker/Docker/resources/bin/docker.exe` was absent. Therefore these checks were **not executed**: image build, container startup, published container port 8501, container health status, native imports/predictions inside Linux, and installed-package inspection inside the image.

Static COPY/context mapping found every required source, legacy artifact, corrected artifact, manifest and comparison input. Runtime requirements remain exactly pinned. This confirms the recipe inputs, **not** a built image. The `python:3.13-slim` base tag remains unpinned by digest; no image platform or patch version was observed here.

## Reproduce

```powershell
..\.venv\Scripts\python.exe -B scripts/verify_project.py --out-dir verification/new-check
```

Use a new output directory outside saved data/models/reports. `verification.json`, `commands.json`, `pytest.xml`, logs and the pre-verification inventory provide the machine-readable evidence. Linux container verification is the remaining deployment blocker; cloud hosting and operational service verification were not performed.
