# Project testing and deployment verification

Status: **passed_host_checks_docker_blocked**.

Interpreter: `C:\flight-delay-prediction-final-year-project-main\.venv\Scripts\python.exe`. Python: `3.13.9`. No dependencies installed or versions changed.

Full test totals: `{'tests': 274, 'failures': 0, 'errors': 0, 'skipped': 0}`.

Protected data/models/research: 270 files; unchanged: True.

## Executed commands

```text
C:\flight-delay-prediction-final-year-project-main\.venv\Scripts\python.exe -m pip check
Exit 0; 1.39s; log: pip-check.log
C:\flight-delay-prediction-final-year-project-main\.venv-1\Scripts\python.exe -B -c "import sys,importlib.util,json; print(json.dumps({'python':sys.version,'executable':sys.executable,'available':{n:importlib.util.find_spec(n) is not None for n in ['pandas','numpy','joblib','streamlit','pytest']}}))"
Exit 0; 0.19s; log: alternate-environment.log
C:\flight-delay-prediction-final-year-project-main\.venv\Scripts\python.exe -B -m pytest tests/ -q -p no:cacheprovider --basetemp C:\flight-delay-prediction-final-year-project-main\flight-delay-prediction-final-year-project-main\verification\final-github-20261113\pytest-temp --junitxml C:\flight-delay-prediction-final-year-project-main\flight-delay-prediction-final-year-project-main\verification\final-github-20261113\pytest.xml
Exit 0; 300.12s; log: pytest-full.log
C:\flight-delay-prediction-final-year-project-main\.venv\Scripts\python.exe -B -m src.real_data.quality_gate --experiment-dir C:\flight-delay-prediction-final-year-project-main\flight-delay-prediction-final-year-project-main\reports\results\experiments\full-training-frozen-v2-20261106-run02
Exit 0; 63.5s; log: corrected-model-gate.log
```

## Application and live server

See verification.json for every page, deliberate fault case, model gate and live HTTP health result. application.log contains healthy-page logs; expected_faults.log contains intentional artifact failures. streamlit-server.log records the actual local server startup and shutdown. AppTest executes page code; HTTP health alone does not prove model inference.

## Docker

{'executable': None, 'status': 'blocked', 'reason': 'Docker executable not installed or not available on PATH', 'build': 'blocked', 'container_start': 'blocked', 'container_port_8501': 'blocked', 'container_health': 'blocked', 'dependencies_in_running_image': 'blocked'}

Dockerfile COPY sources, required model/evidence files, native runtime, port and health declaration were inspected statically. Static verification is not an image build or container runtime result. The image contains a build-time artifact/comparison probe; its execution remains unverified when Docker is absent.

The explicit libgomp1 runtime addresses LightGBM native OpenMP requirements on a slim Linux base. Reference: https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html#build-threadless-version-not-recommended .

## Limits

Host verification does not establish Linux container compatibility, cloud deployment or operational reliability. Probabilities remain uncalibrated. Healthy-page warnings and full pytest warning output are retained in the logs. Expected artifact-failure tracebacks are isolated from healthy-page logs.
