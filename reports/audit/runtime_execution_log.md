# Runtime Execution Log

Date: 2026-10-03 (Asia/Calcutta)
Operating system: Windows (PowerShell)
Workspace: Flight_Delay_Prediction_Demo_Project

## Environment and commands

| Check / command | Result | Evidence |
|---|---|---|
| `python --version` | BLOCKED, command not recognized (PowerShell exit 1) | Current shell has no `python` command |
| `Get-Command python, python3, python3.13, py, uv, conda, mamba, pytest, streamlit, docker, git` | No commands found | Alternate Python/package/test/app/container/source-control runtimes unavailable on PATH |
| Check common Python 3.13 and project `.venv` paths | Not found | `C:\Python313`, `C:\Program Files\Python313`, user Python313, `.venv\Scripts\python.exe` |
| Repository reconnaissance | Completed | README, requirements, deployment/data docs, source/test trees, data, model, report artifacts inspected |
| `Get-FileHash models/real_flight_weather.joblib -Algorithm SHA256` | PASS (hash computed) | `0E3866BCDB1C220F006E83B6B2F7D6228CC52460315DFA68607BE4D6B1DCEA6B` |
| `Get-FileHash data/real/processed/flights_with_weather.csv -Algorithm SHA256` | PASS (hash computed) | `46E3245726177EA4482DFE5DE8F155D4F98D7F43149523D6E32549E3472F43D6`, matches experiment manifest |
| Pipeline, model deserialization/inference, pytest, Streamlit launch, Docker build/run | BLOCKED; not executed in this shell | Required runtimes are unavailable; no fresh runtime success is claimed |

## Persisted project execution evidence inspected (not rerun here)

- `reports/audit/test_report.md`: records Python 3.13.7 / pytest 9.1.1 and 40 passed, 0 failed, 0 skipped, 0 warnings in 9.52 seconds.
- `reports/results/real/experiment_manifest.json`: records successful Q1 2024 data/model run, source versions, date splits, model/threshold selection, and artifact/data hashes.
- `reports/results/real/streamlit_server_smoke.json`: records prior Streamlit health response `ok` and clean stop. This is persisted prior evidence, not a current launch.
- `reports/results/real/model_artifact_manifest.json`: expected model schema, features, threshold, and artifact hash; prior gate reported deserialization passed. Only file presence/hash were checked in this shell.
- `reports/results/real/final_model_comparison.csv`, `split_report.json`, weather/statistical audit files: previously generated experiment evidence; metrics below are attributed to these files, not this session's execution.

## Data and outputs

Raw BTS January–March 2024 ZIPs, six NOAA station CSVs, NOAA station metadata, processed flight/weather CSVs, three model artifacts, and real-result/audit artifacts are present. The recorded shared model cohort contains 313,584 flights; current SHA-256 matches its experiment manifest. No later-period validation cohort was found in the documented inventory. This session generated/updated only audit documentation and the machine-readable gate; it did not regenerate data, metrics, models, plots, or application outputs.

## Failures, fixes, reruns

The `python --version` attempt failed because `python` is absent; no alternate Python runtime or package manager was found. Runtime commands could not be attempted or rerun. No source-code fix was indicated or applied in this session. Existing test and smoke reports document prior project fixes, including the NOAA visibility sentinel parser correction; see `reports/audit/visibility_coverage_investigation.md`.

## Final status

PASS WITH LIMITATIONS for repository evidence and artifact hash inspection. Current-session runtime verification is BLOCKED by the missing Python toolchain; Docker and independent later-period validation are also unavailable/unexecuted. No current-session claim is made that training, tests, artifact loading/inference, or Streamlit ran successfully.
