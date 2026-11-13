# Test and Quality-Gate Report

## Final verification (2026-10-03)

- Command: `python -m pytest -W default -rw`
- Environment: Python 3.13.7, pytest 9.1.1, Windows.
- Result: **40 passed, 0 failed, 0 skipped, 0 warnings** in 9.52 seconds.
- Coverage includes the NOAA VIS `016093` to 16.093 km regression and the `999999` sentinel, point-in-time weather cutoffs, chronological splits, leakage checks, model predictions, invalid/extreme inputs, Streamlit flows, and project ZIP removal.
- A new regression test loads the real model artifact with `DeprecationWarning` treated as an error.

## Warning investigation and fix

The previous 18 warnings all came from `joblib/numpy_pickle.py:207`, where joblib 1.5.2 assigned a NumPy array's shape during deserialization. NumPy 2.5 deprecated that operation. Joblib 1.6.0 fixes the NumPy 2.5 compatibility issue; `requirements.txt` now pins 1.6.0. The full suite and warnings-as-errors artifact-load test now pass without warnings. No warning suppression was added.

## Engineering verification

- Quality gate: passed for 313,584 records; joined-data and raw-source hashes match their manifests; selected artifact metrics and threshold match the saved result files.
- Streamlit AppTest prediction/results flows: passed. Standalone server health endpoint: `ok`.
- Docker: not verified; Docker is unavailable in this environment.
- Later-period BTS/NOAA external validation: not executed. Source HEAD requests failed during connection setup; see `temporal_validation_report.md`.
