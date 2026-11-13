# Entire Project Audit Report

**Audit date:** 2026-10-03  
**Final status:** ACADEMIC PROJECT — COMPLETE WITH DOCUMENTED EXTERNAL VALIDATION LIMITATION

## Executive summary

The audit found a NOAA VIS parser defect that caused valid distance values to be discarded as missing. The parser was fixed, a regression test added, and the real cohort, models, thresholds, metrics, paired uncertainty, and plots regenerated. The corrected experiment covers Q1 2024 BTS/NOAA data for six airports. It is not a deployment or independent temporal validation.

## Data and weather audit

BTS processing selected 313,597 flights. NOAA yielded 20,673 unique processed observations; 19,992 have all four model weather fields. The point-in-time join matched 313,584 flights (99.996%), leaving 13 unmatched. Weather observations are joined from the same station at or before scheduled departure minus 60 minutes and are at most six hours old. The VIS parser investigation gives raw-to-valid filtering counts and documents the old 19.93% result as superseded.

## Leakage and evaluation

Post-flight outcome fields are excluded from model predictors. Splits are chronological: training January 1â€“March 3 (211,644), validation March 4â€“17 (50,472), and test March 18â€“31 (51,468). Model and threshold selection are validation-only; final thresholds are 0.23 flight-only and 0.21 flight-plus-weather. Both selected systems use the same cohort. Test results are reported in the comparison CSV and bootstrap interval artifacts.

Weather XGBoost test metrics: accuracy 0.5212, precision 0.2870, recall 0.7989, F1 0.4223, ROC-AUC 0.6900, PR-AUC 0.3770, Brier 0.1612. Compared with flight-only, several metrics improve while recall decreases. This single Q1 test period does not establish generalization. Weather inputs are historical observations rather than archived forecasts, and probabilities remain uncalibrated.

## Engineering and test audit

- Tests: 40 passed, 0 failed, 0 skipped, 0 warnings. The prior joblib/NumPy deprecation warnings were fixed by pinning joblib 1.6.0 and adding an artifact-load warnings-as-errors regression test.
- Quality gate and Streamlit AppTest/server health checks passed. The gate records matching dataset/source hashes, the frozen selected model and threshold, an uncalibrated probability label, and no project ZIP control.
- Docker is unavailable and was not verified. No broad commercial secret-scanning tool was run.
- Network source checks could not connect; no later-period data were acquired. The frozen external validation runner is documented but not executed.
- During this final review shell, Python, Docker, and Git executables were unavailable; prior test/app results are persisted evidence and were not rerun.
- No additional leakage-safe feature variant was developed in this pass.

## Remaining limitations

Evidence is limited to one quarter and six airports. Complete-case matching may introduce selection bias, NOAA observations do not represent archived forecasts, no later independent period was evaluated, probabilities are uncalibrated, and no production hosting, monitoring, or operational integration is implemented.

See `final_gap_analysis.md`, `test_report.md`, `temporal_validation_report.md`, `visibility_coverage_investigation.md`, `model_difference_significance_report.md`, and the machine-readable artifacts under `../results/real/`.


