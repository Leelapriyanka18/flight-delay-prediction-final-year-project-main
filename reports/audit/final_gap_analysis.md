# Final gap analysis

## Audit result

The final evidence pass found and corrected a NOAA visibility parser defect. VIS is reported as distance in meters; the previous shared numeric cutoff discarded valid large distances such as 16,093 m along with missing values. The corrected parser treats the VIS `999999` sentinel separately. Regression coverage includes valid conversion, missing sentinels, and end-to-end weather-row parsing. See `visibility_coverage_investigation.md`.

## Final cohort and method

- BTS Q1 2024 selected flights: 313,597; weather-joined complete cohort: 313,584 (99.996%); 13 have no eligible complete match.
- NOAA processed observations: 20,673; 19,992 contain all four model weather fields.
- Both systems use the same chronological train/validation/test cohort. Weather matches are backward-only at scheduled departure minus 60 minutes, with maximum age six hours.
- Feature/model/threshold selection uses validation only. Test period: March 18â€“31, 2024 (51,468 flights). No future weather features are used.
- External later-period validation was not executed: additional BTS/NOAA source acquisition could not connect in this environment. `src/real_data/external_validation.py` supports frozen paired evaluation when later-period data are supplied.

## Selected test results

Flight-only XGBoost threshold 0.23: F1 0.3912, ROC-AUC 0.6434, PR-AUC 0.3225, Brier 0.1758.

Flight-plus-weather XGBoost threshold 0.21: F1 0.4223, ROC-AUC 0.6900, PR-AUC 0.3770, Brier 0.1612. Paired weather-minus-flight-only differences and 95% bootstrap intervals are in `model_difference_significance_report.md` and `../results/real/paired_model_difference_bootstrap.csv`. Weather recall is lower by 0.0792 (95% CI âˆ’0.0859 to âˆ’0.0735); do not describe the result as uniformly better.

## Verification and limits

- Test suite: 40 passed, 0 failed, 0 skipped, 0 warnings. The joblib/NumPy deprecation warning was resolved by aligning the pin to joblib 1.6.0 and adding a warnings-as-errors artifact-load regression test.
- Streamlit health smoke and quality gate passed. Docker was unavailable and is not verified.
- The frozen model uses historical observations as weather proxies, not archived forecasts; probabilities remain uncalibrated. Evidence is limited to one quarter and six airports. No leakage-safe new feature variant or later-period evaluation was completed.
- Final status: **ACADEMIC PROJECT — COMPLETE WITH DOCUMENTED EXTERNAL VALIDATION LIMITATION** as a research implementation; later-period empirical validation remains unexecuted.

## Evidence

See `../results/real/experiment_manifest.json`, `../results/real/split_report.json`, `../results/real/flight_only_vs_weather.csv`, `../results/real/test_metric_confidence_intervals.csv`, `../results/real/paired_model_difference_bootstrap.csv`, `../results/real/weather_coverage_analysis.json`, and `../results/real/final_quality_gate.json`.


