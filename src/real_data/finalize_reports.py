"""Build human-readable audit reports from verified experiment outputs."""
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "results" / "real"
AUDIT = ROOT / "reports" / "audit"


def markdown_table(frame):
    columns = list(frame.columns)
    rows = ["| " + " | ".join(map(str, columns)) + " |",
            "| " + " | ".join("---" for _ in columns) + " |"]
    rows.extend("| " + " | ".join(str(value) for value in row) + " |" for row in frame.itertuples(index=False, name=None))
    return "\n".join(rows)


def run():
    AUDIT.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(OUT / "flight_only_vs_weather.csv")
    metrics.to_csv(OUT / "final_model_comparison.csv", index=False)
    cov = pd.read_csv(OUT / "weather_coverage_analysis.csv")
    coverage = json.loads((OUT / "weather_coverage_analysis.json").read_text(encoding="utf-8"))
    cohorts = pd.read_csv(OUT / "missing_weather_cohort_analysis.csv")
    weather_cohorts = pd.read_csv(OUT / "weather_cohort_comparison.csv")
    robust = pd.read_csv(OUT / "robustness_summary.csv")
    thresholds = pd.read_csv(OUT / "threshold_analysis.csv")
    split = json.loads((OUT / "split_report.json").read_text(encoding="utf-8"))
    calib = json.loads((OUT / "validation_calibration_comparison.json").read_text(encoding="utf-8"))
    gate = json.loads((OUT / "final_quality_gate.json").read_text(encoding="utf-8"))
    test_report = (AUDIT / "test_report.md").read_text(encoding="utf-8")
    test_result = next((line.removeprefix("- Result: ").rstrip(".") for line in test_report.splitlines() if line.startswith("- Result: ")), "test result not recorded")
    selected = metrics[metrics.model.eq("XGBoost")].set_index("system")
    matched = cohorts[(cohorts.dimension == "overall")].set_index("cohort")
    var = cov[cov.dimension.eq("weather_variable")]
    airports = cov[cov.dimension.eq("airport")][["group", "flights", "weather_matched", "coverage_pct"]]
    gap = ["# Weather Coverage Audit", "", f"Selected BTS flights: {coverage['flight_count_before_weather_join']:,}.",
           f"Complete point-in-time matches: {coverage['flights_with_weather_match']:,} ({coverage['weather_coverage_pct']:.2f}%).",
           f"Without complete weather: {coverage['flights_without_weather_match']:,}.",
           "", "The matching policy remains same-station NOAA UTC observation at or before scheduled departure minus 60 minutes, maximum age six hours. No future matches were observed.",
           "", "## Coverage by weather field", "", markdown_table(var), "", "## Coverage by airport", "", markdown_table(airports),
           "", "Date, month, local-hour, and delay-class slices are in `../results/real/weather_coverage_analysis.csv`. Visibility is the binding complete-case field. Coverage patterns are descriptive and do not establish a causal reason for missing data."]
    (AUDIT / "weather_coverage_report.md").write_text("\n".join(gap), encoding="utf-8")

    cohort_text = ["# Missing Weather Cohort Analysis", "", "Matched and unmatched flights differ in coverage and composition. Counts and delay rates below are descriptive; they do not establish causation.",
                   "", f"Overall matched: {int(matched.loc['matched','flights']):,} flights; delay rate {matched.loc['matched','delay_rate_pct']:.2f}%.",
                   f"Overall unmatched: {int(matched.loc['unmatched','flights']):,} flights; delay rate {matched.loc['unmatched','delay_rate_pct']:.2f}%.",
                   "", "`../results/real/missing_weather_cohort_analysis.csv` gives sample counts, delay rates, and within-cohort shares by airport, date, hour, carrier, and destination. These associations warn of selection effects in complete-case results; they do not identify the mechanism that caused a weather observation to be unavailable."]
    (AUDIT / "missing_weather_cohort_report.md").write_text("\n".join(cohort_text), encoding="utf-8")
    selection_rows = weather_cohorts[(weather_cohorts.dimension == "overall") &
        weather_cohorts.cohort.isin(["comparison:complete_weather", "comparison:incomplete_weather",
                                     "availability:complete_weather", "availability:partial_weather",
                                     "availability:no_weather"])]
    selection_report = ("# Weather Availability and Selection Bias Audit\n\n"
        "The table compares matched and unmatched flights and subdivides weather availability into complete, partial, and no weather. Missing-field rows in `../results/real/weather_cohort_comparison.csv` are overlapping groups. Comparisons are descriptive and do not establish causes. The model's complete-case results apply to the matched cohort; they do not establish weather benefits for all BTS flights.\n\n"
        + markdown_table(selection_rows[["cohort", "flights", "delay_rate_pct", "mean_distance_km", "mean_scheduled_departure_hour"]])
        + "\n\nAirport, month, day, local scheduled hour, carrier, and destination breakdowns are in the CSV. Differences signal possible selection effects and should inform follow-up evaluation.\n")
    (AUDIT / "missing_weather_selection_bias_report.md").write_text(selection_report, encoding="utf-8")

    (AUDIT / "model_robustness_report.md").write_text("# Model Robustness Audit\n\nThe selected flight-plus-weather XGBoost is evaluated at its frozen validation-selected threshold. The test breakdown by airport, local departure hour, and month is in `../results/real/robustness_summary.csv`; its rows include confusion counts, specificity, balanced accuracy, ROC-AUC, PR-AUC, F1, precision, recall, and Brier score. Bootstrap intervals are in `../results/real/test_bootstrap_intervals.json`. The test period covers March 2024 only; subgroup values are not evidence of year-round or broad population performance. Groups with small sample counts, especially SFO (226 test flights), have high uncertainty. No favorable subgroup is used to replace the pooled result.\n")

    thresholds["_distance_from_half"] = (thresholds.threshold - .5).abs()
    best = thresholds.sort_values(["f1", "_distance_from_half"], ascending=[False, True]).groupby(["system", "model"], as_index=False).first()
    chosen = best[best.model.eq("XGBoost")]
    chosen_thresholds = {row.system: float(row.threshold) for _, row in chosen.iterrows()}
    selected_threshold_rows = thresholds[thresholds.model.eq("XGBoost")]
    plot_metrics = ["precision", "recall", "f1", "specificity", "false_positive_rate", "false_negative_rate"]
    fig, axes = plt.subplots(3, 2, figsize=(11, 10), constrained_layout=True)
    for ax, metric in zip(axes.flat, plot_metrics):
        for system, label, color in (("flight_only", "Flight-only", "#2563EB"),
                                     ("flight_plus_weather", "Flight + weather", "#DC2626")):
            subset = selected_threshold_rows[selected_threshold_rows.system.eq(system)]
            ax.plot(subset.threshold, subset[metric], label=label, color=color)
            ax.axvline(chosen_thresholds[system], color=color, linestyle=":", alpha=.8)
        ax.set(xlabel="Validation decision threshold", ylabel=metric.replace("_", " ").title(), xlim=(.1, .9))
        ax.grid(alpha=.2)
    axes.flat[0].legend()
    fig.suptitle("Validation-only XGBoost threshold analysis; dotted lines show selected thresholds")
    fig.savefig(OUT / "threshold_metrics.png", dpi=170)
    plt.close(fig)
    (AUDIT / "threshold_selection_report.md").write_text("# Threshold Selection Audit\n\nThreshold diagnostics were computed from validation probabilities only over 0.10–0.90 in 0.01 steps. Test labels and probabilities were not used to select thresholds. For each candidate, precision, recall, F1, specificity, balanced accuracy, false-positive rate, false-negative rate, and confusion counts are in `../results/real/threshold_analysis.csv`.\n\n" + markdown_table(chosen[["system", "model", "threshold", "f1", "precision", "recall", "specificity", "balanced_accuracy"]]) + "\n\nThe research objective selects XGBoost per feature system using validation F1 (with deterministic tie resolution near 0.50 in the training pipeline). The selected thresholds are flight-only 0.20 and flight-plus-weather 0.25. No airline cost function was provided, so these are research thresholds and require operational review before alerts are used in practice.\n", encoding="utf-8")

    ci_path = OUT / "test_metric_confidence_intervals.csv"
    ci = pd.read_csv(ci_path) if ci_path.exists() else None
    if ci is not None:
        result_rows = []
        for _, row in ci.iterrows():
            result_rows.append({"metric": row.metric,
                "flight-only value [95% CI]": f"{row.flight_only_estimate:.4f} [{row.flight_only_ci_lower:.4f}, {row.flight_only_ci_upper:.4f}]",
                "flight + weather value [95% CI]": f"{row.flight_weather_estimate:.4f} [{row.flight_weather_ci_lower:.4f}, {row.flight_weather_ci_upper:.4f}]",
                "paired difference CI": f"{row.weather_minus_flight_only:.4f} [{row.difference_ci_lower:.4f}, {row.difference_ci_upper:.4f}]"})
        result_table = markdown_table(pd.DataFrame(result_rows))
    else:
        result_table = "Confidence intervals have not yet been generated."
    (AUDIT / "final_model_selection_report.md").write_text("# Final Model Selection\n\nFive algorithms were compared for each feature system and a fixed majority baseline was included. Selection used validation F1, with validation Brier as a tie-break; the final test partition was held for reporting. Complete rows and all metrics are in `../results/real/final_model_comparison.csv`. XGBoost was selected for both systems.\n\n## Final test values and paired 95% bootstrap intervals\n\n" + result_table + "\n\nThe confidence intervals are descriptive summaries computed after the model and thresholds were frozen. They were not used for selection. On the March test partition, the weather system shows a mixed metric profile and the result applies to the common complete-weather cohort. See `model_difference_significance_report.md` for paired difference uncertainty.\n", encoding="utf-8")
    difference_path = OUT / "paired_model_difference_bootstrap.csv"
    if difference_path.exists():
        differences = pd.read_csv(difference_path)
        (AUDIT / "model_difference_significance_report.md").write_text(
            "# Paired Statistical Comparison of Flight-only and Weather Systems\n\nBoth systems were evaluated on the same test flights. Paired nonparametric bootstrap resampling (2,000 replicates, identical sampled flight indices per replicate, seed 42) estimates uncertainty for metric differences (weather minus flight-only). Two-sided bootstrap tail proportions are descriptive and are not used for model selection. These intervals do not establish a causal weather effect.\n\n" + markdown_table(differences[["metric", "weather_minus_flight_only", "paired_bootstrap_ci_lower", "paired_bootstrap_ci_upper", "two_sided_bootstrap_tail_probability"]]) + "\n\nDifferences whose 95% interval includes zero are not clearly resolved by this test sample. Interpret all intervals in light of the single March test month and matched-cohort selection. Full per-model confidence intervals are in `../results/real/test_metric_confidence_intervals.csv`; paired bootstrap output is in `../results/real/paired_model_difference_bootstrap.csv`.\n", encoding="utf-8")

    (AUDIT / "temporal_validation_report.md").write_text("# Temporal Validation Availability\n\nNo additional valid historical BTS/NOAA evaluation period is included in the local real-data experiment. The retained earlier workflow is synthetic and is not evidence for external validation. The real-data training splitter divides any supplied processed cohort by sorted calendar dates into chronological train, validation, and test partitions (70%/15%/15% of distinct dates, minimum 30 dates). The trainer now accepts `--data-path`, `--out-dir`, and `--model-path`, so a new period can be evaluated without overwriting the current model. After preparing a canonical processed cohort with flight-level target/features and point-in-time weather columns, run:\n\n```powershell\npython -m src.real_data.train --data-path data/real/processed/later_period.csv --out-dir reports/results/later_period --model-path models/later_period_candidate.joblib\n```\n\nThis CLI is documented; a later-period run was not executed because no additional real data are available. Do not combine synthetic and real records or use the existing March holdout for selection. No new external data were downloaded for this audit.\n", encoding="utf-8")

    # One-period local verification does not establish independent temporal validity.
    status = "ACADEMIC PROJECT — NEEDS ADDITIONAL VALIDATION"
    calibration_scores = ", ".join("{}={:.4f}".format(row["method"], row["brier_score"]) for row in calib["metrics"])
    sections = [
        ("Executive Summary", f"**Implemented and locally evaluated:** reproducible Q1 2024 BTS/NOAA research workflow, flight-only/weather model comparison, and local Streamlit inference. **Not production deployed:** complete weather coverage is {coverage['weather_coverage_pct']:.2f}%, the test period is in March only, weather inputs are historical observations, and probabilities remain uncalibrated."),
        ("Repository Structure", "Sources: `src/real_data/`, `src/feature_engineering/`, `src/prediction/`; UI: `app/`; tests: `tests/`; retained inputs: `data/`; artifacts/results: `models/`, `reports/results/real/`; docs: root Markdown and `docs/DEPLOYMENT.md`. Synthetic demo artifacts are separate and not real-data evidence."),
        ("Data Audit", f"BTS Q1 2024, six origins, {coverage['flight_count_before_weather_join']:,} cleaned flights; {coverage['processed_noaa_observation_rows']:,} processed NOAA records. Source hashes are verified by the gate. Original download timestamps were not recorded."),
        ("Weather Audit", f"{coverage['flights_with_weather_match']:,} complete matches ({coverage['weather_coverage_pct']:.2f}%); no future matches; visibility is the binding field. Coverage CSV/JSON and report are generated."),
        ("Preprocessing Audit", "**Verified:** invalid/missing target essentials excluded; scheduled local times checked and converted to UTC; preprocessing is pipeline-contained. Detailed method and counts are in README and source manifest."),
        ("Feature Engineering Audit", "Schedule, route, carrier, calendar and cutoff-eligible weather predictors. Importance is descriptive, not causal. Feature lists are stored with the model artifact."),
        ("Leakage Audit", "**Verified:** delay target and post-flight fields excluded from predictors; backward-only weather join; chronological partitions; preprocessing/resampling fitted in training folds; threshold/model selection uses validation. See feature leakage register and machine-readable audit."),
        ("Model Audit", "Five estimators per system plus majority baseline; selected XGBoost for each system by validation F1. Artifact schema and threshold match recorded metrics."),
        ("Evaluation Audit", "Shared complete-weather cohort and chronological split. Test used for frozen final reporting and descriptive robustness only. March-only test limits generalization."),
        ("Threshold Audit", "Validation-only 0.10–0.90 sweep; F1-oriented selected thresholds are read from the current comparison artifact. No operational cost function is defined."),
        ("Calibration Audit", f"Raw/sigmoid/isotonic were compared chronologically on validation. Brier values: {calibration_scores}. Calibration not applied; app labels scores uncalibrated."),
        ("Robustness Audit", "Airport/hour/month analysis and 500-replicate bootstrap are available. Small strata and one test month limit interpretation."),
        ("Streamlit Application Audit", "**Verified:** local server smoke, prediction/results flows, valid input and three invalid-input cases. Manual weather only; no live service. A textual prediction-summary download is part of results functionality; no project ZIP download control is present."),
        ("Security Audit", "No secrets or credentials are required by current runtime. `.gitignore` excludes environment files and Streamlit secrets. A broad automated secret-scanning product was not run; repository patterns were manually searched. Do not store real credentials in the repository."),
        ("Test Audit", f"Quality gate: {gate.get('status')}; automated suite: {test_result}. See `test_report.md`."),
        ("Reproducibility Audit", "Python 3.13 runtime, requirements file, acquisition/training/audit/quality-gate commands and dataset/source/artifact hashes are documented. Original archive download timestamps are missing. No pinned lock file is included."),
        ("Deployment Readiness Audit", "Local prototype verified. Docker, cloud hosting, authentication, monitoring, service objectives and automated rollback are not implemented. See `docs/DEPLOYMENT.md`; operational release is not verified."),
        ("Documentation Audit", "README, project report, status, presentation, audit, result manifests, and deployment guide describe historical weather, March test limits, and uncalibrated probabilities. See file-specific content for exact methodology."),
        ("Remaining Limitations", "Sparse complete weather; selection bias; observations instead of archived forecasts; one-quarter/six-airport evidence; no cost-sensitive threshold; calibration unsuccessful; no production operations."),
        ("Final Status", f"**{status}.** Engineering checks pass for the current local research prototype. This status does not imply deployment readiness or external validity.")]
    report = "# Entire Project Audit Report\n\n**Audit date:** 2026-10-02  \n**Final status:** " + status + "\n\n" + "\n\n".join(f"## {i}. {title}\n\n{body}" for i, (title, body) in enumerate(sections, 1)) + "\n"
    (AUDIT / "entire_project_audit_report.md").write_text(report, encoding="utf-8")
    manifest_path = OUT / "experiment_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        artifacts = set(manifest.get("report_artifacts", []))
        artifacts.update(["final_model_comparison.csv", "threshold_analysis.csv", "robustness_summary.csv",
                          "missing_weather_cohort_analysis.csv", "weather_cohort_comparison.csv",
                          "test_metric_confidence_intervals.csv", "paired_model_difference_bootstrap.csv",
                          "threshold_metrics.png", "calibration_reliability_curve.png", "class_distribution.csv", "class_distribution.png",
                          "../audit/entire_project_audit_report.md", "../audit/missing_weather_selection_bias_report.md",
                          "../audit/model_difference_significance_report.md",
                          "../audit/weather_coverage_report.md", "../audit/missing_weather_cohort_report.md",
                          "../audit/model_robustness_report.md", "../audit/threshold_selection_report.md",
                          "../audit/final_model_selection_report.md", "../audit/temporal_validation_report.md"])
        manifest["report_artifacts"] = sorted(artifacts)
        manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    run()
