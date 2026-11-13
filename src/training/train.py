"""End-to-end reproducible training and evaluation for the synthetic demo."""

import os
import json
import pandas as pd
import numpy as np
import hashlib
import platform
from datetime import datetime, timezone
import sklearn

from src.data_generator import generate_datasets
from src.data_processing.cleaner import clean_flight_data, clean_weather_data
from src.weather.integrator import integrate_flight_weather
from src.models.baseline import train_baseline_models
from src.models.proposed import train_proposed_models
from src.evaluation.metrics import (
    plot_confusion_matrix, plot_roc_curves, plot_precision_recall_curves,
    plot_feature_importance, plot_baseline_vs_proposed
)
from src.feature_engineering.pipeline import chronological_split

def run_end_to_end_training():
    print("=" * 70)
    print("FLIGHT DELAY PREDICTION -- END-TO-END ML PIPELINE EXECUTION")
    print("=" * 70)
    
    raw_dir = "data/raw"
    flights_file = os.path.join(raw_dir, "flight_data.csv")
    weather_file = os.path.join(raw_dir, "weather_data.csv")
    
    # 1. Ensure Data Availability
    if not os.path.exists(flights_file) or not os.path.exists(weather_file):
        print("Data files missing. Generating fresh raw datasets...")
        generate_datasets(output_dir=raw_dir)
        
    print("\n[STEP 1] Loading Raw Datasets...")
    df_flights_raw = pd.read_csv(flights_file)
    df_weather_raw = pd.read_csv(weather_file)
    
    print(f" Raw Flights: {df_flights_raw.shape}")
    print(f" Raw Weather: {df_weather_raw.shape}")
    
    # 2. Preprocessing & Cleaning
    print("\n[STEP 2] Preprocessing & Data Cleaning...")
    df_flights_clean = clean_flight_data(df_flights_raw)
    df_weather_clean = clean_weather_data(df_weather_raw)
    
    # Save cleaned processed datasets
    processed_dir = "data/processed"
    os.makedirs(processed_dir, exist_ok=True)
    
    # 3. Weather Integration
    print("\n[STEP 3] Integrating Flight + Weather Data...")
    final_dir = os.path.join("reports", "results", "final")
    os.makedirs(final_dir, exist_ok=True)
    df_merged = integrate_flight_weather(
        df_flights_clean, df_weather_clean,
        report_path=os.path.join(final_dir, "weather_integration_report.json"))
    merged_path = os.path.join(processed_dir, "merged_flight_weather.csv")
    df_merged.to_csv(merged_path, index=False)
    print(f" Merged Dataset saved -> {merged_path} ({df_merged.shape})")
    
    # 4. Existing Baseline Training (Flight Data Only)
    print("\n[STEP 4] Training Existing Baseline Models (Flight Features Only)...")
    baseline_results, baseline_pipes, (X_base_test, y_base_test) = train_baseline_models(df_flights_clean)
    
    # 5. Proposed Training (Flight + Weather + training-only oversampling)
    print("\n[STEP 5] Training Proposed Models (Flight + Weather + RandomOverSampler)...")
    proposed_results, best_artifact, (X_prop_test, y_prop_test, feature_names) = train_proposed_models(df_merged)
    
    # 6. Evaluation & Results Compilation
    print("\n[STEP 6] Compiling Evaluation Metrics & Visualizations...")
    
    comparison_rows = []
    
    # Aggregate baseline metrics
    for b_name, b_res in baseline_results.items():
        m = b_res['metrics']
        for metric_name, val in m.items():
            if val is not None:
                comparison_rows.append({
                    "Model": b_name,
                    "Pipeline": "Existing Baseline (Flight Only)",
                    "Metric": metric_name,
                    "Value": val
                })
                
    # Aggregate proposed metrics
    for p_name, p_res in proposed_results.items():
        m = p_res['metrics']
        for metric_name, val in m.items():
            if val is not None:
                comparison_rows.append({
                    "Model": p_name,
                    "Pipeline": "Proposed System (Flight + Weather)",
                    "Metric": metric_name,
                    "Value": val
                })

    metrics_dir = final_dir
    os.makedirs(metrics_dir, exist_ok=True)
    
    comp_csv_path = os.path.join(metrics_dir, "model_comparison.csv")
    df_comp = pd.DataFrame(comparison_rows)
    wide_rows = []
    for name, result in [*baseline_results.items(), *proposed_results.items()]:
        is_base = name in baseline_results
        wide_rows.append({"Model": name, "Feature Set": "Flight only" if is_base else "Flight + weather",
                          **result["metrics"], "Threshold": 0.5,
                          "Test Records": len(result["y_test"])})
    pd.DataFrame(wide_rows).to_csv(comp_csv_path, index=False)
    print(f" Comparison summary saved -> {comp_csv_path}")
    
    # Save full JSON report
    all_metrics_report = {
        "Baseline_Models": {name: res['metrics'] for name, res in baseline_results.items()},
        "Proposed_Models": {name: res['metrics'] for name, res in proposed_results.items()},
        "Best_Proposed_Model": best_artifact['best_model_name']
    }
    
    json_path = os.path.join(metrics_dir, "evaluation_metrics.json")
    with open(json_path, 'w') as f:
        json.dump(all_metrics_report, f, indent=4)
        
    # 7. Generate Figures
    fig_dir = final_dir
    os.makedirs(fig_dir, exist_ok=True)
    
    # Select best baseline and best proposed for side-by-side plots
    best_base_name = max(baseline_results.keys(), key=lambda k: baseline_results[k]['validation_metrics']['F1-Score'])
    best_prop_name = best_artifact['best_model_name']
    
    print(f"\nBest Baseline Model: {best_base_name} (F1: {baseline_results[best_base_name]['metrics']['F1-Score']})")
    print(f"Best Proposed Model: {best_prop_name} (F1: {proposed_results[best_prop_name]['metrics']['F1-Score']})")
    
    # Confusion Matrices
    plot_confusion_matrix(
        baseline_results[best_base_name]['y_test'],
        baseline_results[best_base_name]['y_pred'],
        best_base_name,
        os.path.join(fig_dir, "confusion_matrix_baseline.png")
    )
    
    plot_confusion_matrix(
        proposed_results[best_prop_name]['y_test'],
        proposed_results[best_prop_name]['y_pred'],
        best_prop_name,
        os.path.join(fig_dir, "confusion_matrix_proposed.png")
    )
    
    # Combined ROC curves
    roc_data = {
        best_base_name: (baseline_results[best_base_name]['y_test'], baseline_results[best_base_name]['y_prob']),
        best_prop_name: (proposed_results[best_prop_name]['y_test'], proposed_results[best_prop_name]['y_prob'])
    }
    plot_roc_curves(roc_data, os.path.join(fig_dir, "roc_curve.png"))
    plot_precision_recall_curves(roc_data, os.path.join(fig_dir, "precision_recall_curve.png"))
    
    # Feature Importance Plot
    best_model_obj = best_artifact['model']
    if hasattr(best_model_obj, "feature_importances_"):
        importances = best_model_obj.feature_importances_
        plot_feature_importance(
            feature_names, importances,
            f"Feature Importance -- {best_prop_name}",
            os.path.join(fig_dir, "feature_importance.png")
        )
        
    # Baseline vs Proposed Bar Chart
    df_best_comp = pd.DataFrame([
        {"Metric": m, "Value": v, "Pipeline": "Existing Baseline"}
        for m, v in baseline_results[best_base_name]['metrics'].items()
    ] + [
        {"Metric": m, "Value": v, "Pipeline": "Proposed (Weather Integrated)"}
        for m, v in proposed_results[best_prop_name]['metrics'].items()
    ])
    plot_baseline_vs_proposed(df_best_comp, os.path.join(fig_dir, "baseline_vs_proposed.png"))

    split_train, split_validation, split_test, split_meta = chronological_split(df_merged)
    with open(os.path.join(final_dir, "split_report.json"), "w", encoding="utf-8") as f:
        json.dump({**split_meta, "train_records": len(split_train), "validation_records": len(split_validation), "test_records": len(split_test),
                   "train_target_distribution": split_train["is_delayed"].value_counts().sort_index().to_dict(),
                   "validation_target_distribution": split_validation["is_delayed"].value_counts().sort_index().to_dict(),
                   "test_target_distribution": split_test["is_delayed"].value_counts().sort_index().to_dict()}, f, indent=2)
    with open(os.path.join(final_dir, "validation_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"baseline": {k: v["validation_metrics"] for k, v in baseline_results.items()},
                   "proposed": {k: v["validation_metrics"] for k, v in proposed_results.items()}}, f, indent=2)
    feature_audit = []
    for name, source, meaning, allowed, risk in [
        ("carrier", "scheduled flight record", "Operating carrier", "YES", "Low"),
        ("origin_airport", "scheduled flight record", "Departure airport", "YES", "Low"),
        ("destination_airport", "scheduled flight record", "Arrival airport", "YES", "Low"),
        ("scheduled_dep_hour", "scheduled flight record", "Planned departure hour", "YES", "Low"),
        ("scheduled_arr_hour", "scheduled flight record", "Planned arrival hour", "YES", "Low"),
        ("distance_km", "scheduled flight record", "Scheduled route distance", "YES", "Low"),
        ("scheduled_elapsed_time_min", "scheduled flight record", "Planned flight duration", "YES", "Low"),
        ("flight_date temporal features", "scheduled flight date", "Calendar month, day, season, weekday, peak hour", "YES", "Low"),
        ("prior airport/carrier rates", "earlier dates only", "Historical delay frequencies", "YES", "Controlled by date-ordered encoding"),
        ("weather fields", "hourly origin airport observation", "Weather at scheduled origin hour", "YES*", "Must be forecast or known before departure in real use"),
        ("dep_delay_min / is_delayed", "observed departure outcome", "Delay and target label", "NO as predictor", "Target only; excluded from feature columns"),
        ("arrival delay / actual arrival time", "post-departure outcome", "Observed arrival performance", "NO", "Not present in predictors"),
        ("cancellation / post-departure status", "operational outcome", "After scheduling or departure", "NO", "Not present in predictors"),
        ("future aggregates", "future flight outcomes", "Statistics using current/future labels", "NO", "Prohibited; only strictly prior history used"),
        ("weather observed after departure", "future observation", "Weather unavailable at decision time", "NO", "Use point-in-time forecast in any real deployment"),
    ]:
        feature_audit.append({"feature": name, "source": source, "meaning": meaning,
                              "available_before_departure": allowed, "allowed_for_prediction": allowed.startswith("YES"),
                              "leakage_risk": risk})
    with open(os.path.join(final_dir, "feature_audit.json"), "w", encoding="utf-8") as f:
        json.dump(feature_audit, f, indent=2)
    with open(flights_file, "rb") as f:
        data_hash = hashlib.sha256(f.read()).hexdigest()
    manifest = {
        "experiment_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_status": "Synthetic demonstration data; not historical airline data",
        "flight_records": len(df_flights_clean), "weather_records": len(df_weather_clean),
        "merged_records": len(df_merged), "flight_date_min": str(df_merged.flight_date.min()),
        "flight_date_max": str(df_merged.flight_date.max()), "flight_data_sha256": data_hash,
        "target_distribution": df_merged["is_delayed"].value_counts().sort_index().to_dict(),
        "target_definition": "dep_delay_min >= 15", "random_seed": 42,
        "python_version": platform.python_version(), "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__, "split": split_meta,
        "balancing": "RandomOverSampler applied to both model training partitions only; validation/test are untouched",
        "hyperparameter_tuning": "Not performed; fixed documented estimator parameters",
        "selected_model": best_artifact["best_model_name"],
        "selected_model_parameters": best_artifact["best_model_params"],
        "decision_threshold": 0.5, "model_version": "1.0.0",
    }
    with open(os.path.join(final_dir, "experiment_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    
    print("\n" + "=" * 70)
    print(" SUMMARY COMPARISON RESULTS")
    print("=" * 70)
    pivoted = df_best_comp.pivot(index='Metric', columns='Pipeline', values='Value')
    print(pivoted.to_string())
    print("=" * 70)
    print("END-TO-END TRAINING COMPLETE!")

if __name__ == "__main__":
    run_end_to_end_training()
