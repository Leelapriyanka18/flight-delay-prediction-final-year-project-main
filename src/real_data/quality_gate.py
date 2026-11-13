"""Read-only integrity, saved-evidence, metrics and inference checks.

Run with python -B -m src.real_data.quality_gate to suppress interpreter caches.
UI and live-server checks are separate tests; this command never claims to run them.
"""
from __future__ import annotations

import hashlib
import json
from src.real_data.integrity import require, verify_csv, describe_bytes
from pathlib import Path

import numpy as np
import pandas as pd


def run(experiment_dir=None):
    if experiment_dir is not None:
        from src.real_data.verify_protocol_v2 import run as verify_experiment
        return verify_experiment(experiment_dir)
    import joblib
    from src.prediction.predict import FlightDelayPredictor

    manifest_path = Path("reports/results/real/experiment_manifest.json")
    metrics_path = Path("reports/results/real/flight_only_vs_weather.csv")
    metrics_json_path = Path("reports/results/real/evaluation_metrics.json")
    data_path = Path("data/real/processed/flights_with_weather.csv")
    artifact_path = Path("models/real_flight_weather.joblib")
    server_smoke_path = Path("reports/results/real/streamlit_server_smoke.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    server_smoke = json.loads(server_smoke_path.read_text(encoding="utf-8"))
    require(server_smoke['status'] == 'passed' and server_smoke['health_response'] == 'ok', "Quality gate check failed: server_smoke['status'] == 'passed' and server_smoke['health_response'] == 'ok'")
    artifact = joblib.load(artifact_path)
    metrics = pd.read_csv(metrics_path)
    metrics_json = pd.read_json(metrics_json_path)
    contract = json.loads(Path("reports/results/real/dataset_integrity_contract.json").read_text(encoding="utf-8"))
    require(contract["historical_manifest_sha256"] == hashlib.sha256(manifest_path.read_bytes()).hexdigest(), "Historical manifest bytes changed")
    require(contract["historical_dataset_sha256"] == manifest["joined_dataset_sha256"], "Historical dataset hash changed")
    observed = verify_csv(data_path, contract)
    require(observed["sha256"] == contract["current_artifact_sha256"], "Current artifact differs from declared current representation")
    historical = describe_bytes(data_path.read_bytes().replace(b'\n', b'\r\n'))
    require(observed['line_ending'] == 'LF', 'Current artifact must retain LF serialization')
    require(historical['sha256'] == contract['historical_dataset_sha256'], 'Historical CRLF reconstruction hash mismatch')
    require(historical['ordered_cells_sha256'] == observed['ordered_cells_sha256'], 'Historical representation changes ordered cell values')
    require(len(pd.read_csv(data_path)) == manifest['records'], 'Dataset record count mismatch')
    require(len(metrics_json) == len(metrics), 'JSON/CSV evaluation row count mismatch')
    for field in ("accuracy", "precision", "recall", "f1", "specificity", "true_negatives", "false_positives", "false_negatives", "true_positives", "roc_auc", "pr_auc", "balanced_accuracy", "mcc", "brier_score", "threshold"):
        require(np.allclose(metrics[field].to_numpy(), metrics_json[field].to_numpy(), atol=1e-09), f'JSON/CSV metrics mismatch: {field}')
    source = json.loads(Path("data/real/processed/source_manifest.json").read_text(encoding="utf-8"))
    source_files = source["bts_archives"] + source["noaa_station_files"] + [source["noaa_station_history"]]
    for record in source_files:
        source_file = Path(record["path"])
        require(hashlib.sha256(source_file.read_bytes()).hexdigest() == record['sha256'], f'Source hash mismatch: {source_file}')
    selected = metrics[(metrics.model == artifact["model_name"]) & (metrics.system == artifact["system"])].iloc[0]
    majority = metrics[metrics.model == "Majority-Class Baseline"]
    require(len(majority) == 1 and float(majority.iloc[0].threshold) == 0.5, 'Quality gate check failed: len(majority) == 1 and float(majority.iloc[0].threshold) == 0.5')
    require(float(majority.iloc[0].recall) == 0 and float(majority.iloc[0].f1) == 0, 'Quality gate check failed: float(majority.iloc[0].recall) == 0 and float(majority.iloc[0].f1) == 0')
    for field in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "balanced_accuracy", "mcc", "brier_score"):
        require(np.isclose(float(selected[field]), float(artifact['test_metrics'][field]), atol=1e-12), f'Metric mismatch: {field}')
    require(np.isclose(float(selected.threshold), artifact['threshold'], atol=1e-12), "Quality gate check failed: np.isclose(float(selected.threshold), artifact['threshold'], atol=1e-12)")
    # Check available legacy diagnostics without migrating or rewriting artifacts.
    for field in ("specificity", "true_negatives", "false_positives", "false_negatives", "true_positives"):
        if field in artifact["test_metrics"]:
            require(np.isclose(float(selected[field]), float(artifact['test_metrics'][field]), atol=1e-12), f'Metric mismatch: {field}')
    require(artifact['features_numeric'] + artifact['features_categorical'] == ['scheduled_dep_hour', 'scheduled_arr_hour', 'distance_km', 'scheduled_elapsed_time_min', 'month', 'day', 'day_of_week', 'is_weekend', 'season', 'is_peak_hour', 'temperature_c', 'humidity_pct', 'wind_speed_kmh', 'visibility_km', 'carrier', 'origin_airport', 'destination_airport'], "Quality gate check failed: artifact['features_numeric'] + artifact['features_categorical'] == ['scheduled_dep_hour', 'scheduled_arr_hour', 'distance_km', 'scheduled_elapsed_time_min', 'month', 'day', 'day_of_week', 'is_weekend', 'season', 'is_peak_hour', 'temperature_c', 'humidity_pct', 'wind_speed_kmh', 'visibility_km', 'carrier', 'origin_airport', 'destination_airport']")

    predictor = FlightDelayPredictor(str(artifact_path))
    query = {"carrier":"DL", "origin_airport":"ATL", "destination_airport":"ORD", "flight_date":"2024-03-20",
        "scheduled_dep_hour":17, "scheduled_arr_hour":19, "distance_km":1180, "scheduled_elapsed_time_min":120,
        "temperature_c":12, "humidity_pct":55, "wind_speed_kmh":14, "visibility_km":10}
    prediction = predictor.predict_single(query)
    require(prediction['prediction'] in {'ON TIME', 'DELAYED'} and 0 <= prediction['delay_probability'] <= 1, "Quality gate check failed: prediction['prediction'] in {'ON TIME', 'DELAYED'} and 0 <= prediction['delay_probability'] <= 1")
    invalid_checks = 0
    for invalid in ({**query, "humidity_pct": 101}, {**query, "wind_speed_kmh": float("nan")},
                    {key:value for key,value in query.items() if key != "visibility_km"}):
        try:
            predictor.predict_single(invalid)
        except ValueError:
            invalid_checks += 1
    require(invalid_checks == 3, 'Quality gate check failed: invalid_checks == 3')

    result = {"status": "passed", "dataset_sha256_matches_manifest": False,
        "historical_hash_relationship_verified": True,
        "dataset_integrity_contract": "passed", "current_dataset_sha256": observed["sha256"],
        "historical_dataset_sha256": contract["historical_dataset_sha256"],
        "serialization": {k: observed[k] for k in
            ("encoding", "bom", "delimiter", "line_ending", "final_newline")},
        "raw_source_hashes_match": True, "records": observed["records"],
        "selected_model": artifact["model_name"], "majority_baseline_present": True,
        "artifact_threshold": artifact["threshold"],
        "metrics_match_comparison_csv_and_json": True, "feature_schema_match": True,
        "valid_prediction": "passed", "invalid_input_checks": invalid_checks,
        "acquisition_executed": False, "streamlit_initial_page": "not_run",
        "streamlit_prediction_page": "not_run", "streamlit_results_page": "not_run",
        "streamlit_server_health_check": "saved_evidence_only; not executed",
        "probability_label": "uncalibrated", "read_only": True}
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir', default=None)
    args = parser.parse_args()
    print(json.dumps(run(args.experiment_dir), indent=2))
