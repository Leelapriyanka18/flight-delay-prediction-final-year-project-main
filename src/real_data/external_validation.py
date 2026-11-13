"""Evaluate saved paired flight-only/weather models on later dates without refitting."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score, confusion_matrix)

from src.real_data.train import FLIGHT_CAT, FLIGHT_NUM, WEATHER_NUM, _prepare


def _scores(y, p, threshold):
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": float(accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
            "pr_auc": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else None,
            "mcc": float(matthews_corrcoef(y, pred)) if len(np.unique(pred)) == 2 else 0.0,
            "brier_score": float(brier_score_loss(y, p)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def run(data_path, flight_model_path="models/real_flight_only.joblib",
        weather_model_path="models/real_flight_weather.joblib",
        output_dir="reports/results/external_temporal", n_boot=2000, seed=42):
    frame = _prepare(pd.read_csv(data_path))
    flight_model, weather_model = joblib.load(flight_model_path), joblib.load(weather_model_path)
    if flight_model.get("system") != "flight_only" or weather_model.get("system") != "flight_plus_weather":
        raise ValueError("Expected separately saved flight-only and flight-plus-weather artifacts")
    def training_end(artifact):
        value = artifact.get("dataset_max_date")
        if value is None:
            value = pd.to_datetime(pd.read_csv(artifact["dataset_path"], usecols=["flight_date"]).flight_date).max()
        return pd.Timestamp(value)
    max_train_date = max(training_end(flight_model), training_end(weather_model))
    dates = pd.to_datetime(frame.flight_date)
    if dates.min() <= max_train_date:
        raise ValueError(f"External dates must be strictly later than frozen training data ({max_train_date.date()})")
    if not (pd.to_datetime(frame.weather_timestamp_utc) <= pd.to_datetime(frame.prediction_timestamp_utc)).all():
        raise ValueError("External cohort contains future weather")
    ages = (pd.to_datetime(frame.prediction_timestamp_utc) - pd.to_datetime(frame.weather_timestamp_utc)).dt.total_seconds() / 60
    if ages.lt(0).any() or ages.gt(360).any():
        raise ValueError("External cohort violates the 0–360 minute weather-age rule")

    y = frame.is_delayed.astype(int).to_numpy()
    x_flight = frame[FLIGHT_NUM + FLIGHT_CAT]
    x_weather = frame[FLIGHT_NUM + WEATHER_NUM + FLIGHT_CAT]
    predictions = {
        "flight_only": flight_model["pipeline"].predict_proba(x_flight)[:, 1],
        "flight_plus_weather": weather_model["pipeline"].predict_proba(x_weather)[:, 1],
    }
    thresholds = {"flight_only": float(flight_model["threshold"]),
                  "flight_plus_weather": float(weather_model["threshold"])}
    rng = np.random.default_rng(seed)
    metrics = sorted(_scores(y, predictions["flight_only"], thresholds["flight_only"]))
    metrics = [m for m in metrics if m not in {"tn", "fp", "fn", "tp"}]
    boot = {system: {metric: [] for metric in metrics} for system in predictions}
    paired = {metric: [] for metric in metrics}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        yb = y[idx]
        for system in predictions:
            result = _scores(yb, predictions[system][idx], thresholds[system])
            for metric in metrics:
                if result[metric] is not None:
                    boot[system][metric].append(result[metric])
        a = _scores(yb, predictions["flight_only"][idx], thresholds["flight_only"])
        b = _scores(yb, predictions["flight_plus_weather"][idx], thresholds["flight_plus_weather"])
        for metric in metrics:
            if a[metric] is not None and b[metric] is not None:
                paired[metric].append(b[metric] - a[metric])

    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    result_rows = []
    for system in predictions:
        point = _scores(y, predictions[system], thresholds[system])
        for metric in metrics:
            values = np.asarray(boot[system][metric], dtype=float)
            result_rows.append({"system": system, "metric": metric, "estimate": point[metric],
                "ci_95_lower": float(np.quantile(values, .025)),
                "ci_95_upper": float(np.quantile(values, .975)), "threshold_frozen": thresholds[system],
                "test_used_for_selection": False})
    pd.DataFrame(result_rows).to_csv(out / "metrics_with_95ci.csv", index=False)
    differences = []
    for metric in metrics:
        point = (_scores(y, predictions["flight_plus_weather"], thresholds["flight_plus_weather"])[metric]
                 - _scores(y, predictions["flight_only"], thresholds["flight_only"])[metric])
        values = np.asarray(paired[metric], dtype=float)
        differences.append({"metric": metric, "weather_minus_flight_only": point,
            "paired_ci_95_lower": float(np.quantile(values, .025)),
            "paired_ci_95_upper": float(np.quantile(values, .975)), "replicates": len(values)})
    pd.DataFrame(differences).to_csv(out / "paired_comparison_with_95ci.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 5)); ax.plot([0, 1], [0, 1], "--", color="gray")
    for system, probability in predictions.items():
        observed, predicted = calibration_curve(y, probability, n_bins=10, strategy="quantile")
        ax.plot(predicted, observed, marker="o", label=f"{system}; Brier={brier_score_loss(y, probability):.3f}")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed delayed fraction",
           title="External-period reliability (models remain uncalibrated)", xlim=(0, 1), ylim=(0, 1))
    ax.legend(); fig.tight_layout(); fig.savefig(out / "reliability.png", dpi=160); plt.close(fig)
    (out / "external_validation.json").write_text(json.dumps({
        "status": "executed", "data_path": str(data_path), "rows": len(frame),
        "date_start": str(dates.min().date()), "date_end": str(dates.max().date()),
        "models_refit": False, "thresholds_changed": False, "thresholds": thresholds,
        "weather_cutoff": "scheduled departure minus 60 minutes; backward only; maximum age 6 hours",
        "bootstrap_replicates": n_boot, "seed": seed,
        "calibration": {system: {"brier_score": brier_score_loss(y, p), "calibrated": False}
                        for system, p in predictions.items()},
    }, indent=2), encoding="utf-8")
    return pd.DataFrame(result_rows), pd.DataFrame(differences)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", required=True, help="Later-period canonical joined CSV")
    parser.add_argument("--flight-model", default="models/real_flight_only.joblib")
    parser.add_argument("--weather-model", default="models/real_flight_weather.joblib")
    parser.add_argument("--out-dir", default="reports/results/external_temporal")
    args = parser.parse_args()
    run(args.data_path, args.flight_model, args.weather_model, args.out_dir)
