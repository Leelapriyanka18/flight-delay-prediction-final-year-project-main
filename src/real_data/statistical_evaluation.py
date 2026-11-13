"""Paired test-set uncertainty for the two frozen XGBoost systems.

The test partition is used only for final descriptive inference. Model settings
and thresholds are read from the already completed validation-based run.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, f1_score, matthews_corrcoef, precision_score, recall_score,
    roc_auc_score, confusion_matrix)

from src.real_data.train import FLIGHT_CAT, FLIGHT_NUM, WEATHER_NUM, _prepare, _split


def _metric_set(y, p, threshold):
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan,
        "pr_auc": average_precision_score(y, p) if len(np.unique(y)) == 2 else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "mcc": matthews_corrcoef(y, pred) if len(np.unique(pred)) == 2 else 0.0,
        "brier_score": brier_score_loss(y, p),
    }


def run(data_path="data/real/processed/flights_with_weather.csv",
        comparison_path="reports/results/real/flight_only_vs_weather.csv",
        output_dir="reports/results/real", n_boot=500, seed=42):
    path, out = Path(data_path), Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame = _prepare(pd.read_csv(path))
    train, val, test, _ = _split(frame)
    comparison = pd.read_csv(comparison_path)
    xgb_rows = comparison[(comparison.model == "XGBoost") & comparison.system.isin(["flight_only", "flight_plus_weather"])]
    if len(xgb_rows) != 2:
        raise ValueError("Frozen XGBoost comparison must contain exactly two feature systems")

    probabilities = {}
    frozen_artifacts = {
        "flight_only": joblib.load("models/real_flight_only.joblib"),
        "flight_plus_weather": joblib.load("models/real_flight_weather.joblib"),
    }
    y = test.is_delayed.astype(int).to_numpy()
    for _, record in xgb_rows.iterrows():
        system = record.system
        weather = WEATHER_NUM if system == "flight_plus_weather" else []
        numeric, categorical = FLIGHT_NUM + weather, FLIGHT_CAT
        pipeline = frozen_artifacts[system]["pipeline"]
        if not np.isclose(float(frozen_artifacts[system]["threshold"]), float(record.threshold), atol=1e-12):
            raise AssertionError(f"Saved {system} artifact threshold differs from validation-selected result")
        probabilities[system] = pipeline.predict_proba(test[numeric + categorical])[:, 1]

    prediction_frame = pd.DataFrame({"flight_id": test.flight_id.to_numpy(), "is_delayed": y,
        "flight_only_probability": probabilities["flight_only"],
        "flight_weather_probability": probabilities["flight_plus_weather"]})
    prediction_frame.to_csv(out / "paired_test_predictions.csv", index=False)
    metrics = ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
               "specificity", "balanced_accuracy", "mcc", "brier_score")
    point = {system: _metric_set(y, probabilities[system], float(row.threshold))
             for system, (_, row) in zip(["flight_only", "flight_plus_weather"],
                  xgb_rows.set_index("system").loc[["flight_only", "flight_plus_weather"]].iterrows())}

    # Verify that fresh train+validation refits reproduce the frozen test rows.
    verify_rows = []
    for system in ("flight_only", "flight_plus_weather"):
        saved = xgb_rows[xgb_rows.system.eq(system)].iloc[0]
        for metric in metrics:
            difference = float(point[system][metric] - saved[metric])
            verify_rows.append({"system": system, "metric": metric,
                "saved_metric": float(saved[metric]), "reproduced_metric": float(point[system][metric]),
                "absolute_difference": abs(difference)})
            if abs(difference) > 2e-5:
                raise AssertionError(f"Reproduced test {system} {metric} differs from frozen result by {difference}")
    pd.DataFrame(verify_rows).to_csv(out / "paired_test_metric_reproduction_check.csv", index=False)

    thresholds = {row.system: float(row.threshold) for _, row in xgb_rows.iterrows()}
    rng = np.random.default_rng(seed)
    boot = {system: {metric: [] for metric in metrics} for system in probabilities}
    delta = {metric: [] for metric in metrics}
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        vals = {system: _metric_set(yb, probabilities[system][idx], thresholds[system]) for system in probabilities}
        for system in probabilities:
            for metric in metrics:
                boot[system][metric].append(vals[system][metric])
        for metric in metrics:
            delta[metric].append(vals["flight_plus_weather"][metric] - vals["flight_only"][metric])

    ci_rows, diff_rows = [], []
    for metric in metrics:
        row = {"metric": metric, "confidence_level": .95, "bootstrap_replicates": n_boot}
        for system, label in (("flight_only", "flight_only"), ("flight_plus_weather", "flight_weather")):
            values = np.asarray(boot[system][metric], dtype=float)
            row[f"{label}_estimate"] = float(point[system][metric])
            row[f"{label}_ci_lower"] = float(np.nanquantile(values, .025))
            row[f"{label}_ci_upper"] = float(np.nanquantile(values, .975))
        differences = np.asarray(delta[metric], dtype=float)
        low, high = np.nanquantile(differences, [.025, .975])
        estimate = float(point["flight_plus_weather"][metric] - point["flight_only"][metric])
        row["weather_minus_flight_only"] = estimate
        row["difference_ci_lower"] = float(low)
        row["difference_ci_upper"] = float(high)
        ci_rows.append(row)
        # Two-sided percentile-bootstrap tail probability; descriptive only.
        p_value = min(1.0, 2 * min(float(np.mean(differences <= 0)), float(np.mean(differences >= 0))))
        diff_rows.append({"metric": metric, "flight_only": float(point["flight_only"][metric]),
            "flight_plus_weather": float(point["flight_plus_weather"][metric]),
            "weather_minus_flight_only": estimate, "paired_bootstrap_ci_lower": float(low),
            "paired_bootstrap_ci_upper": float(high), "two_sided_bootstrap_tail_probability": p_value,
            "confidence_level": .95, "replicates": n_boot, "test_used_for_selection": False})
    pd.DataFrame(ci_rows).to_csv(out / "test_metric_confidence_intervals.csv", index=False)
    pd.DataFrame(diff_rows).to_csv(out / "paired_model_difference_bootstrap.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    for ax, system, title in zip(axes, ("flight_only", "flight_plus_weather"),
                                  ("Flight-only XGBoost", "Flight + weather XGBoost")):
        cm = confusion_matrix(y, probabilities[system] >= thresholds[system], labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        ax.set(title=f"{title}\nthreshold={thresholds[system]:.2f}", xlabel="Predicted class",
               ylabel="Actual class", xticks=[0, 1], yticks=[0, 1], xticklabels=["Not delayed", "Delayed"],
               yticklabels=["Not delayed", "Delayed"])
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, f"{('TN','FP','FN','TP')[i*2+j]}\n{value:,}", ha="center", va="center",
                    color="white" if value > cm.max() * .55 else "black", fontsize=11)
    fig.savefig(out / "final_test_confusion_matrices.png", dpi=180)
    plt.close(fig)
    (out / "statistical_evaluation.json").write_text(json.dumps({
        "method": "Paired nonparametric row bootstrap; both systems resampled on identical flight indices; 95% percentile intervals.",
        "replicates": n_boot, "seed": seed, "test_rows": n, "test_used_for_selection": False,
        "interpretation": "Intervals and two-sided tail proportions are descriptive uncertainty summaries, not a model selection procedure or causal effect.",
        "thresholds": thresholds, "metrics": ci_rows}, indent=2), encoding="utf-8")
    return pd.DataFrame(ci_rows), pd.DataFrame(diff_rows)


if __name__ == "__main__":
    intervals, differences = run()
    print(intervals.to_string(index=False))
    print("\nPaired model differences (weather minus flight-only):")
    print(differences[["metric", "weather_minus_flight_only", "paired_bootstrap_ci_lower", "paired_bootstrap_ci_upper"]].to_string(index=False))
