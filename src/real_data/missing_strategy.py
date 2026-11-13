"""Validation-only, fixed-model comparison of weather missingness strategies.

This audit does not score or inspect the final test partition and does not
change the selected production model.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             balanced_accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_score, recall_score, roc_auc_score)
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from src.real_data.train import FLIGHT_CAT, FLIGHT_NUM, WEATHER_NUM, _pipeline, _prepare, _split


def _markdown_table(frame):
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    lines.extend("| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None))
    return "\n".join(lines)


def run(processed="data/real/processed", result_dir="reports/results/real",
        model_path="models/real_flight_weather.joblib"):
    import joblib
    from src.real_data.acquire import match_weather

    p, out = Path(processed), Path(result_dir)
    flights = pd.read_csv(p / "flights.csv", parse_dates=["flight_date", "prediction_timestamp_utc"])
    wx = pd.read_csv(p / "weather.csv", parse_dates=["weather_timestamp_utc"])
    wx["station_id"] = wx.station_id.astype(str)
    source = json.loads((p / "source_manifest.json").read_text(encoding="utf-8"))
    stations = {a: x["noaa_station"] for a, x in source["airport_timezones"].items()}
    flights["station_id"] = flights.origin_airport.map(stations)
    # Preserve the last eligible station record even when one or more fields are missing.
    partial = pd.merge_asof(flights.sort_values("prediction_timestamp_utc"),
        wx.sort_values("weather_timestamp_utc"), left_on="prediction_timestamp_utc",
        right_on="weather_timestamp_utc", by="station_id", direction="backward",
        tolerance=pd.Timedelta("6h"))
    partial["weather_age_minutes"] = (partial.prediction_timestamp_utc - partial.weather_timestamp_utc).dt.total_seconds()/60
    date = pd.to_datetime(partial.flight_date)
    partial["month"], partial["day"], partial["day_of_week"] = date.dt.month, date.dt.day, date.dt.dayofweek
    partial["is_weekend"] = date.dt.dayofweek.isin([5, 6]).astype(int)
    partial["season"] = ((date.dt.month % 12)//3+1).astype(int)
    partial["is_peak_hour"] = partial.scheduled_dep_hour.isin([7, 8, 9, 16, 17, 18, 19]).astype(int)

    # Use actual fixed boundaries from the final experiment; validation stays wholly held out.
    complete = _prepare(pd.read_csv(p / "flights_with_weather.csv"))
    train_c, val_c, _, split = _split(complete)
    train_start, train_end = pd.Timestamp(split["train_start"]), pd.Timestamp(split["train_end"])
    val_start, val_end = pd.Timestamp(split["validation_start"]), pd.Timestamp(split["validation_end"])
    train_all = partial[pd.to_datetime(partial.flight_date).between(train_start, train_end)].copy()
    val_all = partial[pd.to_datetime(partial.flight_date).between(val_start, val_end)].copy()
    # The common validation population is precisely the complete-weather cohort
    # used by the published flight-only/weather comparisons.
    val_ids = set(val_c.flight_id)
    eval_rows = val_all[val_all.flight_id.isin(val_ids)].sort_values("flight_id").copy()
    eval_complete = val_c[val_c.flight_id.isin(val_ids)].sort_values("flight_id").copy()
    y_eval = eval_rows.is_delayed.astype(int).to_numpy()

    artifact = joblib.load(model_path)
    estimator = clone(artifact["pipeline"].named_steps["model"])
    threshold = float(artifact["threshold"])
    cat = FLIGHT_CAT
    outputs = []
    strategies = []

    # Complete case: train only on records with all four eligible observed fields.
    # Existing complete-case rule first filters observation rows to complete
    # records, then takes the latest such row. Use the canonical saved cohort.
    complete_train = train_c
    complete_pipe = _pipeline(FLIGHT_NUM + WEATHER_NUM, cat, clone(estimator))
    xtr = complete_train[FLIGHT_NUM + WEATHER_NUM + cat]
    complete_pipe.fit(xtr, complete_train.is_delayed.astype(int).to_numpy())
    p_complete = complete_pipe.predict_proba(eval_complete[FLIGHT_NUM + WEATHER_NUM + cat])[:, 1]
    outputs.append(("complete_case", p_complete))

    # Missing indicator + training-fitted median imputation. Missing flags are
    # explicit predictors; SMOTENC/preprocessing remain inside fit-only pipeline.
    indicators = [f"{name}_missing" for name in WEATHER_NUM]
    for frame in (train_all, eval_rows):
        for col, flag in zip(WEATHER_NUM, indicators):
            frame[flag] = frame[col].isna().astype(int)
    numeric = FLIGHT_NUM + WEATHER_NUM + indicators
    missing_pipe = _pipeline(numeric, cat, clone(estimator))
    missing_pipe.fit(train_all[numeric + cat], train_all.is_delayed.astype(int).to_numpy())
    p_missing = missing_pipe.predict_proba(eval_rows[numeric + cat])[:, 1]
    outputs.append(("median_imputation_plus_missing_indicator", p_missing))

    # Native missing-value handling: retain NaNs in weather numerics for XGBoost,
    # one-hot encode categories, and use training-only class weighting instead
    # of SMOTENC (which cannot consume NaN numerical fields).
    numeric_native = FLIGHT_NUM + WEATHER_NUM
    cat_native = ColumnTransformer([
        ("numeric", "passthrough", numeric_native),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                   ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ], remainder="drop")
    native_model = clone(estimator)
    positives = int(train_all.is_delayed.sum())
    negatives = int(len(train_all) - positives)
    native_model.set_params(scale_pos_weight=negatives / max(positives, 1))
    native_pipe = Pipeline([("preprocess", cat_native), ("model", native_model)])
    native_pipe.fit(train_all[numeric_native + cat], train_all.is_delayed.astype(int).to_numpy())
    native_features = numeric_native + cat
    p_native = native_pipe.predict_proba(eval_rows[native_features])[:, 1]
    outputs.append(("xgboost_native_nan_plus_training_class_weight", p_native))

    for name, prob in outputs:
        pred = prob >= threshold
        tn, fp, fn, tp = confusion_matrix(y_eval, pred, labels=[0, 1]).ravel()
        outputs_row = {"strategy": name, "evaluation_population": "same complete-weather validation cohort",
            "train_rows": int(len(complete_train) if name == "complete_case" else len(train_all)),
            "validation_rows": len(eval_rows), "threshold": threshold,
            "accuracy": float(accuracy_score(y_eval, pred)), "precision": float(precision_score(y_eval, pred, zero_division=0)),
            "recall": float(recall_score(y_eval, pred, zero_division=0)), "f1": float(f1_score(y_eval, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_eval, prob)), "pr_auc": float(average_precision_score(y_eval, prob)),
            "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
            "balanced_accuracy": float(balanced_accuracy_score(y_eval, pred)),
            "mcc": float(matthews_corrcoef(y_eval, pred)),
            "brier_score": float(brier_score_loss(y_eval, prob)),
            "true_negatives": int(tn), "false_positives": int(fp),
            "false_negatives": int(fn), "true_positives": int(tp),
            "weather_missing_handling": ("drop incomplete rows" if name == "complete_case" else
                "training median and per-feature missing flags" if name == "median_imputation_plus_missing_indicator" else
                "XGBoost native NaN split handling; training-only class weight; no SMOTENC"),
            "test_used": False}
        strategies.append(outputs_row)
    result = pd.DataFrame(strategies)
    result.to_csv(out / "missing_weather_strategy_comparison.csv", index=False)
    report = {"method": "Fixed weather XGBoost architecture/parameters; train period only; compare complete-case fit with all-flight median-imputation plus one missing indicator per weather field.",
        "validation_population": "Identical complete-weather validation flights for both strategies; thresholds held fixed at production artifact threshold. No test rows scored or used for selection.",
        "imputation_fit_scope": "Training partition only, within estimator preprocessing pipeline.",
        "train_dates": [str(train_start.date()), str(train_end.date())],
        "complete_case_train_rows": int(len(complete_train)), "all_flight_train_rows": int(len(train_all)),
        "validation_rows": int(len(eval_rows)), "validation_dates": [str(val_start.date()), str(val_end.date())],
        "results": strategies, "validation_interpretation": "Strategies are compared on the same complete-weather validation flights at a fixed threshold. No strategy is universally best; inspect all metrics and coverage tradeoffs.",
        "deployment_decision": "Retain the complete-case model for the predeclared paired flight-only/weather research comparison. The imputation and native-NaN results are sensitivity analyses, not selected using test data. Any new primary strategy requires a new later-period untouched evaluation."}
    (out / "missing_weather_strategy_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    audit_dir = out.parent / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    columns = ["strategy", "train_rows", "validation_rows", "threshold", "accuracy", "precision", "recall", "f1",
               "specificity", "balanced_accuracy", "roc_auc", "pr_auc", "mcc", "brier_score"]
    table = _markdown_table(result[columns])
    (audit_dir / "missing_weather_strategy_report.md").write_text(
        "# Missing Weather Strategy Comparison\n\nAll strategies are scored on the same complete-weather validation flights at the fixed threshold from the frozen artifact. Test data are untouched. Imputers and model weighting are fit using training data only.\n\n" + table +
        "\n\nThe complete-case strategy is retained for the primary paired experiment so both flight-only and weather systems use the exact same complete-weather records. It is not a universal winner: the imputation and native-NaN sensitivity analyses provide distinct metric and population tradeoffs. Native XGBoost handles numeric NaNs directly and uses training-only class weighting instead of SMOTENC. Any strategy change needs later-period external validation.\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(run().to_string(index=False))
