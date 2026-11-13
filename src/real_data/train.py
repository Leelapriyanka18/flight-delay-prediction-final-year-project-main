"""Training/evaluation protocol for the separately versioned real BTS/NOAA run.

The training command refuses to silently fall back to synthetic data. SMOTENC
is inside each estimator pipeline, after fold-fitted ordinal encoding and
before one-hot encoding, so resampling is performed only on training folds.
"""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

from src.real_data.integrity import describe_csv
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score, average_precision_score, roc_curve, precision_recall_curve,
                             confusion_matrix)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

FLIGHT_NUM = ["scheduled_dep_hour", "scheduled_arr_hour", "distance_km", "scheduled_elapsed_time_min",
              "month", "day", "day_of_week", "is_weekend", "season", "is_peak_hour"]
FLIGHT_CAT = ["carrier", "origin_airport", "destination_airport"]
WEATHER_NUM = ["temperature_c", "humidity_pct", "wind_speed_kmh", "visibility_km"]
BASE_FLIGHT_NUM = ["scheduled_dep_hour", "scheduled_arr_hour", "distance_km", "scheduled_elapsed_time_min"]
FORBIDDEN = {"dep_delay_min", "DepDelay", "DepDelayMinutes", "ArrDelay", "ArrDelayMinutes",
             "arrival_delay", "actual_departure", "weather_timestamp_utc", "is_delayed"}
SEED = 42


class TemporalStackingClassifier(ClassifierMixin, BaseEstimator):
    """Chronological stacking with fold-local preprocessing and SMOTENC."""
    def __init__(self, base_estimators, final_c=1.0):
        self.base_estimators = base_estimators
        self.final_c = final_c

    def fit(self, X, y):
        n = len(X)
        first = max(10, int(n * .60))
        second = max(first + 1, int(n * .80))
        chunks = [(first, second), (second, n)]
        y = np.asarray(y)
        oof, labels = [], []
        for start, stop in chunks:
            if stop <= start:
                continue
            preds = []
            for _, estimator in self.base_estimators:
                fitted = clone(estimator).fit(X.iloc[:start], y[:start])
                preds.append(fitted.predict_proba(X.iloc[start:stop])[:, 1])
            oof.append(np.column_stack(preds))
            labels.append(y[start:stop])
        if not oof or len(np.unique(np.concatenate(labels))) < 2:
            raise ValueError("Temporal stacking needs both classes in its out-of-time meta-training rows")
        self.meta_model_ = LogisticRegression(C=self.final_c, max_iter=1000, random_state=SEED)
        self.meta_model_.fit(np.vstack(oof), np.concatenate(labels))
        self.estimators_ = [(name, clone(estimator).fit(X, y)) for name, estimator in self.base_estimators]
        self.classes_ = self.meta_model_.classes_
        return self

    def predict_proba(self, X):
        matrix = np.column_stack([est.predict_proba(X)[:, 1] for _, est in self.estimators_])
        return self.meta_model_.predict_proba(matrix)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def _models():
    base = [
        ("Logistic Regression", LogisticRegression(max_iter=1200, random_state=SEED),
         {"model__C": [0.1, 1.0, 3.0], "model__class_weight": [None, "balanced"]}),
        ("Random Forest", RandomForestClassifier(n_estimators=120, n_jobs=1, random_state=SEED),
         {"model__max_depth": [8, 14, None], "model__min_samples_leaf": [2, 5, 10]}),
        ("XGBoost", XGBClassifier(n_estimators=160, max_depth=5, learning_rate=.05, subsample=.85,
                                   colsample_bytree=.85, eval_metric="logloss", n_jobs=1, random_state=SEED),
         {"model__max_depth": [3, 5, 7], "model__learning_rate": [.03, .06, .1]}),
        ("LightGBM", LGBMClassifier(n_estimators=160, learning_rate=.05, verbosity=-1,
                                     n_jobs=1, random_state=SEED),
         {"model__num_leaves": [15, 31, 47], "model__max_depth": [-1, 8, 12]}),
    ]
    return base + [("Stacking Ensemble", TemporalStackingClassifier(base_estimators=[]), {"model__final_c": [.3, 1.0, 3.0]})]


def _pipeline(num_cols, cat_cols, model):
    if isinstance(model, TemporalStackingClassifier):
        base_estimators = [
            ("logistic", _pipeline(num_cols, cat_cols, LogisticRegression(max_iter=1000, random_state=SEED))),
            ("random_forest", _pipeline(num_cols, cat_cols, RandomForestClassifier(
                n_estimators=50, max_depth=10, n_jobs=1, random_state=SEED))),
            ("lightgbm", _pipeline(num_cols, cat_cols, LGBMClassifier(
                n_estimators=60, learning_rate=.05, verbosity=-1, n_jobs=1, random_state=SEED))),
        ]
        model = TemporalStackingClassifier(base_estimators, final_c=model.final_c)
        return Pipeline([("model", model)])
    ordered = num_cols + cat_cols
    encode = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", PipelineOrdinal(), cat_cols),
    ], remainder="drop", verbose_feature_names_out=False)
    cat_positions = list(range(len(num_cols), len(ordered)))
    final = ColumnTransformer([
        ("num", StandardScaler(), list(range(len(num_cols)))),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_positions),
    ])
    return ImbPipeline([
        ("encode_for_smote", encode),
        ("smote", SMOTENC(categorical_features=cat_positions, random_state=SEED, k_neighbors=3)),
        ("preprocess", final),
        ("model", model),
    ])


def PipelineOrdinal():
    """Pipeline for category imputation/ordinal encoding used only before SMOTENC."""
    from sklearn.pipeline import Pipeline
    return Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                     ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))])


def _threshold(y, prob):
    # Maximize validation F1; deterministic tie-break favors threshold nearest 0.5.
    options = np.unique(np.r_[np.arange(.10, .901, .01), .5])
    scored = [(f1_score(y, prob >= t, zero_division=0), -abs(t - .5), t) for t in options]
    return float(max(scored)[2])


def _metrics(y, prob, threshold):
    pred = prob >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": float(accuracy_score(y, pred)), "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)), "f1": float(f1_score(y, pred, zero_division=0)),
            "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
            "true_negatives": int(tn), "false_positives": int(fp), "false_negatives": int(fn), "true_positives": int(tp),
            "roc_auc": float(roc_auc_score(y, prob)), "pr_auc": float(average_precision_score(y, prob)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "mcc": float(matthews_corrcoef(y, pred)), "brier_score": float(brier_score_loss(y, prob))}


def _majority_baseline_metrics(y_train, y_validation, y_test):
    """Training-prevalence constant-score baseline with a fixed 0.50 threshold."""
    prior = float(np.mean(y_train))
    val_prob = np.full(len(y_validation), prior, dtype=float)
    test_prob = np.full(len(y_test), prior, dtype=float)
    return {"model":"Majority-Class Baseline", "system":"flight_only",
        **_metrics(y_test, test_prob, .5),
        "validation_f1":float(f1_score(y_validation, val_prob >= .5, zero_division=0)),
        "threshold":.5, "threshold_selection":"fixed 0.50 majority-class rule; no threshold optimization",
        "validation_brier_score":float(brier_score_loss(y_validation, val_prob)),
        "calibration":"constant training prevalence; baseline only", "best_params":{}, "cv_best_pr_auc":None}


def _prepare(df):
    required = set(BASE_FLIGHT_NUM + FLIGHT_CAT + WEATHER_NUM + ["flight_date", "is_delayed", "prediction_timestamp_utc", "weather_timestamp_utc"])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Real joined dataset missing required columns: {missing}")
    if FORBIDDEN.intersection(FLIGHT_NUM + FLIGHT_CAT + WEATHER_NUM):
        raise AssertionError("Target/post-departure information is included as a predictor")
    if not (pd.to_datetime(df.weather_timestamp_utc) <= pd.to_datetime(df.prediction_timestamp_utc)).all():
        raise AssertionError("Point-in-time weather leakage detected")
    out = df.copy()
    date = pd.to_datetime(out.flight_date)
    out["month"], out["day"], out["day_of_week"] = date.dt.month, date.dt.day, date.dt.dayofweek
    out["is_weekend"] = date.dt.dayofweek.isin([5, 6]).astype(int)
    out["season"] = ((date.dt.month % 12) // 3 + 1).astype(int)
    out["is_peak_hour"] = out.scheduled_dep_hour.isin([7, 8, 9, 16, 17, 18, 19]).astype(int)
    return out.sort_values(["prediction_timestamp_utc", "flight_id" if "flight_id" in out else "origin_airport"]).reset_index(drop=True)


def _split(df):
    dates = pd.Index(pd.to_datetime(df.flight_date).dt.normalize().unique()).sort_values()
    if len(dates) < 30:
        raise ValueError("Need at least 30 distinct dates for chronological train/validation/test evaluation")
    train_end = max(1, int(.70 * len(dates)))
    val_end = max(train_end + 1, int(.85 * len(dates)))
    a, b = dates[train_end], dates[val_end]
    day = pd.to_datetime(df.flight_date).dt.normalize()
    train, val, test = df[day < a].copy(), df[(day >= a) & (day < b)].copy(), df[day >= b].copy()
    metadata = {"train_start": str(dates[0].date()), "train_end": str((a - pd.Timedelta(days=1)).date()),
                "validation_start": str(a.date()), "validation_end": str((b - pd.Timedelta(days=1)).date()),
                "test_start": str(b.date()), "test_end": str(dates[-1].date()),
                "train_records": len(train), "validation_records": len(val), "test_records": len(test)}
    return train, val, test, metadata


def run(data_path="data/real/processed/flights_with_weather.csv", out_dir=None, model_path=None):
    """Run the corrected versioned protocol; never replace historical artifacts."""
    if model_path is not None:
        raise ValueError("Individual model output paths are disabled. Use a new experiment out_dir.")
    from src.real_data.protocol_v2 import run as run_v2
    return run_v2(data_path=data_path, out_dir=out_dir)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run the corrected, frozen-estimator temporal protocol.")
    parser.add_argument("--data-path", default="data/real/processed/flights_with_weather.csv")
    parser.add_argument("--out-dir", default=None, help="New directory only; existing directories are rejected")
    args = parser.parse_args()
    run(args.data_path, args.out_dir)
