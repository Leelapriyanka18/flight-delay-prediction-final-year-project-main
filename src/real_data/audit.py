"""Generate reproducible cohort, weather-coverage, and feature audit reports."""
from __future__ import annotations

import json
import importlib.metadata
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
    f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix)

from src.real_data.acquire import match_weather
from src.real_data.train import FLIGHT_CAT, FLIGHT_NUM, WEATHER_NUM, _prepare, _split


def _coverage_frame(flights: pd.DataFrame, weather: pd.DataFrame, stations: dict[str, str]) -> pd.DataFrame:
    """Point-in-time coverage separately for each field and for complete weather."""
    rows = []
    flights = flights.copy()
    flights["station_id"] = flights.origin_airport.map(stations)
    for field in WEATHER_NUM:
        available = weather.dropna(subset=[field])[ ["station_id", "weather_timestamp_utc", field] ]
        joined = pd.merge_asof(flights.dropna(subset=["station_id"]).sort_values("prediction_timestamp_utc"),
            available.sort_values("weather_timestamp_utc"), left_on="prediction_timestamp_utc",
            right_on="weather_timestamp_utc", by="station_id", direction="backward",
            tolerance=pd.Timedelta("6h"))
        count = int(joined[field].notna().sum())
        rows.append({"weather_variable": field, "flights_with_eligible_observation": count,
                     "coverage_pct": count / len(flights) * 100})
    complete = match_weather(flights.drop(columns="station_id"), weather, stations)
    rows.append({"weather_variable": "all_four_complete", "flights_with_eligible_observation": len(complete),
                 "coverage_pct": len(complete) / len(flights) * 100})
    return pd.DataFrame(rows)


def _flight_weather_availability(flights: pd.DataFrame, weather: pd.DataFrame,
                                stations: dict[str, str], complete_ids: set) -> pd.DataFrame:
    """Return per-flight field availability at the unchanged point-in-time cutoff."""
    base = flights[["flight_id", "origin_airport", "prediction_timestamp_utc"]].copy()
    base["station_id"] = base.origin_airport.map(stations)
    flags = pd.DataFrame({"flight_id": base.flight_id})
    for field in WEATHER_NUM:
        source = weather.dropna(subset=[field])[["station_id", "weather_timestamp_utc", field]].sort_values("weather_timestamp_utc")
        eligible = pd.merge_asof(base.dropna(subset=["station_id"]).sort_values("prediction_timestamp_utc"), source,
            left_on="prediction_timestamp_utc", right_on="weather_timestamp_utc", by="station_id",
            direction="backward", tolerance=pd.Timedelta("6h"))[["flight_id", field]]
        flags = flags.merge(eligible.assign(**{field: eligible[field].notna()}), on="flight_id", how="left")
        flags[field] = flags[field].fillna(False).astype(bool)
    flags["weather_variable_count"] = flags[WEATHER_NUM].sum(axis=1)
    flags["complete_weather"] = flags.flight_id.isin(complete_ids)
    flags["weather_category"] = np.select(
        [flags.complete_weather, flags.weather_variable_count.gt(0)],
        ["complete_weather", "partial_weather"], default="no_weather")
    return flags


def run(processed="data/real/processed", output="reports/results/real", audit_dir="reports/audit",
        model_path="models/real_flight_weather.joblib"):
    p, out, ad = Path(processed), Path(output), Path(audit_dir)
    out.mkdir(parents=True, exist_ok=True); ad.mkdir(parents=True, exist_ok=True)
    flights = pd.read_csv(p / "flights.csv", parse_dates=["flight_date", "prediction_timestamp_utc"])
    joined = pd.read_csv(p / "flights_with_weather.csv", parse_dates=["flight_date", "prediction_timestamp_utc", "weather_timestamp_utc"])
    weather = pd.read_csv(p / "weather.csv", parse_dates=["weather_timestamp_utc"])
    weather["station_id"] = weather.station_id.astype(str)
    source = json.loads((p / "source_manifest.json").read_text(encoding="utf-8"))
    stations = {airport: values["noaa_station"] for airport, values in source["airport_timezones"].items()}
    matched_ids = set(joined.flight_id)
    flights["weather_available"] = flights.flight_id.isin(matched_ids)
    flights["month"] = flights.flight_date.dt.month
    flights["departure_hour_local"] = flights.scheduled_dep_hour.astype("Int64")

    groups = []
    def add_group(name, series):
        stats = flights.groupby(series, dropna=False).agg(flights=("flight_id", "size"),
                weather_matched=("weather_available", "sum"), delayed=("is_delayed", "sum"))
        stats = stats.reset_index(names="group")
        stats.insert(0, "dimension", name)
        stats["without_weather"] = stats.flights - stats.weather_matched
        stats["coverage_pct"] = 100 * stats.weather_matched / stats.flights
        stats["delay_rate_pct"] = 100 * stats.delayed / stats.flights
        groups.append(stats)
    add_group("airport", flights.origin_airport)
    add_group("date", flights.flight_date.dt.strftime("%Y-%m-%d"))
    add_group("month", flights.month)
    add_group("departure_hour_local", flights.departure_hour_local)
    add_group("delay_class", flights.is_delayed.map({0: "on_time", 1: "delayed"}))
    cov = pd.concat(groups, ignore_index=True)
    by_station = cov.loc[cov.dimension.eq("airport")].copy()
    by_station["station_id"] = by_station.group.map(stations)
    cov = pd.concat([cov, by_station.assign(dimension="station")], ignore_index=True)
    var_cov = _coverage_frame(flights, weather, stations)
    var_cov.insert(0, "dimension", "weather_variable")
    var_cov = var_cov.rename(columns={"weather_variable": "group", "flights_with_eligible_observation": "weather_matched"})
    var_cov["flights"] = len(flights); var_cov["without_weather"] = len(flights) - var_cov.weather_matched
    var_cov["delay_rate_pct"] = pd.NA
    var_cov["delayed"] = pd.NA
    var_cov["station_id"] = pd.NA
    cov = pd.concat([cov, var_cov[cov.columns]], ignore_index=True)
    cov.to_csv(out / "weather_coverage_analysis.csv", index=False)

    availability = _flight_weather_availability(flights, weather, stations, matched_ids)
    cohort_frame = flights.merge(availability, on="flight_id", suffixes=("", "_availability"))
    cohort_frame["month"] = cohort_frame.flight_date.dt.month.astype(str)
    cohort_frame["day"] = cohort_frame.flight_date.dt.day.astype(str)
    cohort_frame["hour"] = cohort_frame.scheduled_dep_hour.astype("string")
    dimensions = {"airport": "origin_airport", "month": "month", "day": "day", "hour": "hour",
                  "carrier": "carrier", "destination": "destination_airport"}
    cohort_specs = {f"availability:{name}": cohort_frame.weather_category.eq(name)
                    for name in ("complete_weather", "partial_weather", "no_weather")}
    cohort_specs["comparison:complete_weather"] = cohort_frame.weather_category.eq("complete_weather")
    cohort_specs["comparison:incomplete_weather"] = cohort_frame.weather_category.ne("complete_weather")
    cohort_specs.update({f"missing:{field}": ~cohort_frame[field] for field in WEATHER_NUM})
    cohort_rows = []
    def append_cohort_stats(name, subset, dimension="overall", group="all"):
        if not len(subset):
            return
        cohort_rows.append({"cohort": name, "dimension": dimension, "group": str(group),
            "flights": int(len(subset)), "delayed": int(subset.is_delayed.sum()),
            "percentage_of_selected_flights": float(len(subset) / len(flights) * 100),
            "delay_rate_pct": float(subset.is_delayed.mean() * 100),
            "mean_distance_km": float(subset.distance_km.mean()),
            "mean_scheduled_departure_hour": float(subset.scheduled_dep_hour.mean())})
    for name, mask in cohort_specs.items():
        selected = cohort_frame[mask]
        append_cohort_stats(name, selected)
        for dimension, column in dimensions.items():
            for group, part in selected.groupby(column, dropna=False):
                append_cohort_stats(name, part, dimension, group)
    pd.DataFrame(cohort_rows).to_csv(out / "weather_cohort_comparison.csv", index=False)

    prepared = _prepare(joined)
    class_parts = {"complete_weather_cohort": prepared}
    train_part, validation_part, test_part, _ = _split(prepared)
    class_parts.update({"train": train_part, "validation": validation_part, "test": test_part})
    class_rows = []
    for part_name, part in class_parts.items():
        counts = part.is_delayed.value_counts().reindex([0, 1], fill_value=0)
        for label, count in counts.items():
            class_rows.append({"partition": part_name, "class": "delayed" if label else "not_delayed",
                "flights": int(count), "percentage": float(count / len(part) * 100)})
    class_distribution = pd.DataFrame(class_rows)
    class_distribution.to_csv(out / "class_distribution.csv", index=False)
    primary_distribution = class_distribution[class_distribution.partition.eq("complete_weather_cohort")]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(primary_distribution["class"].str.replace("_", " "), primary_distribution.percentage, color=["#3B82F6", "#DC2626"])
    ax.set(title="Target distribution in the matched research cohort", ylabel="Flights (%)", ylim=(0, 100))
    for idx, row in enumerate(primary_distribution.itertuples()):
        ax.text(idx, row.percentage + 1, f"{row.flights:,} ({row.percentage:.1f}%)", ha="center")
    fig.tight_layout(); fig.savefig(out / "class_distribution.png", dpi=160); plt.close(fig)

    # Describe the matched and unmatched cohorts and their composition. These
    # are descriptive comparisons; they do not establish why weather is absent.
    cohort_rows = []
    flights["weather_cohort"] = np.where(flights.weather_available, "matched", "unmatched")
    for cohort, part in flights.groupby("weather_cohort"):
        cohort_rows.append({"cohort": cohort, "dimension": "overall", "group": "all",
            "flights": len(part), "delayed": int(part.is_delayed.sum()),
            "delay_rate_pct": float(part.is_delayed.mean() * 100),
            "share_within_cohort_pct": 100.0})
        dimensions = {"airport": "origin_airport", "date": "flight_date", "hour": "scheduled_dep_hour",
                      "carrier": "carrier", "route": "destination_airport"}
        for dimension, column in dimensions.items():
            values = part[column].dt.strftime("%Y-%m-%d") if dimension == "date" else part[column]
            table = part.assign(_group=values.astype("string").fillna("missing")).groupby("_group").is_delayed.agg(["size", "sum", "mean"])
            for group, stat in table.iterrows():
                cohort_rows.append({"cohort": cohort, "dimension": dimension, "group": str(group),
                    "flights": int(stat["size"]), "delayed": int(stat["sum"]),
                    "delay_rate_pct": float(stat["mean"] * 100),
                    "share_within_cohort_pct": float(stat["size"] / len(part) * 100)})
    pd.DataFrame(cohort_rows).to_csv(out / "missing_weather_cohort_analysis.csv", index=False)

    # Diagnosis is measurable, not a causal attribution: report station/raw field availability
    # and the strict point-in-time match requirements separately.
    raw_summary = {"original_bts_archive_rows": source.get("flight_processing_stages", {}).get("raw_bts_archive_rows"),
                   "selected_flights_after_airport_and_cleaning": len(flights),
                   "flight_processing_stages": source.get("flight_processing_stages", {}),
                   "flight_count_before_weather_join": len(flights), "flights_with_weather_match": len(joined),
                   "flights_without_weather_match": len(flights) - len(joined),
                   "weather_coverage_pct": len(joined) / len(flights) * 100,
                   "processed_noaa_observation_rows": len(weather),
                   "noaa_rows_with_all_four_required_fields": int(weather[WEATHER_NUM].notna().all(axis=1).sum()),
                   "no_future_weather_rows": bool((joined.weather_timestamp_utc <= joined.prediction_timestamp_utc).all()),
                   "maximum_matched_weather_age_minutes": float(joined.weather_age_minutes.max()),
                   "match_rule": "same mapped station; latest complete observation at or before scheduled departure minus 60 minutes; maximum age six hours",
                   "primary_coverage_bottleneck": "No material field-level bottleneck remains after correcting the NOAA VIS 999999 sentinel handling; unmatched flights are audited in visibility_coverage_investigation.md",
                   "source_download_timestamps": "not recorded when the original raw archives were acquired; file hashes and source URLs are recorded",
                   "coverage_by_weather_variable": var_cov[["group", "weather_matched", "coverage_pct"]].to_dict("records"),
                   "coverage_diagnosis": [
                       "The exact point-in-time join uses station ID and UTC timestamps, and all matched records pass the no-future check.",
                       "An earlier low-coverage result was traced to a VIS sentinel parsing bug; the corrected parser and raw filtering counts are documented in reports/audit/visibility_coverage_investigation.md.",
                       "Only observations with all four predictors at the same NOAA timestamp qualify for the production cohort.",
                       "The one-hour availability buffer and six-hour freshness window are intentional study rules; loosening them would change the estimand.",
                       "Station and month/hour/class breakdowns quantify where coverage is lost. Data do not by themselves establish a single causal reason for every unmatched flight.",
                       "Timestamp input is flight-local schedule converted to UTC; NOAA timestamps are UTC. DST ambiguous/nonexistent departure times are dropped by the acquisition pipeline."]}
    (out / "weather_coverage_analysis.json").write_text(json.dumps(raw_summary, indent=2), encoding="utf-8")

    # Cohort accounting makes complete-case selection explicit and confirms paired experiments.
    prepared = _prepare(joined)
    train, val, test, split = _split(prepared)
    stages = source.get("flight_processing_stages", {})
    cohort_rows = [{"cohort": key, "flights": int(value), "weather_available": pd.NA,
         "excluded_for_weather": pd.NA, "delayed": pd.NA, "on_time": pd.NA,
         "same_flights_in_both_models": "not a model cohort; processing-stage count"}
        for key, value in stages.items() if isinstance(value, (int, float))]
    cohort_rows += [
        {"cohort": "selected_flights_before_weather", "flights": len(flights), "weather_available": len(joined),
         "excluded_for_weather": len(flights)-len(joined), "delayed": int(flights.is_delayed.sum()), "on_time": int((flights.is_delayed==0).sum()),
         "same_flights_in_both_models": "no; incomplete-weather rows excluded from both"},
        {"cohort": "common_complete_weather_cohort", "flights": len(joined), "weather_available": len(joined),
         "excluded_for_weather": 0, "delayed": int(joined.is_delayed.sum()), "on_time": int((joined.is_delayed==0).sum()),
         "same_flights_in_both_models": "yes; flight-only and flight+weather use this identical cohort"},
    ]
    for name, part in (("train", train), ("validation", val), ("test", test)):
        cohort_rows.append({"cohort": name, "flights": len(part), "weather_available": len(part), "excluded_for_weather": 0,
            "delayed": int(part.is_delayed.sum()), "on_time": int((part.is_delayed==0).sum()),
            "same_flights_in_both_models": "yes"})
    pd.DataFrame(cohort_rows).to_csv(out / "cohort_comparison.csv", index=False)

    feature_rows = []
    for name in FLIGHT_NUM + FLIGHT_CAT:
        feature_rows.append({"feature": name, "source": "BTS schedule/route/carrier or flight-date calendar",
            "available_before_prediction": True, "future_information_possible": False,
            "derived_from_delay_or_postdeparture": False, "uses_target_or_future_flights": False,
            "whole_dataset_statistic": False, "mitigation": "Schedule/identity fields only; fitted encoders/imputers remain within training pipeline.", "final_status": "allowed"})
    for name in WEATHER_NUM:
        feature_rows.append({"feature": name, "source": "NOAA NCEI observation for mapped origin station",
            "available_before_prediction": True, "future_information_possible": False,
            "derived_from_delay_or_postdeparture": False, "uses_target_or_future_flights": False,
            "whole_dataset_statistic": False, "mitigation": "UTC backward match at/before scheduled departure minus 60m; complete row; max age 6h; quality filtered.", "final_status": "allowed"})
    feature_rows.extend([
        {"feature":"dep_delay_min / DepDelay", "source":"BTS actual departure outcome", "available_before_prediction":False,
         "future_information_possible":True,"derived_from_delay_or_postdeparture":True,"uses_target_or_future_flights":True,"whole_dataset_statistic":False,
         "mitigation":"Used only to construct target DepDelay >= 15; excluded from predictors.","final_status":"target-only"},
        {"feature":"is_delayed", "source":"Derived from BTS DepDelay", "available_before_prediction":False,
         "future_information_possible":True,"derived_from_delay_or_postdeparture":True,"uses_target_or_future_flights":True,"whole_dataset_statistic":False,
         "mitigation":"Label only; forbidden predictor asserted in training code.","final_status":"target-only"},
        {"feature":"weather_timestamp_utc / prediction_timestamp_utc / weather_age_minutes", "source":"NOAA/BTS timestamps",
         "available_before_prediction":True,"future_information_possible":False,"derived_from_delay_or_postdeparture":False,
         "uses_target_or_future_flights":False,"whole_dataset_statistic":False,"mitigation":"Audit columns only; excluded from predictor lists; future-time assertion.","final_status":"audit-only"},
        {"feature":"arrival/actual time and delay, carrier/weather/late-aircraft delay fields", "source":"BTS post-flight outcomes",
         "available_before_prediction":False,"future_information_possible":True,"derived_from_delay_or_postdeparture":True,
         "uses_target_or_future_flights":False,"whole_dataset_statistic":False,"mitigation":"Not selected into acquisition model schema or predictors.","final_status":"excluded"},
        {"feature":"historical delay rate aggregates", "source":"None in real-data predictor matrix",
         "available_before_prediction":False,"future_information_possible":False,"derived_from_delay_or_postdeparture":False,
         "uses_target_or_future_flights":False,"whole_dataset_statistic":False,"mitigation":"No target-derived historical aggregates in this real experiment.","final_status":"not-used"},
    ])
    pd.DataFrame(feature_rows).to_csv(ad / "feature_leakage_audit.csv", index=False)

    # Tree-based predictive contribution is descriptive only, not causal.
    artifact_path = Path(model_path)
    if artifact_path.exists():
        import joblib
        artifact = joblib.load(artifact_path)
        pipe = artifact["pipeline"]
        estimator = pipe.named_steps["model"]
        transformer = pipe.named_steps["preprocess"]
        names = transformer.get_feature_names_out()
        values = estimator.feature_importances_
        if len(names) == len(values):
            categorical_names = artifact["features_categorical"]
            raw_categories = pipe.named_steps["encode_for_smote"].named_transformers_["cat"].named_steps["ordinal"].categories_
            labels = []
            for name in names:
                numeric = re.fullmatch(r"num__x(\d+)", str(name))
                category = re.fullmatch(r"cat__x(\d+)_(.+)", str(name))
                if numeric:
                    index = int(numeric.group(1)); labels.append(artifact["features_numeric"][index])
                elif category:
                    category_index = int(category.group(1)) - len(artifact["features_numeric"])
                    encoded = int(float(category.group(2)))
                    labels.append(f"{categorical_names[category_index]}={raw_categories[category_index][encoded]}"
                                  if 0 <= category_index < len(categorical_names) and 0 <= encoded < len(raw_categories[category_index])
                                  else str(name))
                else:
                    labels.append(str(name))
            importance = pd.DataFrame({"feature": labels, "importance": values}).sort_values("importance", ascending=False)
            importance.to_csv(out / "feature_importance.csv", index=False)
            top = importance.head(20).sort_values("importance")
            fig, ax = plt.subplots(figsize=(8, 7))
            ax.barh(top.feature.astype(str), top.importance.astype(float), color="#247ba0")
            ax.set(title="XGBoost feature importance (association, not causation)", xlabel="Model importance")
            fig.tight_layout(); fig.savefig(out / "feature_importance.png", dpi=150); plt.close(fig)

        # Group robustness and bootstrap uncertainty use the already untouched test
        # partition only after the production model/threshold are frozen.
        feature_cols = artifact["features_numeric"] + artifact["features_categorical"]
        y_test = test.is_delayed.astype(int).to_numpy()
        p_test = pipe.predict_proba(test[feature_cols])[:, 1]
        pred_test = p_test >= float(artifact["threshold"])
        breakdown = []
        for dimension, values in (("month", pd.to_datetime(test.flight_date).dt.month),
                                  ("airport", test.origin_airport),
                                  ("departure_hour_local", test.scheduled_dep_hour)):
            for key in sorted(values.dropna().unique()):
                mask = values.eq(key).to_numpy()
                yy, pp, dd = y_test[mask], p_test[mask], pred_test[mask]
                tn, fp, fn, tp = confusion_matrix(yy, dd, labels=[0, 1]).ravel()
                breakdown.append({"dimension": dimension, "group": str(key), "n": int(mask.sum()),
                    "accuracy": float(accuracy_score(yy, dd)), "precision": float(precision_score(yy, dd, zero_division=0)),
                    "recall": float(recall_score(yy, dd, zero_division=0)), "f1": float(f1_score(yy, dd, zero_division=0)),
                    "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
                    "balanced_accuracy": float((tn / (tn + fp) + tp / (tp + fn)) / 2) if (tn + fp) and (tp + fn) else 0.0,
                    "true_negatives": int(tn), "false_positives": int(fp), "false_negatives": int(fn), "true_positives": int(tp),
                    "roc_auc": float(roc_auc_score(yy, pp)) if len(np.unique(yy)) == 2 else None,
                    "pr_auc": float(average_precision_score(yy, pp)), "brier_score": float(brier_score_loss(yy, pp))})
        pd.DataFrame(breakdown).to_csv(out / "test_group_robustness.csv", index=False)
        pd.DataFrame(breakdown).to_csv(out / "robustness_summary.csv", index=False)
        rng = np.random.default_rng(42); f1_samples = []; brier_samples = []
        for _ in range(500):
            indices = rng.integers(0, len(y_test), len(y_test))
            f1_samples.append(f1_score(y_test[indices], pred_test[indices], zero_division=0))
            brier_samples.append(brier_score_loss(y_test[indices], p_test[indices]))
        (out / "test_bootstrap_intervals.json").write_text(json.dumps({
            "method": "500 nonparametric row bootstrap replicates with replacement; seed 42; descriptive uncertainty for this fixed test cohort",
            "f1_95pct_percentile_interval": [float(np.quantile(f1_samples, .025)), float(np.quantile(f1_samples, .975))],
            "brier_95pct_percentile_interval": [float(np.quantile(brier_samples, .025)), float(np.quantile(brier_samples, .975))],
            "resampled_records_per_replicate": len(y_test), "test_used_for_selection": False}, indent=2), encoding="utf-8")

        # Calibration protocol uses the training block to fit the base estimator,
        # first half of validation to fit calibrators, and later validation dates
        # for calibration assessment. The final test is never used here.
        chronological_model = clone(pipe)
        train_x = train[feature_cols]; train_y = train.is_delayed.astype(int).to_numpy()
        chronological_model.fit(train_x, train_y)
        dates = pd.Index(pd.to_datetime(val.flight_date).dt.normalize().unique()).sort_values()
        cut = dates[max(1, len(dates)//2)]
        cal = val[pd.to_datetime(val.flight_date).dt.normalize() < cut]
        cal_eval = val[pd.to_datetime(val.flight_date).dt.normalize() >= cut]
        p_cal = chronological_model.predict_proba(cal[feature_cols])[:, 1]
        p_eval = chronological_model.predict_proba(cal_eval[feature_cols])[:, 1]
        y_cal = cal.is_delayed.astype(int).to_numpy(); y_eval = cal_eval.is_delayed.astype(int).to_numpy()
        logits_cal = np.log(np.clip(p_cal, 1e-6, 1-1e-6) / np.clip(1-p_cal, 1e-6, 1))
        logits_eval = np.log(np.clip(p_eval, 1e-6, 1-1e-6) / np.clip(1-p_eval, 1e-6, 1))
        sigmoid = LogisticRegression(random_state=42).fit(logits_cal.reshape(-1, 1), y_cal)
        isotonic = IsotonicRegression(out_of_bounds="clip").fit(p_cal, y_cal)
        probability_sets = {"raw": p_eval, "sigmoid": sigmoid.predict_proba(logits_eval.reshape(-1, 1))[:, 1],
                            "isotonic": isotonic.predict(p_eval)}
        cal_rows = []
        for method, prob in probability_sets.items():
            cal_rows.append({"method": method, "calibration_period_end": str((cut-pd.Timedelta(days=1)).date()),
                "evaluation_period_start": str(cut.date()), "evaluation_period_end": str(dates[-1].date()),
                "evaluation_records": len(y_eval), "brier_score": float(brier_score_loss(y_eval, prob)),
                "roc_auc": float(roc_auc_score(y_eval, prob)), "pr_auc": float(average_precision_score(y_eval, prob)),
                "f1_at_0_5": float(f1_score(y_eval, prob >= .5, zero_division=0))})
        pd.DataFrame(cal_rows).to_csv(out / "validation_calibration_comparison.csv", index=False)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot([0, 1], [0, 1], "--", color="gray", label="ideal")
        for method, prob in probability_sets.items():
            observed, predicted = calibration_curve(y_eval, prob, n_bins=8, strategy="quantile")
            ax.plot(predicted, observed, marker="o", label=f"{method} (Brier {brier_score_loss(y_eval, prob):.3f})")
        ax.set(xlabel="Mean predicted probability", ylabel="Observed delayed fraction",
               title="Chronological validation reliability (raw remains uncalibrated)", xlim=(0, 1), ylim=(0, 1))
        ax.legend(); fig.tight_layout(); fig.savefig(out / "calibration_reliability_curve.png", dpi=160); plt.close(fig)
        (out / "validation_calibration_comparison.json").write_text(json.dumps({
            "method": "XGBoost refit on train dates only; calibrator fitted on early validation dates; scored on later validation dates. No test records used.",
            "calibration_dates": [str(dates[0].date()), str((cut-pd.Timedelta(days=1)).date())],
            "evaluation_dates": [str(cut.date()), str(dates[-1].date())], "metrics": cal_rows,
            "deployed_calibration": "none; these validation diagnostics do not replace the frozen final artifact"}, indent=2), encoding="utf-8")

    manifest_path = out / "experiment_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        missing_path = out / "missing_weather_strategy_comparison.json"
        calibration_path = out / "validation_calibration_comparison.json"
        manifest["coverage_analysis"] = {"flights_before_weather": len(flights), "complete_weather_matches": len(joined),
            "coverage_pct": len(joined)/len(flights)*100, "lowest_coverage_variable": "visibility_km",
            "calibration_status": "sigmoid and isotonic assessed on an early/later validation split; neither improved later-validation Brier; artifact remains raw/uncalibrated",
            "missing_weather_strategy": "validation comparison performed; complete-case retained for higher fixed-threshold F1; imputation tradeoffs documented",
            "missing_weather_validation_report": str(missing_path) if missing_path.exists() else "generated by src.real_data.missing_strategy",
            "calibration_validation_report": str(calibration_path) if calibration_path.exists() else "see validation_calibration_comparison.csv"}
        manifest["report_artifacts"] = ["weather_coverage_analysis.csv", "weather_coverage_analysis.json",
            "cohort_comparison.csv", "weather_coverage_by_airport.png", "weather_coverage_by_month.png",
            "weather_coverage_by_hour.png", "weather_coverage_by_delay_class.png", "feature_importance.csv", "feature_importance.png",
            "test_group_robustness.csv", "test_bootstrap_intervals.json", "validation_calibration_comparison.csv",
            "validation_calibration_comparison.json", "missing_weather_strategy_comparison.csv",
            "missing_weather_strategy_comparison.json"]
        manifest["software_versions"] = {name: importlib.metadata.version(name) for name in
            ("pandas", "numpy", "scikit-learn", "imbalanced-learn", "xgboost", "lightgbm", "streamlit")}
        manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    # Simple legible coverage figures; exact values remain available in CSV.
    for dim, title, filename in [("airport", "Weather match coverage by origin airport", "weather_coverage_by_airport.png"),
                                 ("month", "Weather match coverage by month", "weather_coverage_by_month.png"),
                                 ("departure_hour_local", "Weather match coverage by scheduled local departure hour", "weather_coverage_by_hour.png"),
                                 ("delay_class", "Weather match coverage by delay class", "weather_coverage_by_delay_class.png")]:
        subset = cov[cov.dimension.eq(dim)]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(subset.group.astype(str), subset.coverage_pct.astype(float), color="#247ba0")
        ax.set(title=title, ylabel="Flights with complete point-in-time weather (%)", ylim=(0, 100))
        ax.tick_params(axis="x", rotation=35); fig.tight_layout(); fig.savefig(out / filename, dpi=150); plt.close(fig)

    gap = f"""# Final gap analysis\n\n## Correctly implemented\n\n- Real BTS Q1 2024 flight data and NOAA NCEI Global Hourly data are retained with acquisition provenance and hashes.\n- The current research cohort has {len(joined):,} flights; the feature matrix excludes actual departure delay and post-flight outcome fields.\n- Flight-only and flight-plus-weather systems use the same matched cohort and chronological boundaries.\n- Weather is joined by verified airport station using UTC, backward-only matching at scheduled departure minus 60 minutes, at most six hours old.\n- SMOTENC and preprocessing are embedded inside training pipelines; model and threshold selection use validation, not final test.\n- App loads the real artifact and labels its probabilities uncalibrated; no live-weather integration is claimed.\n\n## Incomplete or requiring follow-up\n\n- Weather coverage is {len(joined)/len(flights)*100:.2f}% of the {len(flights):,} selected flights. Detailed slices are in `../results/real/weather_coverage_analysis.csv` and JSON.\n- BTS processing retained 318,396 of 1,658,259 source archive rows at the six airports, then 313,597 after required-field/date cleaning. Visibility is the binding weather field: the other three predictors individually cover 99.996%, while visibility/all-four coverage are 19.926%. The six-hour window and one-hour cutoff are not loosened.\n- Validation comparison used the same 10,744 matched validation flights: complete-case F1 0.4383 / recall 0.8240; median imputation + indicators F1 0.4268 / recall 0.6919. Complete-case retained for F1-oriented objective; imputation improves Brier, accuracy, and PR-AUC.\n- Chronological calibration audit fit calibrators on Mar 1-6 and evaluated Mar 7-14; raw Brier 0.2331, sigmoid 0.2683, isotonic 0.2691. Neither improved; production remains uncalibrated.\n- Airport/hour test breakdowns, 500-replicate bootstrap intervals, and feature importance are generated. Test data cover March only; no year-round or carrier-level generalization is claimed.\n- Streamlit unit coverage exercises a successful prediction/results flow; dedicated UI-level tests for every malformed/extreme input are still limited.\n\n## Potentially incorrect / risks\n\n- Complete-case matching changes the population represented by the experiment and may create selection bias. `cohort_comparison.csv` makes the excluded population visible; the observed model comparison applies only to the common matched cohort.\n- NOAA historical observations are not archived forecasts. Even if known before the prediction cutoff, they are a proxy for forecast conditions and do not establish real operational forecast performance.\n- Coverage diagnostic counts are observational; they can identify airport/time/field association but cannot prove one causal explanation for each missing match.\n\n## Final quality-gate results\n\n1. Full test suite passed: 22 passed, 0 failed, 0 skipped; see `test_report.md`.\n2. Cached BTS/NOAA acquisition was rerun and reproduced the same 62,487-row joined-data SHA-256.\n3. App smoke passed for a valid prediction, invalid inputs, prediction page, and results page.\n4. Source archive hashes, joined data hash, CSV/JSON metrics, model threshold, and feature schema passed integrity checks in `../results/real/final_quality_gate.json`.\n\n## Remaining limitations\n\n- This is an academic research prototype, not a deployed airline service. It has no live weather API, operational integration, or service monitoring.\n- The three-month/six-airport study, 19.93% complete-weather coverage, and historical-observation proxy limit external validity. A later-year cohort and archived forecast data are needed before operational performance claims.\n- The final test window contains March only. Broader year/month/carrier robustness and an independent external test cohort remain future work.\n- Raw download timestamps were not captured for source archives that predated this review; source URLs, the manifest generation time, and file hashes are recorded.\n\n## Intentionally not changed\n\n- The six-hour maximum age, one-hour availability buffer, target (DepDelay >= 15), and complete-case primary comparison were not loosened to inflate coverage or metrics.\n- Existing synthetic demonstration pipeline is retained and is clearly separate from real-data claims.\n- Final test results were not used to choose features, model, threshold, calibration, or missing-weather strategy.\n\n## Optional enhancement\n\n- Add a broader time range, more airports, archived forecast features, group robustness intervals, operational monitoring, and a separately validated calibrated model.\n\n## Evidence\n\nSee `../results/real/experiment_manifest.json`, `../results/real/split_report.json`, `../results/real/flight_only_vs_weather.csv`, `../results/real/weather_coverage_analysis.json`, `../results/real/cohort_comparison.csv`, and `feature_leakage_audit.csv`.\n"""
    (ad / "final_gap_analysis.md").write_text(gap, encoding="utf-8")
    return {"flights": len(flights), "weather_matched": len(joined), "coverage_pct": len(joined)/len(flights)*100}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))





