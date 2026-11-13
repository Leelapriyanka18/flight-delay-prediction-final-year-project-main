import numpy as np
import pandas as pd
import pytest
import warnings
import joblib
from pathlib import Path

from src.real_data.acquire import _token, _weather_row, match_weather, scheduled_prediction_timestamp_utc, scheduled_prediction_timestamps_utc
from src.real_data.mcnemar_evaluation import run as run_mcnemar
from src.real_data.train import FLIGHT_CAT, FLIGHT_NUM, WEATHER_NUM, _majority_baseline_metrics, _metrics, _pipeline, _prepare, _split, _threshold
from sklearn.linear_model import LogisticRegression


def test_noaa_visibility_parses_ten_mile_values_and_missing_sentinel():
    assert _token("016093,5,N,5", divisor=1000) == pytest.approx(16.093)
    assert _token("999999,9,9,9", divisor=1000) is None
    assert _token("+9999,9", divisor=10) is None
    row = {"DATE": "2024-01-01T00:00:00", "TMP": "+0050,1", "DEW": "+0020,1",
           "WND": "180,1,N,0010,1", "VIS": "016093,5,N,5"}
    assert _weather_row(row, "ATL", "station")["visibility_km"] == pytest.approx(16.093)


def test_real_model_artifact_loads_without_deprecation_warnings():
    artifact_path = Path("models/real_flight_weather.joblib")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        artifact = joblib.load(artifact_path)
    assert artifact["system"] == "flight_plus_weather"


def test_weather_match_is_same_station_and_never_future():
    flights = pd.DataFrame({
        "flight_id": ["a", "b"], "origin_airport": ["ATL", "ATL"],
        "prediction_timestamp_utc": pd.to_datetime(["2024-01-01 10:30", "2024-01-01 12:00"]),
    })
    weather = pd.DataFrame({
        "station_id": ["station-a", "station-a", "station-b"],
        "weather_timestamp_utc": pd.to_datetime(["2024-01-01 10:00", "2024-01-01 11:00", "2024-01-01 10:20"]),
        "temperature_c": [5., 6., 100.], "humidity_pct": [50., 51., 100.],
        "wind_speed_kmh": [12., 13., 0.], "visibility_km": [10., 10., 100.],
    })
    matched = match_weather(flights, weather, {"ATL": "station-a"})
    assert matched.flight_id.tolist() == ["a", "b"]
    assert (matched.weather_timestamp_utc <= matched.prediction_timestamp_utc).all()
    assert matched.temperature_c.tolist() == [5., 6.]
    assert matched.weather_age_minutes.tolist() == [30., 60.]


def test_weather_match_drops_stale_weather_and_never_fills_forward():
    flights = pd.DataFrame({"flight_id": ["a"], "origin_airport": ["ATL"],
                           "prediction_timestamp_utc": pd.to_datetime(["2024-01-01 20:00"])})
    weather = pd.DataFrame({"station_id": ["station-a"],
                            "weather_timestamp_utc": pd.to_datetime(["2024-01-01 10:00"]),
                            "temperature_c": [5.], "humidity_pct": [50.], "wind_speed_kmh": [12.], "visibility_km": [10.]})
    assert match_weather(flights, weather, {"ATL": "station-a"}).empty


def test_timezone_conversion_uses_airport_local_time_and_one_hour_buffer():
    # 08:00 at ATL in winter is 13:00 UTC; information cutoff is 12:00 UTC.
    result = scheduled_prediction_timestamp_utc("2024-01-15", 800, "America/New_York")
    assert result == pd.Timestamp("2024-01-15 12:00:00")
    # DST spring-forward wall time does not exist and must not be guessed.
    assert pd.isna(scheduled_prediction_timestamp_utc("2024-03-10", 230, "America/New_York"))
    assert pd.isna(scheduled_prediction_timestamp_utc("2024-01-15", 1260, "America/New_York"))
    vector = scheduled_prediction_timestamps_utc(pd.Series(["2024-01-15", "2024-03-10"]),
        pd.Series([800, 230]), "America/New_York")
    assert vector.iloc[0] == pd.Timestamp("2024-01-15 12:00:00")
    assert pd.isna(vector.iloc[1])


def test_weather_match_rejects_unknown_station_and_outside_age_window():
    flights = pd.DataFrame({"flight_id": ["unknown", "stale"],
        "origin_airport": ["ZZZ", "ATL"],
        "prediction_timestamp_utc": pd.to_datetime(["2024-01-01 12:00", "2024-01-01 12:00"])})
    weather = pd.DataFrame({"station_id": ["station-a"],
        "weather_timestamp_utc": pd.to_datetime(["2024-01-01 05:59"]),
        "temperature_c": [5.], "humidity_pct": [50.], "wind_speed_kmh": [12.], "visibility_km": [10.]})
    assert match_weather(flights, weather, {"ATL": "station-a"}).empty


def test_weather_match_observation_is_strictly_before_scheduled_departure():
    # prediction_timestamp is already scheduled departure minus 60 minutes.
    flights = pd.DataFrame({"flight_id": ["a"], "origin_airport": ["ATL"],
        "prediction_timestamp_utc": pd.to_datetime(["2024-01-01 12:00"])})
    weather = pd.DataFrame({"station_id": ["station-a"],
        "weather_timestamp_utc": pd.to_datetime(["2024-01-01 12:00"]),
        "temperature_c": [5.], "humidity_pct": [50.], "wind_speed_kmh": [12.], "visibility_km": [10.]})
    matched = match_weather(flights, weather, {"ATL": "station-a"})
    scheduled = matched.prediction_timestamp_utc + pd.Timedelta(minutes=60)
    assert (matched.weather_timestamp_utc < scheduled).all()


def test_real_training_rejects_future_weather_and_target_predictor():
    base = {"scheduled_dep_hour": 8, "scheduled_arr_hour": 10, "distance_km": 100.,
            "scheduled_elapsed_time_min": 60., "month": 1, "day": 2, "day_of_week": 1,
            "is_weekend": 0, "season": 1, "is_peak_hour": 1, "carrier": "X",
            "origin_airport": "ATL", "destination_airport": "ORD", "temperature_c": 3.,
            "humidity_pct": 50., "wind_speed_kmh": 5., "visibility_km": 10.,
            "flight_date": "2024-01-01", "is_delayed": 0,
            "prediction_timestamp_utc": "2024-01-01 08:00", "weather_timestamp_utc": "2024-01-01 07:00"}
    assert len(_prepare(pd.DataFrame([base]))) == 1
    future = {**base, "weather_timestamp_utc": "2024-01-01 08:01"}
    with pytest.raises(AssertionError, match="leakage"):
        _prepare(pd.DataFrame([future]))
    assert not ({"dep_delay_min", "DepDelay", "ArrDelay", "arrival_delay"} & set(FLIGHT_NUM + FLIGHT_CAT + WEATHER_NUM))


def test_chronological_real_split_is_disjoint_and_pipeline_uses_smote_nc():
    dates = pd.date_range("2024-01-01", periods=60)
    frame = pd.DataFrame({"flight_date": dates, "prediction_timestamp_utc": dates,
                          "flight_id": np.arange(60)})
    train, validation, test, _ = _split(frame)
    assert set(train.flight_date).isdisjoint(validation.flight_date)
    assert set(train.flight_date).isdisjoint(test.flight_date)
    assert set(validation.flight_date).isdisjoint(test.flight_date)
    pipeline = _pipeline(["number"], ["category"], LogisticRegression(max_iter=100))
    x = pd.DataFrame({"number": np.arange(20, dtype=float), "category": ["A", "B"] * 10})
    y = np.array([0] * 12 + [1] * 8)
    pipeline.fit(x, y)
    assert pipeline.named_steps["smote"].__class__.__name__ == "SMOTENC"
    assert pipeline.predict_proba(x).shape == (20, 2)


def test_majority_baseline_uses_training_prevalence_and_fixed_threshold():
    row = _majority_baseline_metrics(np.array([0, 0, 0, 1]), np.array([0, 1]), np.array([0, 1]))
    assert row["threshold"] == .5
    assert row["threshold_selection"].startswith("fixed")
    assert row["recall"] == 0
    assert row["f1"] == 0
    assert row["roc_auc"] == .5
    assert row["accuracy"] == .5


def test_metrics_include_specificity_and_confusion_counts():
    row = _metrics(np.array([0, 0, 1, 1]), np.array([.1, .8, .6, .2]), .5)
    assert row["specificity"] == .5
    assert (row["true_negatives"], row["false_positives"], row["false_negatives"], row["true_positives"]) == (1, 1, 1, 1)


def test_threshold_selection_uses_supplied_validation_labels_and_grid():
    threshold = _threshold(np.array([0, 0, 1, 1]), np.array([.1, .4, .4, .9]))
    assert np.isclose(threshold, .4)
    assert .10 <= threshold <= .90
    assert np.isclose(threshold * 100, round(threshold * 100))


def test_mcnemar_evaluation_uses_paired_predictions_and_frozen_thresholds(tmp_path):
    predictions = pd.DataFrame({
        "is_delayed": [1, 0, 1, 0],
        "flight_only_probability": [.9, .9, .4, .1],
        "flight_weather_probability": [.1, .1, .8, .8],
    })
    comparison = pd.DataFrame({
        "model": ["XGBoost", "XGBoost"],
        "system": ["flight_only", "flight_plus_weather"],
        "threshold": [.5, .5],
    })
    predictions_path = tmp_path / "predictions.csv"
    comparison_path = tmp_path / "comparison.csv"
    output_path = tmp_path / "mcnemar.csv"
    predictions.to_csv(predictions_path, index=False)
    comparison.to_csv(comparison_path, index=False)

    result = run_mcnemar(predictions_path, comparison_path, output_path).iloc[0]

    assert result.flight_only_correct_weather_wrong == 2
    assert result.weather_correct_flight_only_wrong == 2
    assert result.same_correctness == 0
    assert result.discordant_pairs == 4
    assert result.exact_binomial_p_value == 1
    assert not result.test_used_for_selection
    assert output_path.exists()
