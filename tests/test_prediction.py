"""
Unit tests for model prediction and inference pipeline.
"""

import os
from pathlib import Path
import pytest
import math
from src.prediction.predict import FlightDelayPredictor


@pytest.fixture(scope="module")
def real_predictor():
    if not Path("models/real_flight_weather.joblib").exists():
        pytest.skip("Real BTS/NOAA artifact is unavailable")
    return FlightDelayPredictor("models/real_flight_weather.joblib")


def demonstration_query(delayed=False):
    return {"carrier": "DL" if delayed else "UA",
            "origin_airport": "ATL" if delayed else "SFO", "destination_airport": "ORD",
            "flight_date": "2024-03-20", "scheduled_dep_hour": 17 if delayed else 6,
            "scheduled_arr_hour": 19 if delayed else 8,
            "distance_km": 975.262464 if delayed else 2970.849024,
            "scheduled_elapsed_time_min": 120, "temperature_c": 12 if delayed else 10,
            "humidity_pct": 55 if delayed else 40, "wind_speed_kmh": 14 if delayed else 3,
            "visibility_km": 10}


@pytest.mark.parametrize("delayed", [False, True])
def test_real_natural_outcomes_and_frozen_threshold(real_predictor, delayed):
    result = real_predictor.predict_single(demonstration_query(delayed))
    assert result["prediction"] == ("DELAYED" if delayed else "ON TIME")
    assert result["decision_threshold"] == pytest.approx(.21)
    for field in ["delay_probability", "ontime_probability"]:
        assert math.isfinite(result[field]) and 0 <= result[field] <= 1
    assert result["delay_probability"] + result["ontime_probability"] == pytest.approx(1, abs=1e-4)
    assert len(real_predictor.num_cols + real_predictor.cat_cols) == 17


def test_numeric_strings_are_normalized_without_mutating_input(real_predictor):
    query = {**demonstration_query(True), "precipitation_mm": 3.0}
    strings = {k: str(v) if isinstance(v, (int, float)) else v for k, v in query.items()}
    original = strings.copy()
    assert real_predictor.predict_single(strings) == real_predictor.predict_single(query)
    assert strings == original


@pytest.mark.parametrize("field", ["temperature_c", "humidity_pct", "wind_speed_kmh",
                                   "visibility_km", "precipitation_mm", "pressure_hpa"])
@pytest.mark.parametrize("value", ["bad", float("nan"), float("inf"), float("-inf"), None])
def test_nonfinite_and_invalid_weather_is_rejected(real_predictor, field, value):
    with pytest.raises(ValueError, match=field):
        real_predictor.predict_single({**demonstration_query(), field: value})


def test_optional_precipitation_absent_zero_and_negative(real_predictor):
    query = demonstration_query()
    assert real_predictor.predict_single(query) == real_predictor.predict_single({**query, "precipitation_mm": "0"})
    with pytest.raises(ValueError, match="precipitation_mm"):
        real_predictor.predict_single({**query, "precipitation_mm": -1})


def test_certificate_uses_predicted_class_probability(real_predictor):
    query = demonstration_query(True)
    result = real_predictor.predict_single(query)
    certificate = real_predictor.generate_audit_certificate(query, result)
    assert "PREDICTED CLASS PROBABILITY" in certificate
    assert "HIGHEST CLASS PROBABILITY" not in certificate
    assert "ON-TIME PROBABILITY" in certificate
    assert "DECISION THRESHOLD: 21.0%" in certificate

def test_prediction_inference():
    model_path = "models/proposed_model.joblib"
    if not os.path.exists(model_path):
        pytest.skip("Model artifact not yet trained. Run training first.")
        
    predictor = FlightDelayPredictor(model_path)
    
    query = {
        "flight_id": "TEST-01",
        "carrier": "AA",
        "origin_airport": "JFK",
        "destination_airport": "LAX",
        "flight_date": "2024-06-15",
        "scheduled_dep_hour": 18,
        "scheduled_arr_hour": 21,
        "distance_km": 3900,
        "scheduled_elapsed_time_min": 330,
        "temperature_c": 28.0,
        "humidity_pct": 85.0,
        "wind_speed_kmh": 35.0,
        "visibility_km": 2.5,
        "precipitation_mm": 5.0,
        "pressure_hpa": 1005.0,
        "weather_condition": "Thunderstorm"
    }
    
    res = predictor.predict_single(query)
    
    assert "prediction" in res
    assert res["prediction"] in ["ON TIME", "DELAYED"]
    assert 0.0 <= res["delay_probability"] <= 1.0
    assert len(res["risk_factors"]) > 0  # Severe weather triggers risk factors
    assert res["model_name"] == predictor.model_name
    assert res["decision_threshold"] == predictor.threshold
    predictor.threshold = 0.99
    assert predictor.predict_single(query)["prediction"] == "ON TIME"


def test_invalid_prediction_input_is_rejected():
    if not os.path.exists("models/proposed_model.joblib"):
        pytest.skip("Model artifact not yet trained. Run training first.")
    predictor = FlightDelayPredictor("models/proposed_model.joblib")
    with pytest.raises(ValueError, match="Missing required"):
        predictor.predict_single({"carrier": "AA"})


def test_real_model_artifact_loads_and_predicts_when_trained():
    model_path = "models/real_flight_weather.joblib"
    if not os.path.exists(model_path):
        pytest.skip("Real BTS/NOAA artifact is not available; run src.real_data.train first.")
    predictor = FlightDelayPredictor(model_path)
    assert predictor.is_real_model
    query = {"carrier": "DL", "origin_airport": "ATL", "destination_airport": "ORD",
             "flight_date": "2024-03-20", "scheduled_dep_hour": 17, "scheduled_arr_hour": 19,
             "distance_km": 1180, "scheduled_elapsed_time_min": 120,
             "temperature_c": 12, "humidity_pct": 55, "wind_speed_kmh": 14, "visibility_km": 10}
    result = predictor.predict_single(query)
    assert result["model_name"] == predictor.model_name
    assert 0 <= result["delay_probability"] <= 1
    assert result["probability_interpretation"].startswith("uncalibrated")
    assert result["decision_threshold"] == predictor.threshold
    assert result["model_name"] == predictor.model_name


def test_real_model_rejects_invalid_weather_with_supported_categories():
    model_path = "models/real_flight_weather.joblib"
    if not os.path.exists(model_path):
        pytest.skip("Real BTS/NOAA artifact is not available; run src.real_data.train first.")
    predictor = FlightDelayPredictor(model_path)
    query = {"carrier": "DL", "origin_airport": "ATL", "destination_airport": "ORD",
             "flight_date": "2024-03-20", "scheduled_dep_hour": 17, "scheduled_arr_hour": 19,
             "distance_km": 1180, "scheduled_elapsed_time_min": 120,
             "temperature_c": 12, "humidity_pct": 55, "wind_speed_kmh": 14, "visibility_km": 10}
    result = predictor.predict_single(query)
    assert 0 <= result["delay_probability"] <= 1
    with pytest.raises(ValueError, match="humidity_pct"):
        predictor.predict_single({**query, "humidity_pct": 101})
    with pytest.raises(ValueError, match="finite number"):
        predictor.predict_single({**query, "wind_speed_kmh": float("nan")})
    with pytest.raises(ValueError, match="requires manually supplied weather"):
        predictor.predict_single({k:v for k,v in query.items() if k != "visibility_km"})


@pytest.mark.parametrize("changes", [
    {"distance_km": -1}, {"scheduled_elapsed_time_min": -30},
    {"scheduled_dep_hour": 24}, {"temperature_c": -91},
    {"humidity_pct": 101}, {"wind_speed_kmh": -1},
    {"visibility_km": 101}, {"temperature_c": "extremely cold"},
    {"flight_date": "not-a-date"}, {"origin_airport": ""},
])
def test_real_predictor_rejects_malformed_and_out_of_range_values(changes):
    model_path = "models/real_flight_weather.joblib"
    if not os.path.exists(model_path):
        pytest.skip("Real model artifact is not available")
    predictor = FlightDelayPredictor(model_path)
    query = {"carrier": "DL", "origin_airport": "ATL", "destination_airport": "ORD",
        "flight_date": "2024-03-20", "scheduled_dep_hour": 17, "scheduled_arr_hour": 19,
        "distance_km": 1180, "scheduled_elapsed_time_min": 120,
        "temperature_c": 12, "humidity_pct": 55, "wind_speed_kmh": 14, "visibility_km": 10}
    with pytest.raises(ValueError):
        predictor.predict_single({**query, **changes})


@pytest.mark.parametrize("wrong_type", [None, [], "not-a-record"])
def test_predictor_rejects_wrong_input_type(wrong_type):
    predictor = FlightDelayPredictor("models/real_flight_weather.joblib")
    with pytest.raises(ValueError, match="mapping"):
        predictor.predict_single(wrong_type)


def test_model_artifact_missing_or_corrupt_fails_with_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        FlightDelayPredictor(str(tmp_path / "missing.joblib"))
    corrupt = tmp_path / "corrupt.joblib"
    corrupt.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="unreadable or corrupt"):
        FlightDelayPredictor(str(corrupt))


def test_project_zip_download_remains_absent_and_summary_download_is_kept():
    app_source = Path("app/app.py").read_text(encoding="utf-8")
    assert "st.download_button(" in app_source
    assert "Flight Delay Prediction Summary (.txt)" in app_source
    assert ".zip" not in app_source.lower()
