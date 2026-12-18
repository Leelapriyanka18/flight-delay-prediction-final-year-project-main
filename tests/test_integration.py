"""
Unit tests for weather data integration module.
"""

import pandas as pd
import pytest
from pathlib import Path
from src.weather.integrator import integrate_flight_weather

def test_weather_integration_integrity():
    df_f = pd.DataFrame([{
        "flight_id": "FL-101",
        "carrier": "AA",
        "origin_airport": "JFK",
        "destination_airport": "LAX",
        "flight_date": "2024-05-10",
        "scheduled_dep_hour": 14,
        "is_delayed": 0
    }])
    
    df_w = pd.DataFrame([{
        "airport_code": "JFK",
        "date": "2024-05-10",
        "hour": 14,
        "temperature_c": 22.5,
        "humidity_pct": 60.0,
        "wind_speed_kmh": 12.0,
        "visibility_km": 10.0,
        "precipitation_mm": 0.0,
        "pressure_hpa": 1012.0,
        "weather_condition": "Clear"
    }])
    
    df_merged = integrate_flight_weather(df_f, df_w)
    
    assert len(df_merged) == 1
    assert df_merged.iloc[0]['temperature_c'] == 22.5
    assert df_merged.iloc[0]['weather_condition'] == "Clear"


def test_missing_weather_is_reported_and_imputed(tmp_path=None):
    flights = pd.DataFrame([{"flight_id": "F1", "origin_airport": "JFK",
                             "flight_date": "2024-05-10", "scheduled_dep_hour": 14}])
    weather = pd.DataFrame([{"airport_code": "LAX", "date": "2024-05-10", "hour": 14,
                             "temperature_c": 20., "humidity_pct": 50., "wind_speed_kmh": 5.,
                             "visibility_km": 10., "precipitation_mm": 0., "pressure_hpa": 1013.,
                             "weather_condition": "Clear"}])
    merged = integrate_flight_weather(flights, weather)
    assert len(merged) == 1
    assert merged["weather_condition"].iloc[0] == "Clear"
    assert merged["temperature_c"].notna().all()


def test_streamlit_app_runs_prediction_and_results_page():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app" / "app.py", default_timeout=30).run()
    assert not app.exception
    by_label = {item.label: item for item in app.selectbox}
    assert by_label["Airline Carrier"].value == "UA"
    assert by_label["Origin Airport"].value == "SFO"
    assert by_label["Destination Airport"].value == "ORD"
    assert by_label["Scheduled Departure Time"].value == 6
    assert by_label["Scheduled Arrival Hour (destination local time)"].value == 12
    assert next(x for x in app.number_input if x.label == "Departure minute").value == 32
    assert next(x for x in app.number_input if x.label == "Arrival minute").value == 49
    assert app.date_input[0].value.isoformat() == "2024-03-20"
    assert next(x for x in app.number_input if x.label == "Flight Distance (km)").value == pytest.approx(2970.849024)
    assert next(x for x in app.number_input if x.label == "Scheduled Duration (min)").value == 257
    sliders = {x.label: x.value for x in app.slider}
    assert sliders["Temperature (°C)"] == 10
    assert sliders["Relative Humidity (%)"] == 40
    assert sliders["Wind Speed (km/h)"] == 3
    assert sliders["Visibility (km)"] == 10
    app.button[0].click().run()
    assert not app.exception
    assert any("Prediction Results" in str(item.value) for item in app.subheader)
    html = "\n".join(str(x.value) for x in app.markdown)
    assert "PREDICTION: NO DELAY" in html
    assert "Predicted Class Probability (Uncalibrated)" in html
    assert "Highest Class Probability" not in html
    assert any("On-time probability: 79.85%" in str(x.value) for x in app.caption)
    assert any("LightGBM" in str(x.value) for x in app.caption)
    assert any("full-training-frozen-v2" in str(x.value) for x in app.caption)
    assert any("Threshold**: 0.23" in str(x.value) for x in app.caption)
    app.radio[0].set_value("📊 Existing vs Proposed Results").run()
    assert not app.exception
    assert app.dataframe


def test_streamlit_delayed_example_and_internal_legacy_access():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app" / "app.py", default_timeout=30).run()
    fields = {x.label: x for x in app.selectbox}
    fields["Airline Carrier"].set_value("DL")
    fields["Origin Airport"].set_value("ATL")
    fields["Scheduled Departure Time"].set_value(17)
    fields["Scheduled Arrival Hour (destination local time)"].set_value(19)
    next(x for x in app.number_input if x.label == "Flight Distance (km)").set_value(975.262464)
    next(x for x in app.number_input if x.label == "Scheduled Duration (min)").set_value(120)
    for label, value in [("Temperature (°C)", 12.0), ("Relative Humidity (%)", 55.0), ("Wind Speed (km/h)", 14.0)]:
        next(x for x in app.slider if x.label == label).set_value(value)
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert any("PREDICTION: DELAYED" in str(x.value) for x in app.markdown)
    assert any("On-time probability: 41.22%" in str(x.value) and "Delay probability: 58.78%" in str(x.value) for x in app.caption)
    assert all(x.label != "Model source" for x in app.selectbox)
    from src.prediction.model_sources import MODEL_SOURCES, HISTORICAL_SOURCE, DEMO_SOURCE
    from src.prediction.predict import FlightDelayPredictor
    assert FlightDelayPredictor().model_name == "LightGBM"
    assert FlightDelayPredictor(MODEL_SOURCES[HISTORICAL_SOURCE]).model_name == "XGBoost"
    assert not FlightDelayPredictor(MODEL_SOURCES[DEMO_SOURCE]).is_real_model
    assert any("Real BTS/NOAA model" in str(x.value) for x in app.caption)


@pytest.mark.parametrize("flight_day", [(2024, 3, 31), (2024, 3, 10), (2024, 11, 3)])
def test_streamlit_arrival_hour_is_destination_local_and_independent_of_rollover(flight_day):
    from datetime import date
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app" / "app.py", default_timeout=30).run()
    fields = {x.label: x for x in app.selectbox}
    fields["Scheduled Departure Time"].set_value(23)
    fields["Scheduled Arrival Hour (destination local time)"].set_value(3)
    next(x for x in app.number_input if x.label == "Arrival minute").set_value(0)
    next(x for x in app.number_input if x.label == "Departure minute").set_value(0)
    app.date_input[0].set_value(date(*flight_day))
    app.button[0].click().run()
    assert not app.exception and not app.error
    summaries = [x.value for x in app.dataframe if "Flight input" in x.value.columns]
    assert len(summaries) == 1
    submitted = summaries[0].set_index("Flight input")["Submitted value"]
    assert submitted["Scheduled arrival (destination local)"] == "03:00"
    assert submitted["Flight date"] == date(*flight_day).isoformat()
    assert any("next-day arrivals" in str(x.value) for x in app.caption)


@pytest.mark.parametrize("failure, message", [
    (FileNotFoundError("missing"), "Missing model artifact"),
    (ValueError("corrupt"), "Corrupt or unreadable model artifact"),
    (AttributeError("old estimator"), "Incompatible model artifact"),
    (ModuleNotFoundError("missing dependency", name="unavailable_package"), "Missing model dependency"),
])
def test_streamlit_model_load_errors_never_fall_back(monkeypatch, failure, message):
    import streamlit as st
    import src.prediction.predict as prediction_module
    from streamlit.testing.v1 import AppTest
    original_load = prediction_module.joblib.load
    st.cache_resource.clear()
    def failing_load(path, *args, **kwargs):
        if str(path).endswith("flight_plus_weather_lightgbm.joblib"):
            raise failure
        return original_load(path, *args, **kwargs)
    monkeypatch.setattr(prediction_module.joblib, "load", failing_load)
    try:
        app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app" / "app.py", default_timeout=30).run()
        assert not app.exception
        assert any(message in str(x.value) for x in app.error)
        assert not any("Synthetic demonstration model" in str(x.value) for x in app.caption)
        assert not any("Model Artifact Loaded" in str(x.value) for x in app.markdown)
    finally:
        st.cache_resource.clear()


@pytest.mark.parametrize("airport, wind", [("ORD", 69.0), ("LAX", 15.0)])
def test_streamlit_simulator_edge_cases(airport, wind):
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app" / "app.py", default_timeout=30).run()
    app.radio[0].set_value("What-If Weather Simulator").run()
    next(x for x in app.selectbox if x.label == "Simulated Origin Airport").set_value(airport)
    next(x for x in app.slider if x.label == "Simulated Wind Speed (km/h)").set_value(wind)
    app.run()
    assert not app.exception and not app.error
    assert any(f"for {airport}" in str(x.value) for x in app.success)


def test_streamlit_coverage_and_identical_weather_simulation():
    from streamlit.testing.v1 import AppTest
    from src.prediction.predict import SUPPORTED_ORIGINS
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / 'app' / 'app.py', default_timeout=30).run()
    fields = {x.label: x for x in app.selectbox}
    assert set(fields['Origin Airport'].options) == set(SUPPORTED_ORIGINS)
    assert 'MIA' in fields['Destination Airport'].options
    app.radio[0].set_value('What-If Weather Simulator').run()
    assert not app.exception and not app.error
    sliders = {x.label: x for x in app.slider}
    assert sliders['Simulated Temperature (°C)'].value == 22
    assert sliders['Simulated Relative Humidity (%)'].value == 65
    metrics = {x.label: x for x in app.metric}
    baseline = metrics['Baseline delay probability (uncalibrated)'].value
    scenario = metrics['Scenario delay probability (uncalibrated)']
    assert scenario.value == baseline
    assert scenario.delta == '+0.00 percentage points'
    sliders['Simulated Precipitation (mm)'].set_value(5).run()
    assert not app.exception and not app.error
    metrics = {x.label: x for x in app.metric}
    assert metrics['Scenario delay probability (uncalibrated)'].value == baseline
    assert any('Active Precipitation' in str(x.value) for x in app.markdown)


def test_streamlit_methodology_about_and_summary_download():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app" / "app.py", default_timeout=30).run()
    app.button[0].click().run()
    assert not app.exception
    downloads = app.get("download_button")
    assert len(downloads) == 1
    assert "Prediction Summary (.txt)" in downloads[0].proto.label
    for page in ["Academic Methodology", "About Project"]:
        app.radio[0].set_value(page).run()
        assert not app.exception and app.subheader
