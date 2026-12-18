from datetime import date, datetime, UTC
from io import BytesIO
import json

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.prediction.predict import FlightDelayPredictor
from src.prediction.schedules import lookup
from src.weather import automatic as wx


@pytest.fixture(scope="module")
def model():
    return FlightDelayPredictor()


@pytest.mark.parametrize("origin", list(wx.AIRPORTS))
def test_observation(origin, model):
    assert origin in model.supported_origins
    values, source = wx.weather(origin, datetime(2024, 3, 20, 12))
    assert set(values) == set(wx.KEYS[:4]) and "NOAA" in source
    assert all(np.isfinite(v) for v in values.values())


@pytest.mark.parametrize("local", [datetime(2024, 3, 10, 2), datetime(2024, 11, 3, 1)])
def test_clock_change(local):
    with pytest.raises(ValueError, match="clock change"):
        wx.cutoff("ATL", local)


def test_no_current_substitution():
    with pytest.raises(ValueError, match="archive"):
        wx.weather("ORD", datetime(2023, 2, 3))
    with pytest.raises(ValueError, match="window"):
        wx.weather("ORD", datetime(2028, 2, 3), datetime(2027, 2, 3, tzinfo=UTC))


@pytest.mark.parametrize("invalid", ["", "DL555", "-7", "0", "12345"])
def test_invalid_number(invalid, model):
    with pytest.raises(ValueError):
        lookup(date(2024, 3, 20), "DL", invalid, model)


def test_schedule_and_explanation(model):
    day = date(2024, 3, 20)
    legs = lookup(day, "DL", "555", model)
    assert ("ATL", "LAS", "1135", "1313", 278, 1747 * 1.609344) in legs.values()
    with pytest.raises(ValueError):
        lookup(day, "DL", "9999", model)
    with pytest.raises(ValueError):
        lookup(date(2025, 3, 20), "DL", "555", model)
    values, source = wx.weather("ATL", datetime(2024, 3, 20, 11, 35))
    row = dict(carrier="DL", origin_airport="ATL", destination_airport="LAS", flight_date=day,
               scheduled_dep_hour=11, departure_minute=35, scheduled_arr_hour=13, arrival_minute=13,
               scheduled_elapsed_time_min=278, distance_km=1747 * 1.609344, weather_source=source, **values)
    res = model.predict_single(row)
    base, contributions = model.explain(row)
    assert len(contributions) == 17 and "precipitation_mm" not in contributions
    assert 1/(1+np.exp(-base-sum(contributions.values()))) == pytest.approx(res["delay_probability"], abs=.000051)
    cert = model.generate_audit_certificate(row, res)
    assert all(x in cert for x in [source, "11:35", "13:13", model.experiment_id, "Prediction UTC"])


@pytest.mark.parametrize("failure", ["timeout", "missing", "wrong_time", "units", "wind_units", "null", "valid"])
def test_forecast_contract(monkeypatch, failure):
    def response(url, timeout):
        assert timeout and "start_date=2027-03-20" in url
        if failure == "timeout":
            raise TimeoutError()
        hourly = {key: [v] for key,v in zip(wx.FIELDS,[10,70,15,12340,3,980,95])}
        hourly["time"] = ["2027-03-20T14:00" if failure == "wrong_time" else "2027-03-20T15:00"]
        if failure == "missing":
            del hourly["wind_speed_10m"]
        if failure == "null":
            hourly["visibility"] = [None]
        return BytesIO(json.dumps(dict(hourly=hourly, utc_offset_seconds=0,
            hourly_units=dict(zip(wx.FIELDS, ["°C", "%", "mph" if failure == "wind_units" else "km/h",
                "km" if failure == "units" else "m", "mm", "hPa", "wmo code"])))).encode())
    monkeypatch.setattr(wx, "urlopen", response)
    args = ("ATL", datetime(2027, 3, 20, 12, 15), datetime(2027, 3, 19, tzinfo=UTC))
    if failure == "valid":
        values, source = wx.weather(*args)
        assert values["visibility_km"] == 12.34 and values["weather_condition"] == "Thunderstorm"
        assert "15:00" in source
    else:
        with pytest.raises(ValueError, match="Forecast unavailable"):
            wx.weather(*args)


def test_automatic_page():
    app = AppTest.from_file("../app/app.py", default_timeout=100).run()
    app.selectbox[0].set_value("DL")
    app.toggle[0].set_value(True).run()
    app.text_input[0].set_value("555").run()
    next(x for x in app.selectbox if x.label == "Weather source").set_value("Automatic Weather Prediction").run()
    app.button[0].click().run()
    assert not app.error and not app.exception and not app.warning
    assert any("NOAA Global Hourly" in x.value for x in app.caption)
    assert any("Log-odds contribution" in x.value.columns for x in app.dataframe)
    assert any("Predicted class:" in x.value for x in app.caption)
    app.radio[0].set_value("What-If Weather Simulator").run()
    app.toggle[0].set_value(True).run()
    assert not app.exception and app.slider[2].value == 55
    assert app.metric[0].value != app.metric[1].value



def test_archive_skips_incomplete_reports_and_preserves_march_window():
    # JFK 10:58 lacks wind and visibility. Late ATL departure crosses into April UTC.
    _, jfk = wx.weather("JFK", datetime(2024, 3, 18, 8))
    _, atl = wx.weather("ATL", datetime(2024, 3, 31, 21, 52))
    assert "valid 2024-03-18T10:51:00" in jfk
    assert "valid 2024-03-31T23:52:00" in atl


def test_raw_decision_survives_display_rounding(model):
    values, _ = wx.weather("DFW", datetime(2024, 3, 18, 22, 6))
    row = dict(carrier="OH", origin_airport="DFW", destination_airport="JAN",
               flight_date="2024-03-18", scheduled_dep_hour=22, scheduled_arr_hour=23,
               scheduled_elapsed_time_min=87, distance_km=408*1.609344, **values)
    r = model.predict_single(row)
    assert r["raw_delay_probability"] == pytest.approx(0.22995804258483732, abs=1e-10)
    assert r["delay_probability"] == .23 and r["prediction"] == "ON TIME"
    assert "22.995804%" in model.generate_audit_certificate(row,r)


def test_manual_state_changes_and_weather_mapping(model):
    app = AppTest.from_file("../app/app.py", default_timeout=80).run()
    app.button[0].click().run()
    assert any("Delay probability: 20.15%" in c.value for c in app.caption)
    for widget, v in zip(app.slider, [18.,77.,23.,6.], strict=True):
        widget.set_value(v)
    app.run()
    assert not any("Predicted class:" in c.value for c in app.caption)
    app.button[0].click().run()
    row = dict(carrier="UA", origin_airport="SFO", destination_airport="ORD",
               flight_date="2024-03-20", scheduled_dep_hour=6, scheduled_arr_hour=12,
               scheduled_elapsed_time_min=257, distance_km=2970.849024,
               temperature_c=18., humidity_pct=77., wind_speed_kmh=23., visibility_km=6.)
    score = model.predict_single(row)["raw_delay_probability"]
    assert any(f"Delay probability: {score*100:.2f}%" in c.value for c in app.caption)
    next(x for x in app.selectbox if x.label=="Weather source").set_value("Automatic Weather Prediction").run()
    app.button[0].click().run()
    assert any("Delay probability: 9.59%" in c.value for c in app.caption)


def test_automatic_submission_rechecks_availability(monkeypatch):
    app = AppTest.from_file("../app/app.py", default_timeout=100).run()
    mode = next(x for x in app.selectbox if x.label == "Weather source")
    mode.set_value("Automatic Weather Prediction").run()
    assert any("NOAA Global Hourly" in x.value for x in app.caption)

    def unavailable(origin, local):
        raise ValueError("Past cutoff. Choose manual weather.")

    monkeypatch.setattr(wx, "weather", unavailable)
    app.button[0].click().run()
    assert any("Past cutoff" in x.value for x in app.error)
    assert not any("Predicted class:" in x.value for x in app.caption)
    next(x for x in app.selectbox if x.label == "Weather source").set_value("Manual Weather Prediction").run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert any("Predicted class:" in x.value for x in app.caption)
