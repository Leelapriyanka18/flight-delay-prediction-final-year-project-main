"""Input coverage and weather scenario regression tests, without fitting."""
import numpy as np
import pandas as pd
import pytest
from src.prediction.predict import FlightDelayPredictor, SUPPORTED_ORIGINS
from src.prediction.model_sources import CORRECTED_MODEL, CORRECTED_MANIFEST, CORRECTED_EXPERIMENT


@pytest.fixture(scope='module')
def predictor():
    return FlightDelayPredictor(str(CORRECTED_MODEL), CORRECTED_MANIFEST)


@pytest.fixture
def query():
    return dict(carrier='AA', origin_airport='ATL', destination_airport='LAX',
                flight_date='2024-03-20', scheduled_dep_hour=17, scheduled_arr_hour=20,
                distance_km=1500, scheduled_elapsed_time_min=180, temperature_c=22,
                humidity_pct=65, wind_speed_kmh=15, visibility_km=10)


@pytest.mark.parametrize('origin', SUPPORTED_ORIGINS)
def test_each_supported_origin(predictor, query, origin):
    query.update(origin_airport=origin, destination_airport='ORD' if origin == 'LAX' else 'LAX')
    assert predictor.predict_single(query)['prediction'] in {'ON TIME', 'DELAYED'}


@pytest.mark.parametrize('origin', ['MIA', 'SEA', 'DEN', 'CLT', 'ZZZ'])
def test_unsupported_origin_is_explained(predictor, query, origin):
    with pytest.raises(ValueError, match='evaluated only for ATL, DFW, JFK, LAX, ORD, SFO'):
        predictor.predict_single({**query, 'origin_airport': origin})


def test_destinations_are_not_restricted_to_six_origins(predictor, query):
    assert 'MIA' in predictor.category_options['destination_airport']
    predictor.predict_single({**query, 'destination_airport': 'MIA'})


@pytest.mark.parametrize('field', ['carrier', 'destination_airport'])
def test_unseen_categories_rejected(predictor, query, field):
    with pytest.raises(ValueError, match=field):
        predictor.predict_single({**query, field: 'ZZZ'})


@pytest.mark.parametrize('field', ['carrier', 'origin_airport', 'destination_airport', 'flight_date',
    'temperature_c', 'humidity_pct', 'wind_speed_kmh', 'visibility_km'])
@pytest.mark.parametrize('value', [None, float('nan'), ''])
def test_missing_values(predictor, query, field, value):
    with pytest.raises(ValueError):
        predictor.predict_single({**query, field: value})


@pytest.mark.parametrize('changes', [
    {'scheduled_dep_hour': True}, {'scheduled_arr_hour': 2.5}, {'scheduled_dep_hour': -1},
    {'distance_km': True}, {'distance_km': float('inf')}, {'scheduled_elapsed_time_min': 0},
    {'temperature_c': -91}, {'temperature_c': 61}, {'humidity_pct': -1}, {'humidity_pct': 101},
    {'wind_speed_kmh': -1}, {'wind_speed_kmh': 401}, {'visibility_km': -1}, {'visibility_km': 101},
    {'humidity_pct': True}, {'flight_date': 20240320}, {'flight_date': '2024-02-30'},
    {'flight_date': '2024-03-20T12:00:00'}, {'flight_date': []},
])
def test_invalid_ranges_and_types(predictor, query, changes):
    with pytest.raises(ValueError):
        predictor.predict_single({**query, **changes})


def test_calendar_is_derived_and_exact_schema_is_passed(predictor, query, monkeypatch):
    original = predictor.model.predict_proba
    captured = []
    def capture(frame):
        captured.append(frame.copy())
        return original(frame)
    monkeypatch.setattr(predictor.model, 'predict_proba', capture)
    predictor.predict_single({**query, 'month': 99, 'day_of_week': -1, 'season': 100,
                              'is_peak_hour': 99, 'pressure_hpa': 1013, 'weather_condition': 'Rain'})
    frame = captured[0]
    assert list(frame.columns) == predictor.num_cols + predictor.cat_cols
    assert frame.shape == (1, 17)
    assert frame.iloc[0]['month'] == 3 and frame.iloc[0]['day_of_week'] == 2
    assert frame.iloc[0]['season'] == 2 and frame.iloc[0]['is_peak_hour'] == 1
    assert frame.iloc[0]['is_weekend'] == 0 and frame.iloc[0]['day'] == 20


def test_identical_simulation_and_context_separation(predictor, query):
    same = predictor.simulate_weather(query, {})
    assert same['baseline'] == same['scenario']
    assert same['delay_probability_change_pp'] == 0
    assert not same['classification_changed']
    warning = predictor.simulate_weather(query, {'precipitation_mm': 5, 'weather_condition': 'Thunderstorm', 'pressure_hpa': 980})
    assert warning['baseline']['delay_probability'] == warning['scenario']['delay_probability']
    assert warning['baseline']['risk_factors'] != warning['scenario']['risk_factors']
    assert warning['delay_probability_change_pp'] == 0


@pytest.mark.parametrize('field,value', [('temperature_c', 5), ('humidity_pct', 95),
    ('wind_speed_kmh', 50), ('visibility_km', 1)])
def test_each_simulator_predictor_uses_same_backend(predictor, query, field, value):
    before = query.copy()
    result = predictor.simulate_weather(query, {field: value})
    assert result['scenario'] == predictor.predict_single({**query, field: value})
    assert query == before


def test_simulator_classification_change_and_invalid_input(predictor, query, monkeypatch):
    def probability(frame):
        p = .5 if frame.iloc[0]['wind_speed_kmh'] > 30 else .1
        return np.array([[1 - p, p]])
    monkeypatch.setattr(predictor.model, 'predict_proba', probability)
    result = predictor.simulate_weather(query, {'wind_speed_kmh': 50})
    assert result['classification_changed']
    assert result['delay_probability_change_pp'] == 40
    with pytest.raises(ValueError):
        predictor.simulate_weather(query, {'humidity_pct': 101})
    with pytest.raises(ValueError, match='only weather'):
        predictor.simulate_weather(query, {'origin_airport': 'DFW'})


def test_flight_only_requires_exactly_thirteen_features(query):
    predictor = FlightDelayPredictor(str(CORRECTED_EXPERIMENT / 'flight_only_lightgbm.joblib'))
    flight = {k: v for k, v in query.items() if k not in ['temperature_c', 'humidity_pct', 'wind_speed_kmh', 'visibility_km']}
    assert len(predictor.num_cols + predictor.cat_cols) == 13
    assert predictor.predict_single(flight)['prediction'] in {'ON TIME', 'DELAYED'}

def test_simulator_uses_unrounded_scores(predictor, query, monkeypatch):
    def probability(frame):
        p = predictor.threshold + (.00001 if frame.iloc[0]["wind_speed_kmh"] > 30 else -.00001)
        return np.array([[1-p, p]])
    monkeypatch.setattr(predictor.model, "predict_proba", probability)
    result = predictor.simulate_weather(query, {"wind_speed_kmh": 50})
    assert result["classification_changed"]
    assert result["delay_probability_change_pp"] == pytest.approx(.002)


@pytest.mark.parametrize("field", ["departure_minute", "arrival_minute"])
@pytest.mark.parametrize("minute", [-1, 60, 3.5, True, "30"])
def test_invalid_schedule_minutes(predictor, query, field, minute):
    with pytest.raises(ValueError, match=field):
        predictor.predict_single({**query, field: minute})
