"""
Unit tests for data generation and cleaning modules.
"""

import os
import tempfile
import shutil
import pandas as pd
import pytest
from src.data_generator import generate_datasets
from src.data_processing.cleaner import clean_flight_data, clean_weather_data
from src.feature_engineering.pipeline import compute_historical_rates, chronological_split

def test_data_generation_and_cleaning():
    work_dir = tempfile.mkdtemp(prefix="flight-delay-test-", dir=os.getcwd())
    raw_dir = os.path.join(work_dir, "raw")
    try:
        generate_datasets(output_dir=raw_dir, num_flights=200, seed=123)
    
        flights_path = os.path.join(raw_dir, "flight_data.csv")
        weather_path = os.path.join(raw_dir, "weather_data.csv")
    
        assert os.path.exists(flights_path)
        assert os.path.exists(weather_path)
    
        df_f = pd.read_csv(flights_path)
        df_w = pd.read_csv(weather_path)
    
        assert len(df_f) == 200
        assert 'is_delayed' in df_f.columns
        assert 'weather_condition' in df_w.columns
    
        clean_f = clean_flight_data(df_f)
        clean_w = clean_weather_data(df_w)
    
        assert clean_f['is_delayed'].isnull().sum() == 0
        assert clean_w['temperature_c'].isnull().sum() == 0
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def test_target_is_derived_at_fifteen_minutes():
    frame = pd.DataFrame({"flight_date": ["2024-01-01"] * 3,
                          "scheduled_dep_hour": [8] * 3,
                          "scheduled_arr_hour": [10] * 3,
                          "dep_delay_min": [14, 15, 16],
                          "is_delayed": [1, 0, 0]})
    clean = clean_flight_data(frame)
    assert clean["is_delayed"].tolist() == [0, 1, 1]


def test_historical_rates_use_only_strictly_earlier_dates():
    frame = pd.DataFrame({
        "flight_date": ["2024-01-01", "2024-01-02", "2024-01-02", "2024-01-03"],
        "origin_airport": ["A", "A", "B", "A"], "carrier": ["X", "X", "Y", "X"],
        "is_delayed": [1, 0, 1, 0],
    })
    engineered, _ = compute_historical_rates(frame)
    changed = frame.copy()
    changed.loc[1, "is_delayed"] = 1 - changed.loc[1, "is_delayed"]
    engineered_changed, _ = compute_historical_rates(changed)
    # The changed row and its same-date peer may not see either Jan 2 target.
    assert engineered.loc[1, "origin_delay_rate"] == engineered_changed.loc[1, "origin_delay_rate"]
    assert engineered.loc[1, "carrier_delay_rate"] == engineered_changed.loc[1, "carrier_delay_rate"]
    assert engineered.loc[2, "origin_delay_rate"] == engineered_changed.loc[2, "origin_delay_rate"]


def test_chronological_split_keeps_dates_disjoint():
    frame = pd.DataFrame({"flight_date": pd.date_range("2024-01-01", periods=10).repeat(2)})
    train, validation, test, _ = chronological_split(frame)
    assert set(train.flight_date).isdisjoint(validation.flight_date)
    assert set(train.flight_date).isdisjoint(test.flight_date)
    assert set(validation.flight_date).isdisjoint(test.flight_date)
