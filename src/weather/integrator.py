"""
Weather Integration Module.
Performs precise multi-key join between Flight records and Hourly Weather observations.
"""

import pandas as pd
import json
import os

def integrate_flight_weather(df_flights: pd.DataFrame, df_weather: pd.DataFrame, report_path=None) -> pd.DataFrame:
    """
    Integrates flight dataset with origin airport weather data.
    
    Join keys:
    Flight (flight_date, origin_airport, scheduled_dep_hour) <-> Weather (date, airport_code, hour)
    """
    initial_rows = len(df_flights)
    
    # Ensure datetime format matching
    flights = df_flights.copy()
    weather = df_weather.copy()
    
    flights['flight_date_dt'] = pd.to_datetime(flights['flight_date'])
    weather['weather_date_dt'] = pd.to_datetime(weather['date'])
    keys = ['weather_date_dt', 'airport_code', 'hour']
    duplicate_matches = int(weather.duplicated(keys, keep=False).sum())
    
    # Perform Left Join to preserve all flight records
    merged = pd.merge(
        flights,
        weather,
        left_on=['flight_date_dt', 'origin_airport', 'scheduled_dep_hour'],
        right_on=['weather_date_dt', 'airport_code', 'hour'],
        how='left', validate='many_to_one',
        indicator='_weather_merge',
        suffixes=('', '_weather')
    )
    
    final_rows = len(merged)
    
    # Cleanup redundant join columns
    cols_to_drop = ['flight_date_dt', 'weather_date_dt', 'date', 'airport_code', 'hour']
    for col in cols_to_drop:
        if col in merged.columns:
            merged = merged.drop(columns=[col])
            
    # Check for missing weather features post-join
    weather_cols = ['temperature_c', 'humidity_pct', 'wind_speed_kmh', 'visibility_km', 'precipitation_mm', 'pressure_hpa']
    unmatched_count = int((merged['_weather_merge'] == 'left_only').sum())
    missing_count = merged['temperature_c'].isnull().sum()
    
    # Impute default weather averages if any missing match
    defaults = {"temperature_c": 15.0, "humidity_pct": 65.0, "wind_speed_kmh": 0.0,
                "visibility_km": 10.0, "precipitation_mm": 0.0, "pressure_hpa": 1013.25}
    for col in weather_cols:
        if col in merged.columns and merged[col].isnull().sum() > 0:
            median = merged[col].median()
            merged[col] = merged[col].fillna(median if pd.notna(median) else defaults[col])
            
    if 'weather_condition' in merged.columns:
        merged['weather_condition'] = merged['weather_condition'].fillna('Clear')
        
    report = {
        "total_flights": int(initial_rows), "matched_flights": int(final_rows - unmatched_count),
        "unmatched_flights": unmatched_count, "missing_temperature_values_before_imputation": int(missing_count), "duplicate_weather_key_rows": duplicate_matches,
        "duplicate_flight_weather_matches": int(final_rows - initial_rows),
        "missing_weather_values_after_imputation": int(merged[weather_cols].isna().sum().sum()),
        "merged_records": int(final_rows), "timezone_assumption": "Naive local airport date/hour; source timezone is unspecified.",
    }
    if report_path:
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2)
    print(f"Weather Integration Audit:")
    print(f" - Flights Before Join: {initial_rows}")
    print(f" - Flights After Join: {final_rows}")
    print(f" - Unmatched Flights Imputed: {unmatched_count} ({(unmatched_count/initial_rows)*100:.2f}%)")
    
    return merged.drop(columns=['_weather_merge'])
