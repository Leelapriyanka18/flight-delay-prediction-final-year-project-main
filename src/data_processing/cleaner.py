"""
Data Cleaning & Preprocessing Module.
Handles raw flight and weather data validation, deduplication, missing value handling, and type conversions.
"""

import pandas as pd
import numpy as np

def clean_flight_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans raw flight data.
    """
    df = df.copy()
    # Deduplicate
    df = df.drop_duplicates()
    
    # Strip string columns
    str_cols = df.select_dtypes(include=['object', 'str']).columns
    for col in str_cols:
        df[col] = df[col].astype(str).str.strip()
        
    # Convert flight_date to datetime
    df['flight_date'] = pd.to_datetime(df['flight_date'])
    
    # Fill numeric NAs if any
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())
            
    # Validate hours (0-23)
    df['scheduled_dep_hour'] = df['scheduled_dep_hour'].clip(0, 23)
    df['scheduled_arr_hour'] = df['scheduled_arr_hour'].clip(0, 23)
    
    # The target is defined only by the observed departure delay threshold.
    if 'dep_delay_min' not in df.columns:
        raise ValueError("Flight data must include dep_delay_min to derive is_delayed")
    df['is_delayed'] = (pd.to_numeric(df['dep_delay_min'], errors='raise') >= 15).astype(int)
    
    return df

def clean_weather_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans raw weather observation data.
    """
    df = df.copy()
    df = df.drop_duplicates()
    
    str_cols = df.select_dtypes(include=['object', 'str']).columns
    for col in str_cols:
        df[col] = df[col].astype(str).str.strip()
        
    df['date'] = pd.to_datetime(df['date'])
    df['hour'] = df['hour'].clip(0, 23)
    
    # Fill missing numeric values with airport-level medians or zero
    num_cols = ['temperature_c', 'humidity_pct', 'wind_speed_kmh', 'visibility_km', 'precipitation_mm', 'pressure_hpa']
    for col in num_cols:
        if col in df.columns and df[col].isnull().sum() > 0:
            df[col] = df.groupby('airport_code')[col].transform(lambda x: x.fillna(x.median()))
            df[col] = df[col].fillna(0.0)
            
    if 'weather_condition' in df.columns:
        df['weather_condition'] = df['weather_condition'].fillna('Clear')
        
    return df
