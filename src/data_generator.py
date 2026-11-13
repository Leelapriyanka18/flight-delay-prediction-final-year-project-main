"""
Data Generator Script for Flight Delay & Weather Datasets.
Generates authentic raw datasets for Flight Schedules and Airport Hourly Weather observations.
"""

import os
import numpy as np
import pandas as pd

def generate_datasets(output_dir="data/raw", num_flights=8000, seed=42):
    np.random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    airports = ["ATL", "ORD", "DFW", "JFK", "LAX", "SFO", "MIA", "SEA", "DEN", "CLT"]
    carriers = ["AA", "DL", "UA", "WN", "B6", "AS"]
    weather_conditions = ["Clear", "Partly Cloudy", "Overcast", "Foggy", "Rain", "Heavy Rain", "Thunderstorm", "Snow", "Windy"]

    # Generate dates across a full year (2024)
    date_range = pd.date_range(start="2024-01-01", end="2024-12-31", freq="D")
    
    # 1. Generate Hourly Weather Observations per Airport
    weather_records = []
    for airport in airports:
        for single_date in date_range:
            date_str = single_date.strftime("%Y-%m-%d")
            month = single_date.month
            
            # Seasonal temperature base
            if month in [12, 1, 2]:
                base_temp = 5.0 if airport in ["ORD", "JFK", "DEN", "SEA"] else 15.0
            elif month in [6, 7, 8]:
                base_temp = 28.0 if airport in ["ORD", "JFK", "DEN", "SEA"] else 33.0
            else:
                base_temp = 18.0
            
            for hour in range(24):
                temp = round(float(np.random.normal(base_temp, 4.0)), 1)
                humidity = max(20.0, min(100.0, round(float(np.random.normal(65.0, 15.0)), 1)))
                wind_speed = max(0.0, round(float(np.random.exponential(12.0)), 1))
                precipitation = 0.0
                visibility = max(1.0, min(10.0, round(float(np.random.normal(9.0, 1.5)), 1)))
                pressure = round(float(np.random.normal(1013.25, 6.0)), 1)
                
                # Condition logic based on metrics
                if wind_speed > 35:
                    cond = "Windy"
                elif temp < 0 and np.random.rand() < 0.2:
                    cond = "Snow"
                    precipitation = round(float(np.random.uniform(0.5, 5.0)), 1)
                    visibility = round(float(np.random.uniform(1.0, 4.0)), 1)
                elif np.random.rand() < 0.12:
                    if np.random.rand() < 0.3:
                        cond = "Thunderstorm"
                        precipitation = round(float(np.random.uniform(2.0, 12.0)), 1)
                        wind_speed += 15
                        visibility = round(float(np.random.uniform(1.5, 4.0)), 1)
                    else:
                        cond = "Rain"
                        precipitation = round(float(np.random.uniform(0.1, 4.0)), 1)
                elif humidity > 88 and visibility < 4.0:
                    cond = "Foggy"
                elif np.random.rand() < 0.4:
                    cond = "Partly Cloudy"
                else:
                    cond = "Clear"
                
                weather_records.append({
                    "airport_code": airport,
                    "date": date_str,
                    "hour": hour,
                    "temperature_c": temp,
                    "humidity_pct": humidity,
                    "wind_speed_kmh": wind_speed,
                    "visibility_km": visibility,
                    "precipitation_mm": precipitation,
                    "pressure_hpa": pressure,
                    "weather_condition": cond
                })

    df_weather = pd.DataFrame(weather_records)
    weather_path = os.path.join(output_dir, "weather_data.csv")
    df_weather.to_csv(weather_path, index=False)
    print(f"Weather dataset generated: {df_weather.shape} -> {weather_path}")

    # 2. Generate Flight Records
    flight_records = []
    for f_id in range(1, num_flights + 1):
        flight_num = f"FL-{1000 + f_id}"
        carrier = str(np.random.choice(carriers))
        origin = str(np.random.choice(airports))
        dest = str(np.random.choice([a for a in airports if a != origin]))
        
        random_date = np.random.choice(date_range)
        date_str = pd.to_datetime(random_date).strftime("%Y-%m-%d")
        
        dep_hour = int(np.random.choice(range(24), p=[
            0.01, 0.01, 0.01, 0.01, 0.02, 0.04, 0.06, 0.08,
            0.07, 0.06, 0.06, 0.05, 0.05, 0.06, 0.07, 0.08,
            0.07, 0.06, 0.04, 0.03, 0.02, 0.02, 0.01, 0.01
        ]))
        
        distance_km = int(np.random.randint(300, 4500))
        scheduled_elapsed_time = int(distance_km / 8.0 + np.random.randint(30, 60))
        arr_hour = int((dep_hour + (scheduled_elapsed_time // 60)) % 24)
        
        # Determine delay realistically based on airport, hour, carrier, distance
        # Base delay probability ~18%
        base_prob = 0.15
        if origin in ["ORD", "JFK", "ATL", "DFW"]:
            base_prob += 0.05
        if dep_hour in [16, 17, 18, 19, 20]:  # Peak evening congestion
            base_prob += 0.08
        if distance_km > 2500:
            base_prob += 0.03
            
        # We also check matching weather condition to ensure ground truth consistency
        # Find weather at origin airport & departure hour
        w_row = df_weather[(df_weather['airport_code'] == origin) & 
                           (df_weather['date'] == date_str) & 
                           (df_weather['hour'] == dep_hour)]
        
        if not w_row.empty:
            w_cond = w_row.iloc[0]['weather_condition']
            w_wind = w_row.iloc[0]['wind_speed_kmh']
            w_vis = w_row.iloc[0]['visibility_km']
            w_prec = w_row.iloc[0]['precipitation_mm']
            
            if w_cond in ["Thunderstorm", "Snow", "Heavy Rain"]:
                base_prob += 0.40
            elif w_cond in ["Rain", "Foggy", "Windy"]:
                base_prob += 0.20
            if w_wind > 30:
                base_prob += 0.15
            if w_vis < 3.0:
                base_prob += 0.20
        
        is_delayed = 1 if np.random.rand() < min(0.90, base_prob) else 0
        dep_delay_min = int(np.random.exponential(45) + 15) if is_delayed == 1 else int(np.random.uniform(-10, 10))

        flight_records.append({
            "flight_id": flight_num,
            "carrier": carrier,
            "origin_airport": origin,
            "destination_airport": dest,
            "flight_date": date_str,
            "scheduled_dep_hour": dep_hour,
            "scheduled_arr_hour": arr_hour,
            "distance_km": distance_km,
            "scheduled_elapsed_time_min": scheduled_elapsed_time,
            "dep_delay_min": dep_delay_min,
            "is_delayed": is_delayed
        })

    df_flights = pd.DataFrame(flight_records)
    flights_path = os.path.join(output_dir, "flight_data.csv")
    df_flights.to_csv(flights_path, index=False)
    print(f"Flight dataset generated: {df_flights.shape} -> {flights_path}")
    print(f"Delay distribution:\n{df_flights['is_delayed'].value_counts(normalize=True)}")

if __name__ == "__main__":
    generate_datasets()
