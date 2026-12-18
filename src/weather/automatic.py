"""Weather available at the one-hour predeparture cutoff. All external times are UTC."""
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo
import math

import pandas as pd
import json
from urllib.parse import urlencode
from urllib.request import urlopen
from http.client import HTTPException

from src.prediction.predict import WEATHER_RANGES

DATA = Path(__file__).resolve().parents[2] / "data/real"
AIRPORTS = {
    "ATL": (33.6407, -84.4277, "New_York"), "JFK": (40.6413, -73.7781, "New_York"),
    "ORD": (41.9742, -87.9073, "Chicago"), "DFW": (32.8998, -97.0403, "Chicago"),
    "LAX": (33.9416, -118.4085, "Los_Angeles"), "SFO": (37.6213, -122.379, "Los_Angeles"),
}
FIELDS = ("temperature_2m", "relative_humidity_2m", "wind_speed_10m", "visibility",
          "precipitation", "surface_pressure", "weather_code")
KEYS = ("temperature_c", "humidity_pct", "wind_speed_kmh", "visibility_km",
        "precipitation_mm", "pressure_hpa")


def cutoff(origin, local):
    if origin not in AIRPORTS:
        raise ValueError("Origin outside evaluated coverage.")
    zone = ZoneInfo("America/" + AIRPORTS[origin][2])
    candidates = {local.replace(tzinfo=zone, fold=i).astimezone(UTC) for i in (0, 1)}
    if len(candidates) != 1 or next(iter(candidates)).astimezone(zone).replace(tzinfo=None) != local:
        raise ValueError("Ambiguous or nonexistent local departure during a clock change. Check the schedule.")
    return next(iter(candidates)) - timedelta(hours=1)


@lru_cache(maxsize=2)
def observations(q2=False):
    # Historical evaluation used distinct source windows, even where UTC dates overlap.
    folder = DATA / "q2_2024" if q2 else DATA
    data = pd.read_csv(folder / "processed/weather.csv").dropna(subset=list(KEYS[:4]))
    data["utc"] = pd.to_datetime(data.weather_timestamp_utc, utc=True)
    return data.sort_values("utc")


def condition(code):
    if code == 0:
        return "Clear"
    if code in (1, 2):
        return "Partly Cloudy"
    if code == 3:
        return "Overcast"
    if code in (45, 48):
        return "Foggy"
    if code in (95, 96, 99):
        return "Thunderstorm"
    if code in (71, 73, 75, 77, 85, 86):
        return "Snow"
    if code in (65, 82):
        return "Heavy Rain"
    if code in (51, 53, 55, 56, 57, 61, 63, 66, 67, 80, 81):
        return "Rain"
    return "Unavailable"


def forecast(origin, target):
    lat, lon, _ = AIRPORTS[origin]
    day = target.date().isoformat()
    try:
        query = urlencode({
            "latitude": lat, "longitude": lon, "hourly": ",".join(FIELDS),
            "start_date": day, "end_date": day, "timezone": "GMT",
            "temperature_unit": "celsius", "wind_speed_unit": "kmh", "precipitation_unit": "mm",
        })
        with urlopen("https://api.open-meteo.com/v1/forecast?" + query, timeout=8) as response:
            payload = json.load(response)
        hourly = payload["hourly"]
        index = hourly["time"].index(target.strftime("%Y-%m-%dT%H:00"))
        values = [hourly[field][index] for field in FIELDS]
        units = payload["hourly_units"]
        expected = ("°C", "%", "km/h", "m", "mm", "hPa", "wmo code")
        if payload.get("utc_offset_seconds") != 0 or any(
            units.get(field) != unit for field, unit in zip(FIELDS, expected, strict=True)
        ):
            raise ValueError
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
            raise ValueError
        values[3] /= 1000
        return dict(zip(KEYS, values), weather_condition=condition(values[-1]))
    except (OSError, HTTPException, KeyError, IndexError, TypeError, ValueError, AttributeError):
        raise ValueError("Forecast unavailable or incomplete. Retry later or choose manual weather.") from None


def weather(origin, local, now=None):
    when = cutoff(origin, local)
    now = now or datetime.now(UTC)
    if when < now:
        if local.year != 2024 or local.month > 6:
            raise ValueError("Past cutoff outside the January-June 2024 NOAA archive. Choose manual weather.")
        data = observations(q2=local.month > 3)
        rows = data[(data.airport_code == origin) & (data.utc <= when) &
                    (data.utc >= when - timedelta(hours=6))]
        if rows.empty:
            raise ValueError("No observation within six hours before cutoff. Choose manual weather.")
        row = rows.iloc[-1]
        valid = row.utc
        source = f"NOAA Global Hourly observation {row.station_id}"
        result = {key: float(row[key]) for key in KEYS[:4]}
    else:
        valid = when.replace(minute=0, second=0, microsecond=0)
        if (valid.date() - now.date()).days >= 16:
            raise ValueError("Outside the 16-day forecast window. Choose manual weather.")
        source = "Open-Meteo hourly forecast (https://open-meteo.com/)"
        result = forecast(origin, valid)
    for key in KEYS:
        if key in result:
            low, high = WEATHER_RANGES[key]
            if not math.isfinite(result[key]) or not low <= result[key] <= high:
                raise ValueError(f"Invalid {key} from provider. Choose manual weather.")
    return result, f"{source} | valid {valid.isoformat()} | cutoff {when.isoformat()} | retrieved {datetime.now(UTC).isoformat(timespec='seconds')}"
