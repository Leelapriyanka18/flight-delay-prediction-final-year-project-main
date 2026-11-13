"""Acquire a reproducible BTS + NOAA Global Hourly research dataset.

Scope is deliberately limited to six major US airports and Jan--Mar 2024 to
keep the historical experiment downloadable and reproducible on a student PC.
Raw source archives are retained under data/real/raw/.
"""
from __future__ import annotations

import io
import zipfile
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
import urllib.request
from src.real_data.integrity import describe_csv

BTS_ROOT = "https://transtats.bts.gov/PREZIP"
NOAA_ROOT = "https://www.ncei.noaa.gov/data/global-hourly/access"
ISD_HISTORY = "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv"
PERIODS = [(2024, 1), (2024, 2), (2024, 3)]
# BTS scheduled departure is local airport time. IANA zones are used only after
# station discovery confirms the airport's ICAO weather station in NOAA metadata.
AIRPORTS = {
    "ATL": ("KATL", "America/New_York"), "ORD": ("KORD", "America/Chicago"),
    "DFW": ("KDFW", "America/Chicago"), "JFK": ("KJFK", "America/New_York"),
    "LAX": ("KLAX", "America/Los_Angeles"), "SFO": ("KSFO", "America/Los_Angeles"),
}
FLIGHT_COLUMNS = ["FlightDate", "Operating_Airline", "Airline", "Origin", "Dest",
                  "CRSDepTime", "CRSArrTime", "DepDelay", "Distance", "CRSElapsedTime"]
FLIGHT_STAGE_COUNTS: dict[str, int] = {}
VISIBILITY_STAGE_COUNTS: dict[str, int] = {}


def scheduled_prediction_timestamp_utc(flight_date, hhmm, timezone: str):
    """Convert local scheduled HHMM to prediction time (departure minus 60m) in UTC.

    Ambiguous/nonexistent local DST times return NaT so callers can explicitly
    exclude them rather than guessing an offset.
    """
    try:
        value = int(hhmm)
        hour, minute = divmod(value, 100)
        if not (0 <= hour < 24 and 0 <= minute < 60):
            return pd.NaT
        local = pd.Timestamp(f"{pd.Timestamp(flight_date).date()} {hour:02d}:{minute:02d}")
        localized = local.tz_localize(timezone, ambiguous="NaT", nonexistent="NaT")
        if pd.isna(localized):
            return pd.NaT
        return (localized - pd.Timedelta(minutes=60)).tz_convert("UTC").tz_localize(None)
    except (TypeError, ValueError, OverflowError):
        return pd.NaT


def scheduled_prediction_timestamps_utc(flight_dates: pd.Series, hhmm: pd.Series, timezone: str) -> pd.Series:
    """Vectorized implementation used by acquisition; invalid/DST times become NaT."""
    raw = pd.to_numeric(hhmm, errors="coerce")
    hour = raw // 100
    minute = raw % 100
    valid = hour.between(0, 23) & minute.between(0, 59)
    local = pd.to_datetime(flight_dates, errors="coerce").dt.normalize() + pd.to_timedelta(hour * 60 + minute, unit="m")
    local = local.where(valid)
    localized = local.dt.tz_localize(timezone, ambiguous="NaT", nonexistent="NaT")
    return (localized - pd.Timedelta(minutes=60)).dt.tz_convert("UTC").dt.tz_localize(None)


def _download(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size:
        return destination
    temporary = destination.with_suffix(destination.suffix + ".part")
    try:
        response = requests.get(url, timeout=(20, 180), stream=True)
        response.raise_for_status()
    except requests.exceptions.SSLError:
        # Python's default TLS context can use Windows trust roots absent from
        # requests/certifi. Certificate verification remains enabled.
        with urllib.request.urlopen(url, timeout=180) as response, temporary.open('wb') as stream:
            for chunk in iter(lambda: response.read(1024 * 1024), b''):
                stream.write(chunk)
    else:
        with response, temporary.open("wb") as stream:
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    stream.write(chunk)
    temporary.replace(destination)
    return destination


def _select_flight_columns(columns):
    aliases = {"FlightDate": ["FlightDate"], "Operating_Airline": ["Operating_Airline", "Airline", "Reporting_Airline"],
               "Airline": ["Airline", "Operating_Airline", "Reporting_Airline"], "Origin": ["Origin"], "Dest": ["Dest"],
               "CRSDepTime": ["CRSDepTime"], "CRSArrTime": ["CRSArrTime"],
               "DepDelay": ["DepDelay", "DepDelayMinutes"], "Distance": ["Distance"],
               "CRSElapsedTime": ["CRSElapsedTime", "CRSElapsedTime"]}
    return {key: next((candidate for candidate in opts if candidate in columns), None)
            for key, opts in aliases.items()}


def acquire_flights(output_dir="data/real/raw", *, periods=None, processed_dir=None,
                    date_start="2024-01-01", date_end="2024-04-01", id_prefix="BTS") -> pd.DataFrame:
    """Use the original cleaning policy; optional periods require a separate output."""
    if periods is not None and processed_dir is None:
        raise ValueError('Alternate periods require an explicit separate processed_dir')
    global FLIGHT_STAGE_COUNTS
    FLIGHT_STAGE_COUNTS = {"raw_bts_archive_rows": 0, "after_origin_airport_filter": 0}
    root = Path(output_dir)
    frames = []
    wanted = set(AIRPORTS)
    for year, month in (PERIODS if periods is None else periods):
        archive = root / "bts" / f"bts_{year}_{month:02d}.zip"
        name = f"On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip"
        _download(f"{BTS_ROOT}/{name}", archive)
        with zipfile.ZipFile(archive) as zf:
            csvs = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csvs:
                raise ValueError(f"No CSV member found in BTS archive {archive}")
            with zf.open(csvs[0]) as stream:
                header = pd.read_csv(stream, nrows=0, encoding="latin1").columns.tolist()
            mapping = _select_flight_columns(header)
            required = ["FlightDate", "Origin", "Dest", "CRSDepTime", "CRSArrTime", "DepDelay", "Distance", "CRSElapsedTime"]
            missing = [key for key in required if mapping.get(key) is None]
            if missing:
                raise ValueError(f"BTS schema missing required fields {missing}; received {header}")
            usecols = sorted(set(v for v in mapping.values() if v))
            with zf.open(csvs[0]) as stream:
                frame = pd.read_csv(stream, usecols=usecols, encoding="latin1", low_memory=False)
            FLIGHT_STAGE_COUNTS["raw_bts_archive_rows"] += len(frame)
            # Prefer operating carrier when the current archive exposes both fields.
            carrier_column = mapping["Operating_Airline"] or mapping["Airline"]
            frame = frame.rename(columns={source: target for target, source in mapping.items() if source and target not in ("Airline", "Operating_Airline")})
            frame["carrier"] = frame[carrier_column].astype("string")
            frame = frame.loc[frame.Origin.isin(wanted)].copy()
            FLIGHT_STAGE_COUNTS["after_origin_airport_filter"] += len(frame)
            frames.append(frame)
    flights = pd.concat(frames, ignore_index=True)
    flights = flights.dropna(subset=["FlightDate", "DepDelay", "CRSDepTime", "CRSArrTime", "Distance", "CRSElapsedTime"])
    flights["flight_date"] = pd.to_datetime(flights.FlightDate, errors="coerce").dt.normalize()
    flights = flights.loc[(flights.flight_date >= date_start) & (flights.flight_date < date_end)].copy()
    FLIGHT_STAGE_COUNTS["after_required_fields_and_q1_date_filter"] = len(flights)
    flights["dep_delay_min"] = pd.to_numeric(flights.DepDelay, errors="coerce")
    flights["is_delayed"] = (flights.dep_delay_min >= 15).astype("int8")
    flights["origin_airport"] = flights.Origin
    flights["destination_airport"] = flights.Dest
    flights["distance_km"] = pd.to_numeric(flights.Distance, errors="coerce") * 1.609344
    flights["scheduled_elapsed_time_min"] = pd.to_numeric(flights.CRSElapsedTime, errors="coerce")
    for field in ("CRSDepTime", "CRSArrTime"):
        raw = pd.to_numeric(flights[field], errors="coerce").fillna(-1).astype(int).astype(str).str.zfill(4)
        hour = pd.to_numeric(raw.str[:-2], errors="coerce")
        minute = pd.to_numeric(raw.str[-2:], errors="coerce")
        flights["scheduled_dep_hour" if field == "CRSDepTime" else "scheduled_arr_hour"] = hour.where((hour < 24) & (minute < 60))
        flights[f"_{field}_minutes"] = hour * 60 + minute
    flights = flights.dropna(subset=["scheduled_dep_hour", "scheduled_arr_hour", "distance_km", "scheduled_elapsed_time_min"])
    FLIGHT_STAGE_COUNTS["after_schedule_time_validation"] = len(flights)
    flights["prediction_timestamp_utc"] = pd.NaT
    for airport, (_, zone) in AIRPORTS.items():
        mask = flights.origin_airport.eq(airport)
        flights.loc[mask, "prediction_timestamp_utc"] = scheduled_prediction_timestamps_utc(
            flights.loc[mask, "flight_date"], flights.loc[mask, "CRSDepTime"], zone).to_numpy()
    flights = flights.dropna(subset=["prediction_timestamp_utc"])
    FLIGHT_STAGE_COUNTS["after_timezone_and_prediction_timestamp_validation"] = len(flights)
    flights["flight_id"] = [f"{id_prefix}-{i:09d}" for i in range(len(flights))]
    keep = ["flight_id", "carrier", "origin_airport", "destination_airport", "flight_date",
            "scheduled_dep_hour", "scheduled_arr_hour", "distance_km", "scheduled_elapsed_time_min",
            "dep_delay_min", "is_delayed", "prediction_timestamp_utc"]
    result = flights[keep].sort_values("prediction_timestamp_utc").reset_index(drop=True)
    destination = Path(processed_dir or "data/real/processed")
    destination.mkdir(parents=True, exist_ok=True)
    result.to_csv(destination / "flights.csv", index=False, encoding="utf-8", sep=",", lineterminator="\n")
    return result


def discover_stations(output_dir="data/real/raw") -> dict[str, str]:
    """Resolve ICAO station IDs from NOAA's official station history table."""
    path = _download(ISD_HISTORY, Path(output_dir) / "noaa" / "isd-history.csv")
    metadata = pd.read_csv(path, dtype=str)
    found = {}
    for airport, (icao, _) in AIRPORTS.items():
        candidates = metadata.loc[metadata.ICAO.fillna("").str.strip().eq(icao)]
        if candidates.empty:
            continue
        station = candidates.sort_values("END", ascending=False).iloc[0]
        # Global Hourly filenames concatenate the six-digit USAF and five-digit WBAN.
        found[airport] = f"{station.USAF.strip()}{station.WBAN.strip()}"
    return found


def _token(cell, index=0, divisor=1.0):
    if not isinstance(cell, str) or cell.strip() in ("", "9999,9,9,9"):
        return None
    try:
        raw_value = float(cell.split(",")[index])
        # NOAA uses element-specific sentinel magnitudes before unit scaling.
        # VIS is encoded in meters and valid clear-air reports commonly use
        # 16093 m (10 statute miles); its missing sentinel is 999999. Do not
        # apply the 9999 sentinel rule used by TMP/DEW/WND to visibility.
        if divisor == 1000:
            if raw_value < 0 or raw_value >= 999999:
                return None
        elif abs(raw_value) >= 9998:
            return None
        return raw_value / divisor
    except (ValueError, IndexError):
        return None


def _quality_pass(cell, quality_index):
    if not isinstance(cell, str):
        return False
    parts = cell.split(",")
    return len(parts) > quality_index and parts[quality_index] in {"0", "1", "4", "5", "9"}


def _weather_row(row, airport, station):
    temp = _token(row.get("TMP"), divisor=10) if _quality_pass(row.get("TMP"), 1) else None
    dew = _token(row.get("DEW"), divisor=10) if _quality_pass(row.get("DEW"), 1) else None
    # RH1 is a daily 24-hour summary in these NOAA records, so it is not safe
    # to attach to a sub-daily prediction timestamp. Derive instantaneous RH
    # only from the same-time air temperature/dew-point observation instead.
    humidity = None
    if temp is not None and dew is not None:
        import math
        humidity = 100 * math.exp((17.625 * dew / (243.04 + dew)) - (17.625 * temp / (243.04 + temp)))
        if not 0 <= humidity <= 100:
            humidity = None
    return {"airport_code": airport, "station_id": station, "weather_timestamp_utc": pd.to_datetime(row["DATE"], utc=True).tz_localize(None),
            "temperature_c": temp, "humidity_pct": humidity,
            "wind_speed_kmh": (_token(row.get("WND"), index=3, divisor=10) * 3.6
                               if _quality_pass(row.get("WND"), 4) and _token(row.get("WND"), index=3, divisor=10) is not None else None),
            "visibility_km": _token(row.get("VIS"), divisor=1000) if _quality_pass(row.get("VIS"), 1) else None}


def match_weather(flights: pd.DataFrame, weather: pd.DataFrame, stations: dict[str, str]) -> pd.DataFrame:
    """Join each flight to the latest complete, same-station, prior observation."""
    flights = flights.copy()
    # pandas 3 may infer microseconds for one CSV and nanoseconds for another.
    flights["prediction_timestamp_utc"] = pd.to_datetime(flights.prediction_timestamp_utc).astype("datetime64[ns]")
    weather = weather.copy()
    weather["weather_timestamp_utc"] = pd.to_datetime(weather.weather_timestamp_utc).astype("datetime64[ns]")
    flights["station_id"] = flights.origin_airport.map(stations)
    flights = flights.dropna(subset=["station_id"])
    right = weather.dropna(subset=["temperature_c", "humidity_pct", "wind_speed_kmh", "visibility_km"])
    joined = pd.merge_asof(flights.sort_values("prediction_timestamp_utc"),
                           right.sort_values("weather_timestamp_utc"),
                           left_on="prediction_timestamp_utc", right_on="weather_timestamp_utc",
                           by="station_id", direction="backward", allow_exact_matches=True,
                           tolerance=pd.Timedelta("6h"))
    joined = joined.dropna(subset=["weather_timestamp_utc", "temperature_c", "humidity_pct", "wind_speed_kmh", "visibility_km"])
    if not (joined.weather_timestamp_utc <= joined.prediction_timestamp_utc).all():
        raise AssertionError("Future weather observation matched to a flight")
    joined["weather_age_minutes"] = (joined.prediction_timestamp_utc - joined.weather_timestamp_utc).dt.total_seconds() / 60
    return joined


def acquire_weather(stations: dict[str, str], year=2024, output_dir="data/real/raw", *,
                    processed_dir=None, date_start=None, date_end=None) -> pd.DataFrame:
    if (date_start is not None or date_end is not None) and processed_dir is None:
        raise ValueError('Alternate weather periods require an explicit separate processed_dir')
    start = date_start or f'{year}-01-01'
    end = date_end or f'{year}-04-01'
    global VISIBILITY_STAGE_COUNTS
    VISIBILITY_STAGE_COUNTS = {"raw_noaa_q1_rows": 0, "rows_with_vis": 0,
                                "rows_with_accepted_vis_quality": 0,
                                "rows_with_valid_numeric_vis": 0}
    records = []
    for airport, station in stations.items():
        path = _download(f"{NOAA_ROOT}/{year}/{station}.csv", Path(output_dir) / "noaa" / f"{station}_{year}.csv")
        raw = pd.read_csv(path, dtype=str, low_memory=False)
        required = {"DATE", "TMP", "DEW", "WND", "VIS"}
        if not required.issubset(raw.columns):
            raise ValueError(f"NOAA station file {path} lacks fields {sorted(required - set(raw.columns))}")
        q1_rows = raw.loc[raw.DATE.ge(start) & raw.DATE.lt(end)]
        for row in q1_rows.to_dict("records"):
            VISIBILITY_STAGE_COUNTS["raw_noaa_q1_rows"] += 1
            vis = row.get("VIS")
            if isinstance(vis, str) and vis.strip():
                VISIBILITY_STAGE_COUNTS["rows_with_vis"] += 1
            if _quality_pass(vis, 1):
                VISIBILITY_STAGE_COUNTS["rows_with_accepted_vis_quality"] += 1
                if _token(vis, divisor=1000) is not None:
                    VISIBILITY_STAGE_COUNTS["rows_with_valid_numeric_vis"] += 1
            records.append(_weather_row(row, airport, station))
    weather = pd.DataFrame(records).drop_duplicates(["station_id", "weather_timestamp_utc"]).sort_values("weather_timestamp_utc")
    dates = pd.to_datetime(weather.weather_timestamp_utc)
    weather = weather.loc[(dates >= start) & (dates < end)].copy()
    destination = Path(processed_dir or "data/real/processed")
    destination.mkdir(parents=True, exist_ok=True)
    weather.to_csv(destination / "weather.csv", index=False, encoding="utf-8", sep=",", lineterminator="\n")
    return weather


def integrate_point_in_time(flights: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Attach the latest complete observed row at/before scheduled departure - 60m."""
    stations = discover_stations()
    joined = match_weather(flights, weather, stations)
    out = Path("data/real/processed")
    out.mkdir(parents=True, exist_ok=True)
    joined.to_csv(out / "flights_with_weather.csv", index=False, encoding="utf-8", sep=",", lineterminator="\n")
    return joined


def acquire_all():
    flights = acquire_flights()
    stations = discover_stations()
    if not stations:
        raise RuntimeError("NOAA station history did not resolve any configured airport ICAO stations")
    weather = acquire_weather(stations)
    # Pass discovered station mapping explicitly to avoid reliance on an implicit guess.
    flights["station_id"] = flights.origin_airport.map(stations)
    flights = flights.dropna(subset=["station_id"])
    joined = match_weather(flights, weather, stations)
    out = Path("data/real/processed")
    joined.to_csv(out / "flights_with_weather.csv", index=False, encoding="utf-8", sep=",", lineterminator="\n")
    def sha256(path):
        digest = hashlib.sha256()
        with open(path, "rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    archives = [Path("data/real/raw/bts") / f"bts_{year}_{month:02d}.zip" for year, month in PERIODS]
    noaa_files = [Path("data/real/raw/noaa") / f"{station}_2024.csv" for station in stations.values()]
    history_file = Path("data/real/raw/noaa/isd-history.csv")
    source_manifest = {
        "processed_csv_serialization": describe_csv(out / "flights_with_weather.csv"),
        "manifest_generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_archive_download_timestamps": "not captured for previously downloaded source files; source URLs, date ranges, file sizes, and SHA-256 hashes are recorded",
        "flight_source": "Bureau of Transportation Statistics On-Time Reporting Carrier On-Time Performance",
        "flight_source_url": BTS_ROOT + "/",
        "flight_license_reference": "https://www.usa.gov/government-works",
        "weather_source": "NOAA NCEI Integrated Surface Database / Global Hourly",
        "weather_source_url": "https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database",
        "weather_format_documentation": "https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf",
        "weather_license_note": "Publicly accessible US government observations; retain NOAA/NCEI attribution.",
        "study_period": ["2024-01-01", "2024-03-31"],
        "flight_processing_stages": {**FLIGHT_STAGE_COUNTS,
            "date_filter": "FlightDate from 2024-01-01 inclusive through 2024-04-01 exclusive; source archives are month-specific BTS Q1 2024 files"},
        "airport_timezones": {airport: {"icao": icao, "iana_timezone": zone, "noaa_station": stations[airport]}
                              for airport, (icao, zone) in AIRPORTS.items() if airport in stations},
        "bts_archives": [{"path": str(p), "sha256": sha256(p)} for p in archives],
        "noaa_station_history": {"path": str(history_file), "sha256": sha256(history_file)},
        "noaa_station_files": [{"path": str(p), "sha256": sha256(p)} for p in noaa_files],
        "processed_flight_rows_before_weather_coverage_filter": len(flights),
        "flight_rows_by_origin": flights.groupby("origin_airport").size().astype(int).to_dict(),
        "processed_noaa_observations_in_study_period": len(weather),
        "complete_noaa_observations_with_all_four_model_weather_fields": int(weather.dropna(subset=["temperature_c", "humidity_pct", "wind_speed_kmh", "visibility_km"]).shape[0]),
        "visibility_parser_audit": {**VISIBILITY_STAGE_COUNTS,
            "accepted_quality_codes": ["0", "1", "4", "5", "9"],
            "unit": "meters converted to kilometers", "missing_sentinel": "999999",
            "visibility_validity_rule": "nonnegative distance below 999999 meters and accepted quality code",
            "report_type_filter": "none; report types are retained then deduplicated by station/timestamp"},
        "noaa_observations_by_airport": weather.groupby("airport_code").size().astype(int).to_dict(),
        "complete_point_in_time_matches": len(joined),
        "matched_rows_by_origin": joined.groupby("origin_airport").size().astype(int).to_dict(),
        "matched_weather_fraction_of_flight_subset": len(joined) / len(flights) if len(flights) else 0.0,
        "no_future_weather_matches": bool((joined.weather_timestamp_utc <= joined.prediction_timestamp_utc).all()),
        "weather_age_minutes_max": float(joined.weather_age_minutes.max()),
        "weather_note": "RH1 24-hour summaries are excluded; relative humidity is derived from concurrent temperature/dew point. Suspect and erroneous quality flags are excluded.",
    }
    (out / "source_manifest.json").write_text(json.dumps(source_manifest, indent=2, default=str), encoding="utf-8")
    return flights, weather, joined, stations


if __name__ == "__main__":
    f, w, j, s = acquire_all()
    print(f"BTS scheduled flights: {len(f):,}; NOAA airport stations: {len(s)}; weather rows: {len(w):,}; complete point-in-time matches: {len(j):,}")
