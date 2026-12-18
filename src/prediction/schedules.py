"""Search only scheduled columns from the bundled BTS reporting-carrier archives."""
from functools import lru_cache
from pathlib import Path
import re
from zipfile import ZipFile
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "data/real"
COLUMNS = ["FlightDate", "Reporting_Airline", "Flight_Number_Reporting_Airline",
           "Origin", "Dest", "CRSDepTime", "CRSArrTime", "CRSElapsedTime", "Distance"]


@lru_cache(maxsize=4)
def day_schedule(day):
    if day.year != 2024 or day.month > 6:
        raise ValueError("BTS schedules cover January through June 2024 only.")
    folder = ROOT if day.month <= 3 else ROOT / "q2_2024"
    path = folder / f"raw/bts/bts_{day:%Y_%m}.zip"
    pieces = []
    with ZipFile(path) as archive:
        name, = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        with archive.open(name) as stream:
            for chunk in pd.read_csv(stream, usecols=COLUMNS, dtype=str, chunksize=50000,
                                     encoding="latin1", keep_default_na=False):
                pieces.append(chunk.loc[chunk.FlightDate == day.isoformat()].copy())
    return pd.concat(pieces, ignore_index=True)


def lookup(day, airline, number, predictor):
    if not re.fullmatch(r"[0-9]{1,4}", number) or int(number) == 0:
        raise ValueError("Enter a flight number from 1 to 9999 without the airline prefix.")
    if airline not in predictor.category_options["carrier"]:
        raise ValueError("Unsupported airline.")
    frame = day_schedule(day)
    rows = frame[(frame.Reporting_Airline == airline) &
                 (frame.Flight_Number_Reporting_Airline.str.lstrip("0") == str(int(number)))]
    if rows.empty:
        raise ValueError("No matching reporting-carrier flight on this date.")
    legs = {}
    for row in rows.itertuples():
        if (row.Origin not in predictor.supported_origins or row.Dest == row.Origin or
                row.Dest not in predictor.category_options["destination_airport"]):
            continue
        try:
            dep, arr = [f"{int(t):04d}" for t in (row.CRSDepTime, row.CRSArrTime)]
            duration, distance = int(float(row.CRSElapsedTime)), float(row.Distance) * 1.609344
            if any(int(t[:2]) >= 24 or int(t[2:]) >= 60 for t in (dep, arr)):
                continue
            if duration <= 0 or not 0 < distance < float("inf"):
                continue
        except (ValueError, OverflowError):
            continue
        label = f"{airline}{int(number)} {row.Origin} {dep[:2]}:{dep[2:]} to {row.Dest} {arr[:2]}:{arr[2:]}"
        legs[label] = (row.Origin, row.Dest, dep, arr, duration, distance)
    if not legs:
        raise ValueError("No complete leg within the six origins and trained destination coverage.")
    return legs
