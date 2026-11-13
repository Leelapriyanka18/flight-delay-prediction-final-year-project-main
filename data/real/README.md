# Real research dataset

The reproducible run combines BTS monthly on-time performance records for January–March 2024 with NOAA NCEI Global Hourly observations from six airport stations (ATL, ORD, DFW, JFK, LAX, SFO). Original downloaded files are retained in `raw/bts/` and `raw/noaa/`. Their SHA-256 digests, verified station identifiers, timezone mapping, row counts, and weather-match coverage are recorded in `processed/source_manifest.json` after running the acquisition command. The original raw files predate download-time logging, so exact acquisition timestamps are not known; the manifest records its own generation time and source-file hashes.

## Sources and use terms

- Flights: [BTS TranStats On-Time Performance downloads](https://transtats.bts.gov/PREZIP/). The data.gov catalog lists BTS flight data as public and refers to the [U.S. Government Works terms](https://www.usa.gov/government-works).
- Weather: [NOAA NCEI Integrated Surface Database / Global Hourly](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database), downloaded from NOAA's HTTPS Global Hourly archive. NOAA's [NCEI Open Data Policy](https://www.ncei.noaa.gov/sites/default/files/2023-12/NCEI%20PD-10-2-02%20-%20Open%20Data%20Policy%20Signed.pdf) makes federally produced environmental data openly available and public domain in the United States. Retain NOAA/NCEI attribution.
- NOAA field interpretation: [ISD format documentation](https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf).

The downloaded BTS raw archives include many columns. Processing retains reporting carrier, origin/destination, flight date, scheduled departure/arrival clock times, departure delay, distance, and scheduled elapsed time. Rows without a usable departure delay or schedule fields are excluded. The prediction time is scheduled departure minus 60 minutes, converted from origin local time to UTC using the zone listed in the source manifest. The target is `1` for `DepDelay >= 15` minutes and otherwise `0`.

NOAA airport stations are resolved by matching airport ICAO codes to NOAA's `isd-history.csv`. Only NOAA observations with valid, non-suspect quality flags and usable temperature, dew point, wind speed, and visibility are eligible. Relative humidity is calculated from temperature and dew point at the same observation time; NOAA's `RH1` 24-hour summary is deliberately excluded. The latest complete same-station observation no later than prediction time is selected, with a maximum age of six hours. Flights without a complete match are excluded from the shared study cohort. `flights.csv` records the flight-only candidates; `weather.csv` records processed weather; `flights_with_weather.csv` is the exact shared model cohort.

Both experiments use the same joined rows and date splits. Flight-only inputs are carrier, route, scheduled time, duration, distance, and calendar features. Flight + weather adds temperature, derived humidity, wind speed, and visibility. Departure delay and post-departure fields are not predictors.

The app accepts manual weather values for one-off inference. It does not fetch live weather and does not automatically look up historical observations.

## Audit and validation commands

```powershell
python -m src.real_data.acquire
python -m src.real_data.train
python -m src.real_data.audit
python -m src.real_data.missing_strategy
python -m src.real_data.baseline
python -m src.real_data.quality_gate
python -m src.real_data.streamlit_smoke
python -m pytest tests/ -q
```

The audit outputs go to `reports/audit/` and `reports/results/real/`. Weather is visibility-limited under the defined point-in-time rule; do not increase coverage by weakening the buffer/window without a documented research change.
