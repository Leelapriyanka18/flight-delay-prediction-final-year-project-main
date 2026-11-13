# External temporal validation availability

An independent later-period BTS/NOAA run was not executed. Attempts to check/download later-period sources could not establish network connections in this environment; no synthetic or fabricated records were substituted. The available real-data source cohort remains Q1 2024.

The frozen flight-only and flight-plus-weather artifacts are `models/real_flight_only.joblib` and `models/real_flight_weather.joblib`. The runner `src/real_data/external_validation.py` evaluates supplied later-period data without refitting or changing either threshold. It requires dates strictly later than the training cohort, rejects future weather and observations older than six hours, and writes per-system metrics, paired bootstrap intervals, Brier scores, and a reliability plot.

Supply a canonical processed flight cohort with the same feature schema and point-in-time weather columns, then run:

```powershell
python -m src.real_data.external_validation --data-path data/real/processed/later_period.csv --out-dir reports/results/external_validation
```

This external validation has not been run, so no independent-period performance claim is made. The existing chronological Q1 experiment and its test set remain unchanged as the primary evaluation.
