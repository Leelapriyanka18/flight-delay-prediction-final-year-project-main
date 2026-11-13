# Weather Coverage Audit

Selected BTS flights: 313,597.
Complete point-in-time matches: 313,584 (99.996%).
Without complete weather: 13.

The matching policy remains same-station NOAA UTC observation at or before scheduled departure minus 60 minutes, maximum age six hours. No future matches were observed.

## Coverage by weather field

| dimension | group | flights | weather_matched | delayed | without_weather | coverage_pct | delay_rate_pct | station_id |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| weather_variable | temperature_c | 313597 | 313584 | nan | 13 | 99.99585455218003 | nan | nan |
| weather_variable | humidity_pct | 313597 | 313584 | nan | 13 | 99.99585455218003 | nan | nan |
| weather_variable | wind_speed_kmh | 313597 | 313584 | nan | 13 | 99.99585455218003 | nan | nan |
| weather_variable | visibility_km | 313597 | 313584 | nan | 13 | 99.99585455218003 | nan | nan |
| weather_variable | all_four_complete | 313597 | 313584 | nan | 13 | 99.99585455218003 | nan | nan |

## Coverage by airport

| group | flights | weather_matched | coverage_pct |
| --- | --- | --- | --- |
| ATL | 79240 | 79240 | 100.0 |
| DFW | 70787 | 70787 | 100.0 |
| JFK | 28405 | 28405 | 100.0 |
| LAX | 44707 | 44699 | 99.98210571051511 |
| ORD | 60627 | 60627 | 100.0 |
| SFO | 29831 | 29826 | 99.98323891254064 |

Date, month, local-hour, and delay-class slices are in `../results/real/weather_coverage_analysis.csv`. Visibility is the binding complete-case field. Coverage patterns are descriptive and do not establish a causal reason for missing data.