# Weather Availability and Selection Bias Audit

The table compares matched and unmatched flights and subdivides weather availability into complete, partial, and no weather. Missing-field rows in `../results/real/weather_cohort_comparison.csv` are overlapping groups. Comparisons are descriptive and do not establish causes. The model's complete-case results apply to the matched cohort; they do not establish weather benefits for all BTS flights.

| cohort | flights | delay_rate_pct | mean_distance_km | mean_scheduled_departure_hour |
| --- | --- | --- | --- | --- |
| availability:complete_weather | 313584 | 20.813880810245426 | 1470.5451366355428 | 13.676597020256136 |
| availability:no_weather | 13 | 23.07692307692308 | 3136.735251692308 | 23.0 |
| comparison:complete_weather | 313584 | 20.813880810245426 | 1470.5451366355428 | 13.676597020256136 |
| comparison:incomplete_weather | 13 | 23.07692307692308 | 3136.735251692308 | 23.0 |

Airport, month, day, local scheduled hour, carrier, and destination breakdowns are in the CSV. Differences signal possible selection effects and should inform follow-up evaluation.
