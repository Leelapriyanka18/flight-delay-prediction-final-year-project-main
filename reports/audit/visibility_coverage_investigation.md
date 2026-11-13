# NOAA Visibility Coverage Investigation

## Finding

The prior 19.93% complete-weather coverage was caused by a parser bug, not by the six-hour age rule, station mapping, hourly aggregation, or filtering of report types. NOAA Global Hourly encodes VIS distance in meters. Common valid reports such as `016093,5,N,5` mean 16,093 m (about 10 statute miles). The shared `_token` helper incorrectly treated every value at or above 9,998 as a missing sentinel. The correct VIS missing value is `999999`; large finite distances are valid.

`src/real_data/acquire.py` now applies a field-specific VIS sentinel check, converts meters to kilometers, and continues to reject negative values and `999999`. The existing quality-code filter accepts `0`, `1`, `4`, `5`, and `9`; suspect and erroneous flags remain excluded. The variability field is not used to reject an observation. No report-type filter exists: FM-15, FM-16, FM-12, and supplemental reports all enter parsing and are subsequently deduplicated by station and timestamp.

## Filtering counts

Counts below are derived from the retained six station NOAA CSVs for 2024-01-01 through 2024-03-31 and the regenerated acquisition manifest. Raw report rows include duplicate timestamps and supplemental records.

| Stage | Rows | Evidence / definition |
|---|---:|---|
| Raw NOAA Q1 rows | 20,704 | All six station files, date-filtered |
| Rows with a VIS field | 20,704 | Non-empty VIS strings |
| Rows with accepted VIS quality | 20,598 | Quality code in `{0,1,4,5,9}` |
| Rows with valid numeric, non-sentinel VIS | 20,033 | Distance is nonnegative and below `999999` m |
| Processed unique NOAA observations | 20,673 | After station/timestamp deduplication |
| Processed observations complete for all four model fields | 19,992 | Temperature, derived humidity, wind, and visibility all present |
| Flights matched to complete weather | 313,584 | Same-station latest observation at/before cutoff, age at most 6 h |

The old 9,998 cutoff admitted only 3,230 raw visibility distances across the six files; after the prior complete-case join it produced 62,487 matched flights (19.9259%). The corrected parser produces 313,584 matches among 313,597 selected BTS flights (99.9959%). The 13 remaining unmatched flights have no complete eligible observation under the unchanged station, cutoff, and age rules. The revised pipeline retained the six-hour maximum age and scheduled-departure-minus-60-minute cutoff.

## Interpretation and regression coverage

This was a genuine parsing defect. A regression test now checks the 16.093 km conversion, the `999999` sentinel, the existing TMP/DEW sentinel behavior, and parsing through `_weather_row`. The corrected processed cohort, model results, confidence intervals, paired comparison, plots, and reports must be read from regenerated outputs; the former 62,487-row experiment and its metrics are superseded.

The audit does not claim that all airports or periods have complete NOAA weather. The regenerated cohort is specific to the six retained stations in Q1 2024. Raw station files, acquisition hashes, and detailed counts are recorded in `data/real/processed/source_manifest.json`.
