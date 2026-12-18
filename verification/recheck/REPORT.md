# Flight delay prediction verification • 18 December 2026

[Running dashboard](http://127.0.0.1:8501/) · [Full March test table](full-test.csv) · [120 BTS cases](replay.csv) · [Streamlit outputs](ui.csv) · [Test log](pytest.log)

## Finding

The frozen classifier is reproducible. At its validation-selected 23% cutoff, about two out of three March delay alerts were false alarms. A flight can receive a DELAYED label even when its no-delay score is larger. The score is uncalibrated. ON TIME includes departures up to 14 minutes late. A high wind speed can lower the score in a particular combination of route and schedule. In the illustrative [sensitivity check](scenarios.csv), changing only wind from 15 to 55 km/h lowered the score from 62.35% to 47.72%. This association does not establish the effect of wind on an individual flight.

## Audit and corrections

The local baseline is commit 2f63034, following d705be0. The working tree already had changes to the app, predictor, Docker context, deployment documentation, verification scripts and tests, plus new schedule and automatic-weather adapters and research evidence. The checked-in version lacks those two adapters. I preserved the uncommitted work and saved app, src, tests and scripts in pre-review-dec18.zip in the outer workspace before editing. No model, research result or dataset was replaced.

* Already present in the working tree were fixes for selecting incomplete NOAA rows, mixing quarter-specific observation windows, inconsistent starting schedule values and rounding near 23%. The [earlier diagnosis](../../docs/PREDICTION_DIAGNOSIS.md) describes the old behavior. This run confirmed the corrected matches and 14 March scores below the threshold that round to 23.00%. The decision uses the original float 0.22999999999999995 and greater-than-or-equal comparison.
* In app/app.py I removed a 600-second cache of completed weather lookups keyed by departure and airport. A repeat submission could reuse a forecast after the cutoff passed. Each submission now rechecks availability. The immutable NOAA tables remain cached. The banner now describes the actual sources. The simulator restores the expected two-decimal zero change while preserving four decimals for nonzero changes.
* In src/prediction/predict.py I rejected invalid optional arrival and departure minutes before report formatting. They must be integers from 0 to 59. The fitted estimator uses hours. Departure minutes set the weather cutoff.
* tests/test_demo.py exercises changed availability between preview and submission, stale results and manual recovery. tests/test_input_validation.py covers both minute fields. The existing identical-scenario regression failed in the earlier suite log and passed after the display correction. scripts/review_sources.py recreates the source checks in temporary storage. Run it from the repository root with python -m scripts.review_sources using the outer .venv. Generated outputs are in verification/recheck.

## Data and feature lineage

All 10 Q1 and 9 Q2 source file hashes matched the local manifests. All six weather stations matched ICAO identifiers and were within 0.1 degree on both axes of the configured airport coordinates. The source rebuild reproduced the saved CSV data frames for both quarters using the project cleaning code. This confirms reproducibility against the local archives. It cannot independently establish NOAA publication time.

|Quarter|Clean flights|Weather rows|Matched flights|Excluded at join|
|---|---:|---:|---:|---:|
|Jan–Mar|313,597|20,673|313,584|13|
|Apr–Jun|347,266|20,623|347,036|230|

No duplicate flight IDs, duplicate station/time keys in processed weather, or missing merged cells. In temperature, humidity, wind and visibility order, Q1 weather had 564, 569, 556 and 652 missing values. Q2 had 573, 579, 553 and 604. Incomplete observations are skipped before matching. See [source checks](sources.log) for ranges. Raw records missing departure delay cannot establish a label and are excluded.

BTS reporting schedules use origin-local departure and destination-local arrival hours, elapsed minutes and miles multiplied by 1.609344. Local departure is converted to UTC before subtracting one hour. Each match uses the latest complete observation in the origin station archive at or before that cutoff within six hours. The quarter follows the local flight date. Temperature is Celsius, humidity derives from concurrent temperature and dew point, wind is km/h and visibility is km. Open-Meteo returns visibility in metres. Condition, precipitation and pressure do not enter the real classifier. A live SFO forecast returned 13.3 °C, 69%, 1 km/h and 25.1 km for 19 December at 18:00 UTC. This verifies retrieval and parsing only. Outside archive or forecast coverage, use manual weather.

The [model evidence](metrics.json) records the exact SHA-256, experiment ID and input order. Manifest and serialized pipeline identity checks passed. The app requires the selected flight-plus-weather LightGBM. Classes are 0 and 1 in that order. The second predict_proba column drives the decision. The estimator's default predict cutoff is not used. Training and inference generated equal 14 numeric and 3 categorical inputs and identical 274-column encoded matrices across March. No unknown categories occurred there. ID, date and timing metadata are dropped in preprocessing. No actual departure delay or postflight field enters inference. Labels equal DepDelay >= 15. Time-based separation and training-only sampling are covered by protocol tests.

## Saved versus reproduced March 18–31 results

|Measure|Saved|Replayed|
|---|---:|---:|
|Accuracy|65.4951%|65.4951%|
|Precision|33.9043%|33.9043%|
|Recall|60.5676%|60.5676%|
|F1|43.4733%|43.4733%|
|Specificity|66.8773%|66.8773%|
|ROC-AUC|0.685349|0.685349|
|PR-AUC (average precision)|0.378184|0.378184|

All 51,468 raw scores matched exactly. No class differences. With actual rows and predicted columns ordered under 15 minutes then 15+ minutes, the confusion matrix is [[26880, 13313], [4446, 6829]]. Each FP and FN in full-test.csv is a reproduced model error against the saved label. No inference discrepancy was found. Of missed delays, 1,654 were 15–29 minutes. Of false alarms, 5,636 scored under 30%. Individual operational causes cannot be inferred from these records.

## Historical user interface checks

For each of March 18, 22, 26 and 31, 15 delayed and 15 non-delayed cases were sampled and matched to original schedules and archived weather. All 120 Streamlit submissions agreed with direct Python within 1e-12 and showed the correct percentage to display precision. Results cleared on schedule changes. The balanced diagnostic cases yielded 41 TN, 36 TP, 19 FP and 24 FN. Use the complete population above for performance.

|March 18 reporting flight|Local departure|Route|Actual minutes|Delay score|Decision|Result|
|---|---|---|---:|---:|---|---|
|AA255|09:30|JFK–LAX|−4|16.64%|ON TIME|TN|
|AA420|12:34|DFW–DEN|15|29.58%|DELAYED|TP|
|AA291|13:35|LAX–ORD|3|29.00%|DELAYED|FP|
|DL1372|13:45|ATL–MCO|17|18.86%|ON TIME|FN|

Select 2024-03-18, the reporting carrier and historical search. Enter the number without the carrier, select the leg, choose Automatic Weather Prediction and submit.

## Execution

Python 3.13.9, pytest 9.1.1, 312 passed in 381.11 seconds. The focused run passed 104 tests. Coverage includes model identity, invalid inputs, API errors, manual and automatic weather, historical search, simulator, comparison, certificate generation, leakage checks and application startup. The browser download save dialog was not tested. Only the old project listener on 8501 was stopped. Use 8501 for the clean process. The other listener on 8502 was left alone. Edge rendered and submitted the default manual example at 20.15% delay and 79.85% under 15 minutes. The first automation shutdown handler errored after capture. The corrected browser check exited successfully. Windows logged socket resets as isolated clients closed. The server remained healthy.

## External check and limits

The [six raw schedule checks](raw.log) found zero duplicate schedule keys or malformed destination codes among the six origins. Missing delays accounted for 4,799 Q1 and 4,861 Q2 exclusions. The [April–June replay](external.json) reproduced all 347,036 saved scores exactly and had zero class changes. Accuracy was 64.30%, precision 37.26%, recall 55.75%, F1 44.66%, specificity 67.28%, ROC-AUC 0.65516 and average precision 0.37638. Counts were TN 173,129, FP 84,208, FN 39,695 and TP 50,004. This separate frozen evaluation uses the fitted encoding for 627 records with unseen destinations. The interactive form restricts selection to known destinations. Manual schedules are user-supplied and cannot establish a real flight. The six-origin 2024 evidence cannot establish current forecast-based performance.

[Improvement plan requiring separate approval](IMPROVEMENT_PLAN.md) · [Browser text](browser.txt)
