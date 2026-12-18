# Flight delay prediction diagnosis | 18 December 2026

## Conclusion

The corrected LightGBM classifier reproduces the historical evaluation. Two weather lookup errors, misleading near-threshold rounding and an inconsistent manual schedule were fixed. The previous example was hypothetical. A running process also held an older Python module across a hot reload. Restart after predictor changes, because the health endpoint alone cannot establish that prediction works.

## What was checked

- The application and direct predictor use flight_plus_weather_lightgbm.joblib from full-training-frozen-v2-20261106-run02. Experiment full-training-frozen-v2-20261106T130244181300Z was created 6 November 2026. Its SHA-256 is 4bf58422cedc9c5e613431b3b891f1fe764ba42bc5bb582de66a79bfbc1e092b. The matching manifest, frozen payload identity and ten candidate artifacts passed verification. The December research candidate was never activated.
- Matched all 51,468 March 18-31 flight IDs to the saved test file. Recomputed labels from departure delay >= 15 minutes. The six calendar features from the inference helper equalled the training helper. The four fit-only columns (ID, date, prediction time and assumed label availability) are dropped by the column transformer. Both input routes produced identical 274-column transformed matrices from the same 14 numeric and three categorical features. No unknown carrier, origin or destination occurred in the test cohort. SMOTENC is only used during fitting.
- The fitted pipeline uses local departure and arrival hours, km and elapsed minutes. BTS miles are multiplied by 1.609344. Temperature in Celsius, humidity percent, wind km/h and visibility km are model inputs. The forecast adapter converts visibility from metres. Pressure, precipitation and condition remain contextual. Manual input uses user values and cannot validate a flight's existence.
- Exact class decision uses the unrounded delay probability >= the stored threshold 0.22999999999999995 (23%). Boundary tests include equality and both adjacent representable floats. Fourteen below-threshold scores previously displayed 23.00%. For example, BTS-000276618 is 22.995804%, correctly classified on time. The main form now shows extra precision near the boundary. The legacy rounded probability field remains available for compatibility.
- Previously, selecting the most recent observation before filtering incomplete rows blocked valid lookups. A second issue merged source windows across March 31. Of 700 test timestamp differences in the reconstructed old lookup, 267 lacked required inputs and 433 were usable but different. With the old usable values, 425 scores and 55 classes differed. These are reconstructed differences, not counts of users affected. For JFK at 11:00 UTC on March 18 the 10:58 report lacked wind and visibility. The corrected lookup uses 10:51. March 31 evening departures use the original Q1 archive even when the prediction cutoff is in April UTC. This reproduces historical evidence and can use older reports than a later archive contains. All 313,584 Q1 and 347,036 Q2 matched timestamps were verified after the fix. The six-hour limit and origin timezone are enforced. The actual publication time of historical observations is unknown.
- UA2226 on March 20 now supplies the starting timetable, SFO 06:32 to ORD 12:49, 257 minutes and 2,970.849024 km. The previous 06:00 to 08:00 and 120 minutes ignored the time zone difference. Default illustrative manual weather gives 20.15%. Switching to NOAA gives 9.59%. The previously reported 19.46% belongs to the superseded sample. Changing manual inputs cleared the old result. The 40-flight UI replay also checked for stale results after each schedule change.

## Full historical test

|Measure|Recomputed|
|---|---:|
|Accuracy|65.4951%|
|Precision|33.9043%|
|Recall|60.5676%|
|F1|43.4733%|
|Specificity|66.8773%|
|ROC-AUC|0.685349|
|PR-AUC (average precision)|0.378184|
|Brier score|0.158081|

|Actual status|Predicted on time|Predicted delayed|
|---|---:|---:|
|On time|26,880|13,313|
|Delayed|4,446|6,829|

Maximum absolute difference from the saved probabilities was zero. No saved classification changed. Of 20,142 alerts, 13,313 were false positives. Of those, 5,636 had scores under 30%. Median recorded delay among false positives was -2 minutes. Of 11,275 delayed flights, 4,446 were missed, including 1,654 delays of 15-29 minutes. Median missed delay was 39 minutes. At 23%, a 29% score triggers an alert despite the on-time class having the higher probability. Threshold selection maximized validation F1. Neither the score nor a rule warning is a guarantee. Predicting on time for every flight would achieve 78.09% accuracy with zero delay recall.

## Forty actual replays

Seed 421 sampled five delayed and five non-delayed flights on each of March 18, 22, 26 and 31. Sampling was balanced by actual label, not prediction. The 23 correct decisions out of 40 are not an estimate of population accuracy. The sample includes 12 true positives, 11 true negatives, nine false positives and eight false negatives. The schedule was independently matched to the BTS ZIP by date, carrier, airports, scheduled times, duration and distance. Recorded delay was checked after matching. Labels and realized delay were never supplied to the classifier. Streamlit AppTest submitted the real flight number and date, selected the correct leg, switched to automatic weather and checked the submitted fields, raw output and visible result against direct inference. All 40 raw scores matched both direct and saved values exactly.

Times are airport-local, including overnight arrivals. Negative delay means early departure. On time means under 15 minutes. [All inputs, timestamps, exact scores and UI captions](../verification/diagnosis-20261218/matched.csv).

|March day|BTS ID|Flight|Route|Dep|Arr|Delay min|Delay score|Predicted|Actual|Correct|
|---:|---|---|---|---|---|---:|---:|---|---|---|
|18|BTS-000206023|AA291|LAX-ORD|13:35|19:40|3|28.9992%|DELAYED|ON TIME|No|
|18|BTS-000207125|AA420|DFW-DEN|12:34|13:50|15|29.5772%|DELAYED|DELAYED|Yes|
|18|BTS-000214927|AA1774|DFW-EUG|20:10|22:20|18|40.9675%|DELAYED|DELAYED|Yes|
|18|BTS-000217461|AA2749|DFW-ATL|20:57|23:59|70|44.8121%|DELAYED|DELAYED|Yes|
|18|BTS-000235776|DL683|JFK-SAN|08:45|12:27|-2|14.9009%|ON TIME|ON TIME|Yes|
|18|BTS-000242933|DL862|ATL-BOS|11:00|13:29|3|19.3568%|ON TIME|ON TIME|Yes|
|18|BTS-000247623|DL2100|ATL-HSV|08:22|08:18|20|13.6028%|ON TIME|DELAYED|No|
|18|BTS-000283647|OO4802|SFO-MSP|12:00|17:54|-3|49.5964%|DELAYED|ON TIME|No|
|18|BTS-000283866|OO5306|SFO-RNO|23:00|00:14|47|65.4575%|DELAYED|DELAYED|Yes|
|18|BTS-000290842|UA767|ORD-DEN|05:01|06:47|-9|11.4849%|ON TIME|ON TIME|Yes|
|22|BTS-000204132|9E5365|ATL-MGM|17:31|17:31|13|57.9192%|DELAYED|ON TIME|No|
|22|BTS-000206240|AA311|ORD-DCA|13:42|16:29|0|23.6737%|DELAYED|ON TIME|No|
|22|BTS-000210248|AA2390|DFW-LAS|21:57|22:58|40|33.0939%|DELAYED|DELAYED|Yes|
|22|BTS-000246761|DL2035|ATL-MCO|17:50|19:21|52|56.3038%|DELAYED|DELAYED|Yes|
|22|BTS-000255402|DL2827|ATL-DAB|13:34|14:47|-3|23.9489%|DELAYED|ON TIME|No|
|22|BTS-000268715|MQ3747|ORD-CMI|10:00|10:59|16|19.9832%|ON TIME|DELAYED|No|
|22|BTS-000282967|OO4933|ORD-ICT|13:17|15:21|34|16.2813%|ON TIME|DELAYED|No|
|22|BTS-000300700|UA1071|ORD-DFW|10:50|13:37|-2|16.3072%|ON TIME|ON TIME|Yes|
|22|BTS-000300758|UA573|SFO-PDX|08:25|10:16|295|18.1703%|ON TIME|DELAYED|No|
|22|BTS-000310947|WN2487|ATL-MDW|09:15|10:15|0|16.5538%|ON TIME|ON TIME|Yes|
|26|BTS-000201350|9E4911|JFK-MSP|06:55|09:19|-5|11.7067%|ON TIME|ON TIME|Yes|
|26|BTS-000201734|9E4958|ATL-MLI|15:32|16:33|83|50.2411%|DELAYED|DELAYED|Yes|
|26|BTS-000219669|AA1076|DFW-BNA|18:30|20:18|-7|37.6853%|DELAYED|ON TIME|No|
|26|BTS-000234872|DL569|ATL-SNA|17:54|19:57|-2|42.8586%|DELAYED|ON TIME|No|
|26|BTS-000240719|DL2397|ATL-EWR|09:10|11:16|47|20.4047%|ON TIME|DELAYED|No|
|26|BTS-000255051|DL1660|ATL-MCI|14:53|16:01|-2|41.5517%|DELAYED|ON TIME|No|
|26|BTS-000283290|OO3182|DFW-SBN|18:45|22:10|-4|20.6845%|ON TIME|ON TIME|Yes|
|26|BTS-000286830|OO5269|ORD-ABE|13:50|16:50|20|35.3553%|DELAYED|DELAYED|Yes|
|26|BTS-000294399|UA2650|SFO-SEA|12:55|15:17|33|50.2586%|DELAYED|DELAYED|Yes|
|26|BTS-000294430|UA2491|SFO-LAS|08:30|10:15|71|13.8499%|ON TIME|DELAYED|No|
|31|BTS-000201538|9E4947|ATL-EYW|17:40|19:34|23|17.1358%|ON TIME|DELAYED|No|
|31|BTS-000204918|AA4|LAX-JFK|10:30|18:58|23|16.8630%|ON TIME|DELAYED|No|
|31|BTS-000208090|AA1500|DFW-BNA|20:10|21:57|10|30.5003%|DELAYED|ON TIME|No|
|31|BTS-000236666|DL757|ATL-PHX|19:50|21:14|-2|18.0064%|ON TIME|ON TIME|Yes|
|31|BTS-000253601|DL1514|JFK-MIA|11:15|14:31|-6|9.8745%|ON TIME|ON TIME|Yes|
|31|BTS-000263559|F92932|SFO-LAS|19:51|21:28|49|46.2144%|DELAYED|DELAYED|Yes|
|31|BTS-000273529|YX5715|JFK-PIT|14:55|16:42|14|10.1884%|ON TIME|ON TIME|Yes|
|31|BTS-000288929|UA2181|SFO-FLL|22:50|07:29|16|42.5381%|DELAYED|DELAYED|Yes|
|31|BTS-000288976|UA1980|ORD-LGA|18:30|21:44|0|16.7797%|ON TIME|ON TIME|Yes|
|31|BTS-000289161|UA1074|SFO-BUR|16:26|17:50|151|36.6032%|DELAYED|DELAYED|Yes|

## Controlled weather sensitivity

AA, ORD to LAX on March 20, 17:00 to 20:00, 1,500 km and 180 minutes are held fixed. This is a sensitivity test, not a recorded schedule or a forecast. Normal inputs are 22 C, 65% humidity, 15 km/h wind and 10 km visibility. Each single change is relative to normal.

|Change|Score|Change in percentage points|
|---|---:|---:|
|Baseline|62.35%|0|
|Temperature 2 C|64.72%|+2.37|
|Humidity 95%|71.21%|+8.86|
|Wind 55 km/h|47.72%|-14.63|
|Visibility 1 km|64.58%|+2.23|
|All four together|56.94%|-5.41|

All six decisions were delayed. The wind change lowered this score enough to offset the other effects. Tree splits can depend on the other features, so individual differences need not add. This does not imply that strong winds prevent delays. No rule overrides the classifier. Seasonal coverage is narrow and forecasts differ from training observations.

## Recommendations

Use automatic historical lookup for grounded examples. Treat forecasts and manual scenarios as exploratory. Present false alarms and misses alongside F1 and accuracy. Compare any future calibration or alert-cost policy on a separate later cohort before considering a change. Investigate only strictly time-available congestion and previous-flight features. No threshold or model changes were made in diagnosis.

## Evidence and reproduction

[Metrics and feature order](../verification/diagnosis-20261218/metrics.json) | [Model checks](../verification/diagnosis-20261218/gate.json) | [Test run](../verification/diagnosis-20261218/tests.txt) | [Scenario inputs](../verification/diagnosis-20261218/scenarios.csv)

Run from the repository with dependencies installed. Use a new directory to avoid replacing any evidence.

~~~sh
python -B -m scripts.diagnose_predictions --out ../replay-new
python -B -m scripts.replay_ui ../replay-new
python -B -m pytest tests -q -p no:cacheprovider
~~~
