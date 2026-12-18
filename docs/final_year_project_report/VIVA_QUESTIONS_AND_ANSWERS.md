# Viva preparation

## Two-minute introduction

Good morning. My project is Flight Delay Prediction Using Machine Learning with Weather Data Integration. I wanted to answer a practical question. If we know a flight's schedule, does checking weather at the departure airport help us identify delays?

I defined a delay as departure at least fifteen minutes after schedule. I set the prediction time one hour before departure. This matters because using weather observed after that point would give the model information a user could not have had.

I compared two versions on the same flights. The first uses the schedule, airline, route and calendar. The second adds temperature, humidity, wind speed and visibility. I used US flight records and weather observations from six airports. I compared five learning methods. LightGBM gave the best validation F1 for both versions.

On the March test, the weather version reduced false alerts by 1,660. It also missed 289 more delays. This is the main result I would ask you to remember. Adding weather improved some measures, but a system that must catch every possible delay would need a different decision policy.

I built a Streamlit demonstration where you can enter a flight, change the weather and inspect the model comparison. I also checked the frozen models on a later quarter. The application demonstrates historical prediction. It does not track live aircraft or forecast the weather.

## Five-minute explanation

Imagine a departure scheduled for nine in the morning. At eight, a passenger wants to know whether a delay is likely. At that point we know the schedule. We may have a recent weather report. We cannot use the actual departure time. That simple distinction shapes the whole experiment.

I used airline on-time records from the US Bureau of Transportation Statistics. I selected Atlanta, Dallas Fort Worth, New York JFK, Los Angeles, Chicago O'Hare and San Francisco as origins. The first three months of 2024 supplied more than 313,000 flights with complete weather. A separate set from April through June allowed me to check whether the same models still worked later.

First I checked the schedule and converted route distance to kilometres. I kept the actual delay only to decide the correct answer. A delay of fourteen minutes is class zero. Fifteen minutes is class one. I converted the departure time to UTC so I could compare it with a station report.

Next I matched each origin to a NOAA station. I filtered the observations and chose the latest complete one at or before the decision time. I allowed up to six hours of age. If a nine o'clock flight has reports at 7:50 and 8:10, I can use 7:50. Even though 8:10 is before departure, it is after my prediction cutoff.

I built two versions of the input. The first uses thirteen fields, including the carrier, endpoints, hours, distance, duration and calendar information. The second adds four measurements. Both versions see the same flights. This avoids giving one version a different test population.

The model training process follows time order. There are gaps between fitting, validation and testing. These gaps allow time for earlier outcomes to become known. I assumed a day of reporting delay after scheduled departure. Actual reporting times were unavailable, so this remains a limitation.

The training pipeline handles missing values, represents categories numerically and creates extra minority examples inside training folds. It scales numeric values and expands categories into indicator columns. I compared logistic regression, random forest, XGBoost, LightGBM and a stacking ensemble. LightGBM builds trees in sequence. Each new tree helps correct mistakes in the current estimate. It can capture a relationship that changes by airport or hour.

For each family I used validation data to choose a threshold. I used F1 because it combines the share of alerts that are correct with the share of actual delays found. Always predicting on time gives around seventy-eight percent accuracy in March, but it finds no delays. That is why accuracy alone would give a misleading answer.

Both winners were LightGBM. Their thresholds were 0.20 and 0.23. I kept the fitted models unchanged for the test. The weather model found 6,829 of 11,275 delays. It produced 13,313 false alarms. Its F1 was 0.4347 compared with 0.4267 for flight information alone. The improvement was small. The later quarter also showed better F1 with weather, but the model ranked flights less well than in March.

In the demonstration I will enter a case and show the score, threshold and decision. Then I will change precipitation alone in the simulator. A warning can change because it follows a written rule. The real model uses no precipitation field. This is a useful way to explain the difference between interface advice and a learned decision.

My contribution is the complete comparison, from time-aware data matching through a reusable model to an interface that exposes the decision. Before practical deployment I would verify actual data arrival times, add more seasons and estimate the costs of false alerts and missed delays.

## Review questions

### 1. What is your question?

Does origin weather improve departure-delay classification on the same flights?

### 2. What is your contribution?

I connect time-aware matching, a paired experiment, frozen models and an interactive demonstration.

### 3. What is the label?

One for departure at least 15 minutes late and zero otherwise.

### 4. Is a 14-minute delay positive?

No. The threshold includes 15 minutes.

### 5. Why classification?

The decision is whether a delay crosses a boundary. Predicting minutes would need regression.

### 6. When is the decision made?

One hour before scheduled departure in the historical study.

### 7. Where are the flights from?

BTS monthly US reporting-carrier files.

### 8. Where is the weather from?

NOAA Global Hourly station files.

### 9. Which origins are covered?

ATL, DFW, JFK, LAX, ORD and SFO.

### 10. How large is Q1?

313,584 matched flights, including 65,269 delayed departures.

### 11. How many flights were unmatched in Q1?

Thirteen of 313,597 eligible flights.

### 12. Why use UTC?

It gives local schedules and station reports a common time reference.

### 13. What is a backward join?

It finds the latest eligible earlier or simultaneous observation for that station.

### 14. How old can weather be?

At most six hours at the cutoff.

### 15. What if the newest row is incomplete?

The join searches complete rows. An older complete observation may still qualify.

### 16. How is humidity obtained?

From temperature and dew point measured together.

### 17. Which four weather values enter the model?

Temperature, relative humidity, wind speed and visibility.

### 18. Is rain an input?

Precipitation affects a written warning in the real interface. It is absent from the trained feature list.

### 19. Does the app fetch live weather?

No. Users supply the values during prediction.

### 20. What is the control?

A 13-feature flight-only model on the same matched rows.

### 21. Why are there 17 proposed fields?

Four weather numbers extend the 13 flight fields before one-hot encoding.

### 22. Which values are categorical?

Carrier, origin and destination.

### 23. Why use one-hot encoding?

It represents each category by an indicator without assuming a meaningful order.

### 24. How are missing numeric values handled?

The pipeline uses training medians after the required-field and complete-weather filters.

### 25. What does SMOTENC do?

It creates minority training examples while accounting for categorical fields.

### 26. Why keep the test set unchanged?

It must reflect the observed mix of delayed and other flights.

### 27. What is leakage?

Using information in development that would be unavailable at decision time.

### 28. Why purge dates?

To keep assumed earlier label availability strictly before later predictions.

### 29. What is the reporting assumption?

Labels become available 24 hours after scheduled departure.

### 30. How many rows are used for fitting?

204,776 eligible rows.

### 31. Where do the remaining Q1 rows go?

43,407 validation, 51,468 test and 13,933 excluded at boundaries.

### 32. What does logistic regression learn?

A weighted sum mapped to a score by a sigmoid.

### 33. How does a forest predict?

It averages estimates from many randomized trees.

### 34. What is boosting?

It adds trees sequentially to reduce remaining error.

### 35. How does LightGBM grow trees?

It prioritizes the leaf with the best split gain.

### 36. How is stacking different?

A logistic combiner learns from earlier-trained models' predictions on later rows.

### 37. How did you tune parameters?

Two sampled settings per family and system, using temporal folds and average precision.

### 38. How did you choose the winner?

Highest validation F1, then lower Brier loss and family name.

### 39. Why freeze the model?

Refitting could change scores and invalidate the selected threshold.

### 40. What are the two thresholds?

0.20 flight only and 0.23 with weather.

### 41. Does equality trigger a delay?

Yes. The unrounded score is compared using greater than or equal.

### 42. What is precision?

The fraction of alerts that are truly delayed.

### 43. What is recall?

The fraction of actual delays detected.

### 44. What is F1?

The harmonic mean of precision and recall.

### 45. Why is accuracy insufficient?

The always-on-time rule gets 78.09% in March while missing every delay.

### 46. What is ROC-AUC?

A measure of how well the model ranks delayed flights above other flights.

### 47. What does Brier loss measure?

Mean squared error of scores against zero or one. Lower is better.

### 48. How many March false alarms were there?

13,313 with weather and 14,973 without it.

### 49. What did adding weather cost?

At the selected thresholds it missed 289 more delays in March.

### 50. How did F1 change?

It rose from 0.4267 to 0.4347 in March.

### 51. What happened later?

Weather F1 reached 0.4466 in Q2 while ROC-AUC fell to 0.6552 from March.

### 52. Is the score calibrated?

No reliable calibration is claimed. The saved application uses raw scores.

### 53. Can you explain an incorrect case?

The LAX to CLT replay scored 0.1404 but departed exactly 15 minutes late.

### 54. Are split counts causal evidence?

No. They count how often fields appear in tree decisions.

### 55. What is the frontend?

Streamlit renders Python widgets and styled result cards.

### 56. Where is the backend?

Python modules in the same process load and run the pipeline.

### 57. What database do you use?

Files store the data, models and metadata. There is no database server.

### 58. What happens if the model is missing?

A loading error appears. The app does not silently switch to the demo.

### 59. Why check hashes?

To detect a mismatch with the trusted experiment records.

### 60. How many tests passed?

The focused run passed 133. An earlier full run passed 274, with overlap.

### 61. Is Docker verified?

The recipe exists. A successful running container is unverified.

### 62. What should be improved first?

Verify publication times and test across more seasons before issuing live alerts.