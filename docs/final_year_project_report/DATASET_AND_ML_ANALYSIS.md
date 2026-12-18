# 6. Dataset description and preprocessing

## 6.1 Source population and measured inventory

The Q1 source manifest under data/real/processed records 1,658,259 BTS archive rows. Filtering to the six origins leaves 318,396. Required-field and date filtering leaves 313,597. Schedule and timezone checks retain that count. Thirteen flights lack an eligible complete weather match. In Q2 the equivalent loss is 230 out of 347,266. The table measures local files with pandas defaults. Nulls count cells and duplicates count repeated whole rows. MB uses decimal units. Files outside real/ are demonstration data.

Table 6.1. CSV inventory relative to data/

|File|MB|Rows|Fields|Nulls|Duplicates|
|---|---|---|---|---|---|
|processed/merged_flight_weather.csv|0.7|8000|18|0|0|
|raw/flight_data.csv|0.39|8000|11|0|0|
|raw/weather_data.csv|4.92|87840|10|0|0|
|real/processed/flights.csv|27.86|313597|12|0|0|
|real/processed/flights_with_weather.csv|52.49|313584|20|0|0|
|real/processed/weather.csv|1.5|20673|7|2341|0|
|real/q2_2024/processed/coverage.csv|0.0|29|7|40|0|
|real/q2_2024/processed/flights.csv|33.62|347266|12|0|0|
|real/q2_2024/processed/flights_with_weather.csv|60.87|347036|20|0|0|
|real/q2_2024/processed/weather.csv|1.51|20623|7|2309|0|
|real/q2_2024/raw/noaa/72219013874_2024.csv|8.37|13448|98|968750|0|
|real/q2_2024/raw/noaa/72259003927_2024.csv|7.81|13458|101|1018675|0|
|real/q2_2024/raw/noaa/72295023174_2024.csv|8.16|14049|88|876750|0|
|real/q2_2024/raw/noaa/72494023234_2024.csv|7.51|13063|89|834176|0|
|real/q2_2024/raw/noaa/72530094846_2024.csv|8.45|14041|104|1098845|0|
|real/q2_2024/raw/noaa/74486094789_2024.csv|7.74|13048|100|966344|0|
|real/raw/noaa/72219013874_2024.csv|8.37|13448|98|968750|0|
|real/raw/noaa/72259003927_2024.csv|7.81|13458|101|1018675|0|
|real/raw/noaa/72295023174_2024.csv|8.16|14049|88|876750|0|
|real/raw/noaa/72494023234_2024.csv|7.51|13063|89|834176|0|
|real/raw/noaa/72530094846_2024.csv|8.45|14041|104|1098845|0|
|real/raw/noaa/74486094789_2024.csv|7.74|13048|100|966344|0|
|real/raw/noaa/isd-history.csv|2.91|29661|11|47297|0|

Wide station files include many optional fields. Their null totals do not measure missing model inputs. In the seven-column Q1 weather extract, temperature, humidity, wind and visibility have 564, 569, 556 and 652 missing entries respectively. The corresponding Q2 counts are 573, 579, 553 and 604. These counts overlap by row. Neither matched cohort has repeated flight IDs. This check alone cannot rule out distinct IDs representing one real event.

## 6.2 Joined schema and feature selection

Table 6.2. Q1 joined file before feature engineering

|Attribute name|Data type|Description|Purpose|
|---|---|---|---|
|flight_id|Text|Generated BTS row identifier|Trace predictions|
|carrier|Text|Airline code|Operator differences|
|origin_airport|Text|Departure code|Station key and model|
|destination_airport|Text|Arrival code|Route information|
|flight_date|Date text|Local departure date|Calendar derivation|
|scheduled_dep_hour|Integer|Origin local hour|Schedule|
|scheduled_arr_hour|Integer|Destination local hour|Schedule|
|distance_km|Float|Route length|Flight scale|
|scheduled_elapsed_time_min|Float|Planned duration|Schedule|
|dep_delay_min|Float|Observed departure offset|Label creation only|
|is_delayed|Integer|One if offset >= 15|Target|
|prediction_timestamp_utc|Datetime text|Scheduled departure less 60 minutes|Cutoff|
|station_id|Integer ID|NOAA identifier|Match key|
|airport_code|Text|Weather location|Audit|
|weather_timestamp_utc|Datetime text|Observation instant|Leakage check|
|temperature_c|Float|Air temperature in Celsius|Weather predictor|
|humidity_pct|Float|Relative humidity|Weather predictor|
|wind_speed_kmh|Float|Wind speed|Weather predictor|
|visibility_km|Float|Horizontal visibility|Weather predictor|
|weather_age_minutes|Float|Cutoff minus observation|Freshness audit|

## 6.3 Transformation into a fitted design matrix

acquire_flights prefers the operating airline when present. It rejects missing schedule and outcome fields, checks hours and minutes and multiplies miles by 1.609344. The date yields month, day of month, weekday starting at Monday zero, a weekend indicator and season computed as floor((month mod 12)/3) + 1. A peak indicator covers hours 7–9 and 16–19 inclusive. These six numeric features join four scheduled numeric fields and three categorical fields. The weather configuration adds four numbers. The counts 13 and 17 precede one-hot expansion.

In src/real_data/train.py, _prepare checks the time order and excludes outcome fields from predictors. _pipeline imputes numeric medians and most frequent categories, then ordinal-encodes categories with an unknown value of −1. SMOTENC creates additional minority examples within fitting data using three neighbours and designated categorical positions. StandardScaler then centres and scales numbers. OneHotEncoder expands categories and ignores unknowns. Evaluation rows keep their original prevalence. Because scaling follows sampling, distances in the sampling stage can be sensitive to units.

## 6.4 Partitions and leakage controls

Q1 contains 65,269 delayed and 248,315 other flights. Q2 contains 89,699 delayed and 257,337 others. The March holdout had already been examined in earlier research, so the later period adds useful evidence.

Table 6.3. Local flight dates in 2024

|Role|Dates inclusive|Rows|
|---|---|---|
|Fit|Jan 1 – Mar 1|204,776|
|Excluded|Mar 2–3|6,868|
|Validation|Mar 4–15|43,407|
|Excluded|Mar 16–17|7,065|
|Final Q1 test|Mar 18–31|51,468|
|Later evaluation|Apr 1 – Jun 30|347,036|

protocol_v2.with_availability assumes the label becomes available 24 hours after scheduled departure. purge_dates removes entire local dates until the last assumed fit label precedes the first evaluation prediction. The rule also applies to search and stacking folds. Missing times fail validation. Observed publication and reporting times are Not Available.

# 7. Methodology and machine learning algorithms

## 7.1 Objective and training design

Let y = 1 when actual departure minus scheduled departure is at least 15 minutes, and zero otherwise. The classifier produces a score s(x) for class one. A warning is issued when s(x) ≥ t. Learning minutes of delay would require a different regression objective.

In src/real_data/protocol_v2.py, fit_candidate samples at most 20,000 eligible training rows deterministically, evaluates two parameter combinations per family by expanding temporal folds and maximizes average precision [5]. The seed is 42. The winning settings are cloned and fitted on all 204,776 eligible rows. Every candidate is serialized and reloaded before validation. This limited search controls cost but cannot demonstrate global optimality.

## 7.2 Families and fitted settings

The following settings come from the ten saved joblib objects and the constructors in train._models and protocol_v2.candidate_pipeline. Each pair lists the control first. Table 12.1 gives each model's performance.

Table 7.1. Fitted settings

|Family|Shared configuration|Flight only|With weather|
|---|---|---|---|
|Logistic regression|1,200 iterations maximum|C 0.1, no weights|C 0.1, no weights|
|Random forest|120 trees, leaf minimum 5|Depth 8|Unlimited depth|
|XGBoost|160 trees, depth 5, row and column fractions 0.85|Rate 0.10|Rate 0.03|
|LightGBM|160 trees, 31 leaves, rate 0.05|Depth 12|Depth parameter −1|
|Temporal stacking|Logistic meta-model|C 1.0|C 0.3|

Logistic regression estimates s = 1/(1 + exp(−z)), where z is a weighted sum plus an intercept. Penalized log loss discourages large coefficients. It supplies a transparent linear benchmark but needs explicit interactions to represent a wind effect that varies by airport.

Random forest averages class probabilities across trees built using randomized features and training samples. Splits handle nonlinear boundaries and averaging limits reliance on any one tree. Large forests consume memory, and rare categories can still produce unstable leaves.

XGBoost adds trees to a running margin, Fₘ = Fₘ₋₁ + ηhₘ. It uses derivatives of the loss and regularizes tree complexity. Subsampling can limit overfitting. Learning rate and depth affect how quickly the model captures interactions and noise.

LightGBM also adds trees, using histogram-based splits and growing leaves by gain [6]. Concentrating splits in informative regions can capture local interactions efficiently. Leaf count and depth constrain overfitting. Its higher validation F1 in both experiments determined selection.

StrictTemporalStacking trains logistic, 50-tree forest and 60-tree LightGBM base pipelines on earlier rows. At fractions 0.6 and 0.8 it constructs later-fold scores for a logistic combiner. The combiner estimates a sigmoid of a weighted sum of these three scores. Bases then fit the complete eligible training partition. Complementary errors can help, but repeated fitting costs more and strongly correlated scores add little.

The majority baseline predicts the training prevalence for all flights and applies 0.50. It checks whether accuracy rewards an unusable alert policy. Separately, src/models/proposed.py includes conventional gradient boosting for the archived demonstration. It fits sequential loss corrections using 100 stages and rate 0.08. Its simple additive structure captures nonlinearities but depends on stage count. Comparable v2 performance is Not Available.

## 7.3 Selection and storage

train._threshold searches 0.10 through 0.90 in 0.01 increments, including exact 0.50. Ties favour proximity to 0.50 and then the larger value. select_winner ranks families by validation F1, lower Brier loss and family name. Both selections are saved before test scoring. No later training-plus-validation fit changes the selected state.

export_frozen records feature lists, settings, threshold and a SHA-256 identity for the serialized pipeline inside a joblib envelope. Reloaded validation probabilities must agree exactly. The enclosing file has a separate checksum. The application selects the corrected weather artifact through src/prediction/model_sources.py. Calling the predictor constructor without an explicit path can select the historical file instead.

# 8. Weather data integration

## 8.1 Collection and decoding

src/real_data/acquire.py uses the station history catalogue and annual NOAA Global Hourly CSVs [2]. discover_stations maps the six airports to station identifiers. acquire_weather parses composite fields and removes duplicate station-time pairs. _quality_pass accepts codes 0, 1, 4, 5 and 9. _token handles missing codes and divisors. Temperature and dew point are stored in tenths of a degree. Wind speed is decoded in metres per second and multiplied by 3.6. Visibility in metres is divided by 1,000.

For temperature T and simultaneous dew point D in Celsius, define g(z) = 17.625z/(243.04 + z). Relative humidity is 100 exp(g(D) − g(T)). Results outside 0–100 are discarded. A daily summary could include observations after the cutoff, which explains the preference for concurrent fields.

## 8.2 Point-in-time matching

The scheduled local time is converted using the origin timezone. The prediction cutoff precedes departure by an hour. match_weather first discards incomplete observations, then performs a sorted backward as-of join by station. An exact timestamp is valid. A report older than six hours is ineligible. For a 06:21 UTC cutoff a 06:00 report is eligible, while 06:30 would introduce future information. The complete-case policy can systematically lose unusual conditions if station outages correlate with disruptions.

## 8.3 Online behaviour and failures

_download reuses nonempty local files, streams new responses to a temporary file, checks HTTP status and uses a TLS-verifying urllib fallback on SSL errors. Timeouts are 20 seconds for connection and 180 seconds for reading through requests. Failed transfers can halt acquisition. Verify cached bytes against the source manifest because file size alone cannot establish correctness.

Historical acquisition is separate from prediction. The UI accepts manual measurements. Live weather and forecast feeds are Not Implemented. Precipitation above 2 mm, visibility below 3 km and wind above 30 km/h can trigger warning text. Pressure and condition labels are excluded from the real feature vector. Precipitation can change a warning while leaving the learned score unchanged. Chapter 12 measures the joint effect of adding four fields under the experimental protocol.

# 12. Results and discussion

## 12.1 Candidate performance

The authoritative directory is reports/results/experiments/full-training-frozen-v2-20261106-run02. W denotes the addition of weather. Val F1 uses March 4–15. Accuracy through Brier use March 18–31. AP is the average precision stored as pr_auc. Training-set scores are Not Verified. Comparing validation and test results cannot quantify the training gap.

Table 12.1. March results rounded to four decimals

|Model|Cutoff|Val F1|Accuracy|Precision|Recall|F1|ROC-AUC|AP|Brier|
|---|---|---|---|---|---|---|---|---|---|
|Logistic Regression|0.4900|0.4098|0.6634|0.3323|0.5314|0.4089|0.6608|0.3482|0.2129|
|Random Forest|0.4200|0.4149|0.6297|0.3153|0.5893|0.4108|0.6598|0.3491|0.1975|
|XGBoost|0.1700|0.4168|0.5506|0.2893|0.7218|0.4130|0.6667|0.3585|0.1610|
|LightGBM|0.2000|0.4232|0.6283|0.3222|0.6313|0.4267|0.6784|0.3710|0.1588|
|Stacking Ensemble|0.2400|0.4136|0.6853|0.3495|0.5065|0.4136|0.6693|0.3611|0.1607|
|Logistic Regression + W|0.3600|0.4094|0.5745|0.2983|0.6967|0.4177|0.6678|0.3600|0.1887|
|Random Forest + W|0.3900|0.4222|0.5920|0.3088|0.6967|0.4279|0.6793|0.3623|0.1897|
|XGBoost + W|0.2800|0.4191|0.6512|0.3275|0.5620|0.4138|0.6639|0.3471|0.1630|
|LightGBM + W|0.2300|0.4355|0.6550|0.3390|0.6057|0.4347|0.6853|0.3782|0.1581|
|Stacking Ensemble + W|0.2000|0.4206|0.6409|0.3275|0.6072|0.4255|0.6777|0.3684|0.1594|
|Majority|0.5000|0.0000|0.7809|0.0000|0.0000|0.0000|0.5000|0.2191|0.1714|

Accuracy counts all correct decisions. Precision divides true alerts by all alerts. Recall divides true alerts by actual delays. F1 is twice precision times recall divided by their sum. Specificity measures the fraction of other flights correctly left unflagged. The majority rule reaches 78.09% accuracy while catching zero delays. This illustrates why the study selects on validation F1.

Table 12.2. Selected LightGBM decisions

|Period and inputs|True negatives|False positives|False negatives|True positives|Specificity|
|---|---|---|---|---|---|
|March flight|25,220|14,973|4,157|7,118|0.6275|
|March weather|26,880|13,313|4,446|6,829|0.6688|
|Q2 flight|158,551|98,786|37,325|52,374|0.6161|
|Q2 weather|173,129|84,208|39,695|50,004|0.6728|

## 12.2 Interpreting the operating point

The weather model issued 20,142 March alerts. Of these, 13,313 were false, about 66.1%. Compared with the control, it avoided 1,660 false alerts and missed 289 additional delays. If one missed delay costs more than about 5.74 false alerts, the control has lower total error cost on this sample under a simple two-cost model. This calculation divides 1,660 by 289. It does not estimate airline costs or prescribe a threshold.

The two systems have different tuned thresholds. ROC plots recall against the false positive rate across thresholds. ROC-AUC estimates how often a delayed flight ranks above a randomly chosen negative, with ties receiving half credit. AP summarizes precision by recall increments [5]. Both improve slightly in March. Precision remains well below one half at the chosen cutoff.

![March ranking curves](graphs/march.png)

Figure 12.1. ROC and precision–recall curves reconstructed from the two March score files. The closeness of the curves puts the small ranking gains in context.

## 12.3 Transfer to the next quarter

Table 12.3. Frozen April–June results from external-q2-2024-frozen-v2-final

|Inputs|Accuracy|Precision|Recall|F1|ROC-AUC|AP|Brier|
|---|---|---|---|---|---|---|---|
|flight_only|0.6078|0.3465|0.5839|0.4349|0.6375|0.3653|0.1862|
|flight_plus_weather|0.6430|0.3726|0.5575|0.4466|0.6552|0.3764|0.1829|

The Q2 figures are saved evaluation results. Q2 delay prevalence is approximately 25.85% compared with 21.91% in the March test. Higher prevalence can lift precision even with weaker ranking. Weather F1 increases over time while ROC-AUC declines to 0.6552. Brier loss, the mean squared difference between the score and binary outcome, worsens from 0.1581 to 0.1829. These changes caution against judging transfer by one measure.

![Time comparison](graphs/march_vs_external.png)

Figure 12.2. Archived March and Q2 performance from the final external evaluation.

![Q2 decisions](graphs/external_confusion_matrices.png)

Figure 12.3. Archived Q2 confusion matrices. The weather model misses 39,695 delays.

## 12.4 Feature use and calibration

The loaded weather LightGBM reports 354 temperature splits, 141 humidity splits, 529 wind splits and 196 visibility splits in its last four numeric positions. Counts measure how frequently the trees split on each field. They do not measure direction, magnitude or causal importance. A variable with many possible cut points may receive more splits. UI rule indicators are a separate calculation.

The saved threshold study in reports/research/corrected-v2-threshold-calibration-20261113-final found a validation F0.5 weather cutoff of 0.32. In March it produced 6,529 false alarms and 6,831 misses. A stricter 0.39 policy produced 3,577 false alarms and 8,453 misses. These are research alternatives. The application retains 0.23. Sigmoid and isotonic calibration did not improve the weather Brier score on the chronological check and test. Reuse of validation data limits the independence of this research.

![Reliability](graphs/flight_plus_weather_reliability.png)

Figure 12.4. Archived weather reliability comparison. The diagonal represents agreement between scores and observed rates within bins.
