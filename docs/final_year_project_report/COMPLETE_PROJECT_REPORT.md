# Flight Delay Prediction Using Machine Learning with Weather Data Integration

Final year project report

Student [Name] • Roll number [Number] • Guide [Name]

[Department] • [Institution] • [Academic year]

## Contents

1. Introduction

2. Literature survey

3. System analysis

4. System requirements

5. System design and architecture

6. Dataset description and preprocessing

7. Methodology and machine learning algorithms

8. Weather data integration

9. System implementation

10. Complete project working

11. Testing and validation

12. Results and discussion

13. Application screenshots and outputs

14. Advantages, limitations and challenges

15. Future enhancements

16. Conclusion

17. References

18. Appendix

# 1. Introduction

## 1.1 Abstract

Can weather information available before departure reduce unnecessary delay alerts? This study compares two classifiers on identical flights from six US origins. Each estimates whether departure will occur at least 15 minutes late. The extended model adds four surface observations to a schedule and route description. A chronological experiment selected LightGBM for both configurations. On 51,468 March flights, the weather configuration reduced false alarms by 1,660 while missing 289 additional delays. Its F1 rose from 0.4267 to 0.4347. On 347,036 later flights the direction of this trade-off persisted. A Streamlit interface demonstrates individual scoring and controlled changes in weather. The results support historical comparison. A service that issues passenger alerts would still require verified data availability, calibration and a decision rule tied to error costs.

Keywords — departure delay, BTS, NOAA, LightGBM, temporal validation, class imbalance.

## 1.2 Background, motivation and problem

A schedule gives a planned departure. A traveller deciding when to leave for the airport needs information before that time. A post-flight record can explain a disruption but would make a prediction experiment misleading if used as an input. The design therefore fixes a decision time one hour before scheduled departure and asks which fields could plausibly have been known then.

A second difficulty is the low frequency of delays. A rule that always declares an on-time flight can appear accurate while failing every traveller who experiences a qualifying delay. The research question concerns the balance between finding delays and avoiding false warnings, alongside the ability to rank flights by risk.

## 1.3 Objectives and scope

The objectives are to build an auditable historical join, compare five families under two feature sets, preserve the selected decision rules and demonstrate them through a browser. The scope covers ATL, DFW, JFK, LAX, ORD and SFO during January through June 2024. The outcome is binary departure status. Delay duration, cancellations, arrival lateness and downstream connections remain outside this target.

## 1.4 Expected outcomes and applications

The deliverables are reusable fitted pipelines, a paired comparison and an interactive teaching tool. An analyst can study how alert volumes change under alternative policies. A student can hold a route fixed and vary wind or visibility. Neither exercise establishes a safe basis for changing a passenger's arrival time at the gate.

# 2. Literature survey

## 2.1 From reporting to prediction

BTS publishes historical airline performance and delay statistics [1]. A simple planning approach groups previous flights by carrier or hour and uses the group delay rate. Small groups give unstable rates, while large groups hide interactions. This is a conceptual comparator. The measured naive control here assigns every flight the training prevalence as its score.

## 2.2 Network and weather studies

Rebollo and Balakrishnan [3] investigate local and network delay states. Their approach highlights a missing input in a schedule-only design. Two flights with identical schedules may face different congestion because preceding flights arrived late. Reproducing such state variables would require timestamped network information available before scoring.

Belcastro and colleagues [4] combine timetable information with weather at departure and arrival airports to study arrival delays. This offers a different design choice. For a departure decision, destination weather observed near arrival could lie hours in the future. The present implementation restricts the match to earlier origin observations. These differences in outcome and information horizon prevent a direct comparison of scores.

## 2.3 Meteorological context and research gap

NOAA's station archive [2] supplies time-stamped observations. Low visibility can constrain airport operations, while high winds can make runway conditions less favourable. Temperature and moisture may describe conditions associated with such disruptions. The model observes neither operational decisions nor the cause of a particular delay. A local observation also misses conditions elsewhere on the route.

The specific gap addressed here is whether four origin measurements add predictive information for the same flights when the decision time, fitting protocol and evaluation dates are held fixed. Comparing ranking metrics helps separate this question from the effects of choosing different decision thresholds. The project makes no claim of inventing a new learning algorithm.

# 3. System analysis

## 3.1 Existing and proposed systems

The existing system in the comparison is a trained flight-only control. It encodes the carrier, endpoints, schedule, distance, duration and derived calendar fields. The proposed pipeline extends each row before fitting. Restricting both systems to the same matched sample avoids crediting the weather system for an easier set of flights. This also means the experiment does not measure how the control performs on unmatched flights.

Table 3.1. Controlled comparison

|Dimension|Flight only|Flight plus weather|
|---|---|---|
|Predictors|13|17|
|Information available|Schedule and route|Same plus origin observations|
|Selected family|LightGBM|LightGBM|
|Decision threshold|0.20|0.23|
|Primary use|Comparison reference|Default interactive prediction|
|Weakness|No surface conditions|Requires four usable measurements|

## 3.2 Feasibility

Technical feasibility is supported by serialized estimators, local CSV files, verified host tests and an operational local interface. Inference avoids the expense of rerunning a parameter search. Reproduction of the full experiment needs substantially more storage and memory because ten pipelines and their predictions are retained.

Economic feasibility follows from the use of public historical files and local computation. Storage, network transfer, maintenance and possible LFS charges remain real costs. A monetary budget is Not Available. Operationally, a student can demonstrate a supported route offline once the artifacts are present. Manual entry of weather and the high false alarm rate make unattended use premature.

# 4. System requirements

## 4.1 Computing environment

The verified host record uses Python 3.13.9 on Windows. A CPU, memory for the selected pipeline, disk for artifacts and a browser are required. A GPU is not required by the recorded configuration. Minimum CPU, RAM and disk benchmarks are Not Available. The weather forest candidate alone occupies roughly 325 MB. Plan separate space for raw archives, decoded frames and new experiments.

Table 4.1. Pinned runtime and purpose

|Package|Version|Use|
|---|---|---|
|pandas|3.0.6|CSV frames and time joins|
|numpy|2.5.3|Array arithmetic and score checks|
|scikit-learn|1.9.1|Estimators, transforms and metrics|
|imbalanced-learn|0.14.2|Mixed-type minority sampling|
|xgboost|3.4.1|Boosted tree candidate|
|lightgbm|4.7.0|Selected tree ensembles|
|streamlit|1.64.0|Python browser interface|
|joblib|1.6.0|Estimator serialization|
|matplotlib|3.11.2|Evaluation figures|
|seaborn|0.13.2|Statistical chart styling|
|requests|2.34.2|Historical file downloads|

Python implements both UI callbacks and model logic. Embedded HTML and CSS style result cards. CSV stores rows, JSON records metadata and joblib preserves fitted state. A relational database, separate JavaScript client and custom HTTP prediction API are Not Implemented. PowerShell runs the project locally. Git LFS handles large binaries, pytest 9.1.1 supports tests and Docker describes a portable runtime.

## 4.2 Functional and quality requirements

The system must accept supported flight details, validate physical ranges, distinguish historical and demonstration models, score a single row, display a decision with its threshold and compare controlled scenarios. The results page must use the matching test predictions. Research runs must record exclusions and preserve the fitted state used for selection.

Quality requirements include chronological isolation, reproducible partitions, integrity checks, explicit error messages and clear separation of rules from learned scores. Latency targets, concurrency guarantees, access control and uptime commitments are Not Verified.

# 5. System design and architecture

## 5.1 Components and interfaces

Streamlit reruns Python on interaction. The sidebar selects a source and a page. The loaded predictor wraps a fitted pipeline, while the results module reads verified historical outputs independently. Files form the persistence boundary. No database exists, so an entity relationship diagram does not apply. The manual input is a mapping and the output is a dictionary of scores, status and warning fields.

## 5.2 Overall architecture

```mermaid
flowchart TD
    BTS-->Join
    NOAA-->Join
    Join-->Training
    Training-->Artifacts
    Training-->Scores
    Artifacts-->Streamlit
    Scores-->Streamlit
    Streamlit-->Browser
```

Figure 5.1. The acquisition and fitting path supplies two separate inputs to the application. The estimator scores new cases and the saved predictions support comparison.

## 5.3 System workflow

```mermaid
flowchart TD
    Start-->SelectSource-->Verify
    Verify-->|Valid|Form
    Verify-->|Failed|Error
    Form-->Predict-->Display
```

Figure 5.2. A loading failure ends the scoring path until matching files are restored. The user chooses the source explicitly.

## 5.4 Data flow level 0

```mermaid
flowchart TD
    BTS-->|Schedules|System
    NOAA-->|Observations|System
    Student-->|Case|System
    System-->|Risk and metrics|Student
```

Figure 5.3. The boundary includes historical processing and interactive inference. The student supplies a case and receives a risk decision.

## 5.5 Data flow level 1

```mermaid
flowchart TD
    Archives-->Clean-->Match-->Cohort
    Cohort-->Fit-->Model
    Model-->Score
    User-->Score-->User
    Fit-->TestResults-->Dashboard-->User
```

Figure 5.4. Collection and joining produce the cohort. Training writes model state and evaluation data for two distinct consumers.

## 5.6 Data flow level 2 — matching

```mermaid
flowchart TD
    Schedule-->Cutoff
    Origin-->Station
    Observations-->QualityFilter
    QualityFilter-->BackwardJoin
    Cutoff-->BackwardJoin
    Station-->BackwardJoin
    BackwardJoin-->CompleteRows
    BackwardJoin-->Exclusions
```

Figure 5.5. The matching process uses a station key and a UTC cutoff. Missing matches are excluded and counted.

## 5.7 Use cases

```mermaid
flowchart TD
    Student-->Predict
    Student-->Simulate
    Student-->Compare
    Student-->Methodology
    Student-->About
    Researcher-->Train
    Researcher-->Evaluate
```

Figure 5.6. The student uses the five navigation choices. The researcher works through the command line. Arrows denote access.

## 5.8 Activity

```mermaid
flowchart TD
    Enter-->Validate
    Validate-->|Invalid|Correct-->Enter
    Validate-->|Valid|Score-->Result
    Result-->Download
    Result-->Enter
```

Figure 5.7. Validation failures return control to the input step. After a result the user can export a summary or revise the scenario.

## 5.9 Prediction sequence

```mermaid
sequenceDiagram
    Student->>Streamlit: Submit flight and weather
    Streamlit->>Predictor: predict_single
    Predictor->>Predictor: Validate and derive fields
    Predictor->>Pipeline: predict_proba
    Pipeline-->>Predictor: Two scores
    Predictor-->>Streamlit: Label, threshold and flags
    Streamlit-->>Student: Result card
```

Figure 5.8. The UI passes a mapping to the prediction class. The pipeline returns two class scores before the predictor applies its stored threshold.

## 5.10 Machine learning pipeline

```mermaid
flowchart TD
    Cohort-->PurgeDates
    PurgeDates-->Train-->Search-->FullFit-->Reload
    Reload-->Select
    PurgeDates-->Validation-->Select
    Select-->Freeze-->Evaluate
    PurgeDates-->Test-->Evaluate
```

Figure 5.9. Search uses only eligible training folds. Validation chooses a decision rule before the test rows are scored.

## 5.11 Weather integration

```mermaid
flowchart TD
    NOAA-->Quality
    Quality-->Temperature-->Humidity
    Quality-->DewPoint-->Humidity
    Quality-->WindKmh
    Quality-->VisibilityKm
    Humidity-->Complete
    Temperature-->Complete
    WindKmh-->Complete
    VisibilityKm-->Complete
    Complete-->StationTimeJoin
```

Figure 5.10. Temperature and dew point jointly determine humidity. Wind and visibility need unit conversion before completeness screening.

## 5.12 Delay decision

```mermaid
flowchart TD
    Validated-->Transform-->LightGBM-->Score
    Score-->|At least threshold|Delayed
    Score-->|Below threshold|OnTime
    Validated-->Rules-->Flags
```

Figure 5.11. The binary comparison operates on the unrounded positive score. The warning path shares the inputs but cannot override the class.

## 5.13 Local deployment

```mermaid
flowchart TD
    Browser-->|Port 8501|Streamlit
    Streamlit-->PythonRuntime
    PythonRuntime-->LocalArtifacts
    PythonRuntime-->SavedMetrics
    Dockerfile-.->OptionalContainer-.->Streamlit
```

Figure 5.12. A browser connects to Streamlit. The optional container recipe packages the same application. A successful image build is Not Verified.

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

# 9. System implementation

## 9.1 Module interfaces

Table 9.1. Source and processing responsibilities

|File|Entry point|Input|Operation|Output|
|---|---|---|---|---|
|src/real_data/acquire.py|acquire_all|BTS ZIP and NOAA CSV|Decode, filter and match with pandas|Joined CSV and source manifest|
|src/real_data/integrity.py|verify_csv|Path and contract|Check dataset evidence|Acceptance or failure|
|src/real_data/train.py|_prepare and _pipeline|Joined rows|Derive fields and compose sklearn transforms|Candidate inputs|
|src/real_data/protocol_v2.py|run and export_frozen|Eligible time partitions|Tune, fit and freeze|Artifacts and score files|
|src/real_data/quality_gate.py|Module CLI|Experiment directory|Check provenance and results|Acceptance evidence|
|src/real_data/later_period.py|evaluate_frame|Q2 and frozen models|Score unchanged configurations|External metrics|
|src/evaluation/threshold_calibration.py|Module CLI|Validation and test scores|Compare policies and calibration|Research tables and plots|
|src/evaluation/comparison.py|load_comparison and comparison_figures|Verified test files|Build matrices and curves|Streamlit charts|
|src/prediction/model_sources.py|MODEL_SOURCES|Sidebar choice|Resolve saved path|Artifact location|
|src/prediction/predict.py|FlightDelayPredictor|Model and mapping|Validate, score, simulate|Decision and flags|
|src/feature_engineering/pipeline.py|add_temporal_features|Input frame|Derive calendar and peak fields|Inference frame|
|app/app.py|load_predictor|Selected path|Load or describe failure|Interactive pages|
|src/weather/integrator.py|integrate_flight_weather|Demo frames|Combine legacy inputs|Demo dataset|
|src/models/proposed.py|train_proposed_models|Demo matrix|Compare archived candidates|Historical results|

## 9.2 Source extracts

The following lines from src/real_data/acquire.py establish the target and enforce a station-specific time direction. The first line belongs to acquire_flights and the remaining lines belong to match_weather.

```python
    flights["is_delayed"] = (flights.dep_delay_min >= 15).astype("int8")
    joined = pd.merge_asof(flights.sort_values("prediction_timestamp_utc"),
                           right.sort_values("weather_timestamp_utc"),
                           left_on="prediction_timestamp_utc", right_on="weather_timestamp_utc",
                           by="station_id", direction="backward", allow_exact_matches=True,
                           tolerance=pd.Timedelta("6h"))
```

The following selected lines from predict_single show the real scoring branch and the later decision. Between these steps the implementation checks finite scores, bounds and a sum close to one.

```python
            X_raw = df_proc[self.num_cols + self.cat_cols]
            probabilities = self.model.predict_proba(X_raw)[0]
        delay_prob = float(probabilities[1])
        pred_class = int(delay_prob >= self.threshold)
        status = "DELAYED" if pred_class == 1 else "ON TIME"
```

## 9.3 Exploration and presentation

The exploratory evidence consists of source-stage counts, missing-weather audits, distribution shift and airport/month breakdowns. See reports/audit/weather_coverage_report.md and the final external directory's numeric_distribution_shift.csv and monthly_airport_metrics.csv. Earlier audits describe their own experiments. No project notebook is required for the active path.

The sidebar and forms run in the Streamlit process. The comparison page reconstructs plots from saved predictions. The simulator calls simulate_weather with a baseline and permitted weather changes. generate_audit_certificate supports a downloadable text summary. Loader failures distinguish missing files, unavailable dependencies, incompatibility and corrupt artifacts. The user must explicitly choose a legacy model.

# 10. Complete project working

## 10.1 Interactive execution

1. Start Streamlit from the application project root. It executes app/app.py and resolves the selected source.
2. load_predictor passes the corrected path and manifest to FlightDelayPredictor. A verification failure displays a recovery message.
3. Choose a carrier, different origin and destination, local date, local departure and arrival hours, distance in kilometres and scheduled minutes.
4. Enter temperature, humidity, wind and visibility. Other controls provide context for warnings. There is no automatic lookup.
5. validate_input copies the mapping, normalizes codes, checks dates, permitted categories and numeric ranges. A missing required value raises an error.
6. add_temporal_features builds the calendar fields. The stored feature lists impose the trained order. The fitted pipeline transforms the row without oversampling.
7. predict_proba returns the two scores. predict_single tests the positive score against the saved threshold before rounding and computes independent warning indicators.
8. The page displays status, scores, input summary and technical metadata. Download the text summary or revise the inputs. The simulator instead starts with an AA flight on March 20 at 17:00, lasting 180 minutes over 1,500 km. Changing the origin can also change the destination when LAX is selected.

## 10.2 Recorded replay through the Python predictor

The first selected weather test record, BTS-000211446, is an AA departure from LAX to CLT on 18 March 2024. Its local scheduled hours are 0 and 8, distance 3,419.856 km and duration 280 minutes. At the 06:21 UTC cutoff the observation from 06:00 UTC supplied 13.3 °C, 86.53188439410813% humidity, 11.16 km/h wind and 16 km visibility. The Python replay used the joined record, with only the trained fields entering inference.

The saved score is 0.14036980943080585. The replay returned ON TIME, delay_probability 0.1404, ontime_probability 0.8596 and no risk flags. The actual departure delay was 15 minutes. This is a false negative. The recorded outcome is used to evaluate the decision. The manual UI has coarser slider steps, so this example documents a Python call rather than a manual transcription.

# 11. Testing and validation

## 11.1 Objectives and evidence

The checks distinguish software correctness from predictive success. A replay passes when it reproduces a stored decision even when the decision is wrong. The focused run used pytest without its cache provider and a fresh temporary directory. tests/test_prediction.py covers class outputs, nonfinite weather, normalization and summary behaviour. tests/test_input_validation.py and tests/test_comparison.py cover the input contract and result loading. The run completed in 48.76 seconds.

Table 11.1. Validation record

|Test case ID|Module|Test scenario|Input|Expected output|Actual output|Status|
|---|---|---|---|---|---|---|
|01|Integrity|Compare SHA-256|Q1 join|Manifest hash|Matched|Pass|
|02|Weather|Check age range|Both joins|0 to 360 min|Q1 0–360, Q2 0–359|Pass|
|03|Data|Find duplicate IDs|Both joins|Zero|Zero each|Pass|
|04|ML|Recompute seven metrics|Ten March score files|CSV agreement|All ten agree|Pass|
|05|Inference|Replay known case|BTS-000211446|Stored class zero|ON TIME, 0.1404|Pass|
|06|HTTP|GET health|Local Streamlit|ok|ok|Pass|
|07|UI|Submit defaults|Form button|Result summary|Summary visible|Pass|
|08|UI|Open other pages|Sidebar|Four views|Four captured|Pass|
|09|Unit and integration|Prediction, validation and comparison suites|Three test files|No failures|133 passed|Pass|
|10|Regression|Prior host run|Full suite|No failures|274 passed|Prior pass|
|11|Deployment|Build and serve|Dockerfile|Healthy container|Not Verified|Proposed|
|12|Acquisition|Interrupt file stream|Test fixture|No partial final file|Not Verified here|Proposed|
|13|Performance|Concurrent scoring|Multiple sessions|Measure latency and memory|Not Available|Proposed|

## 11.2 Test boundaries

The earlier full result comes from verification/final-github-20261113/REPORT.md and pytest.xml. It overlaps the focused run. Do not add the counts. The project also contains protocol, activation, integrity, sampling, later-period and deployment tests. Streamlit AppTest [7] simulates user interactions. Current browser evidence was captured separately using Chrome and a loopback server. This verifies selected paths on one host. There is no custom prediction endpoint to test. The remote data services were not exercised by the local scoring tests.

The metric check read each test CSV, compared is_delayed against prediction for accuracy, precision, recall and F1, and used delay_probability for ROC-AUC, average precision and Brier loss. NumPy allclose compared those results with model_comparison.csv. The naive baseline has no individual candidate prediction CSV and is reported from its saved row.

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

# 13. Application screenshots and outputs

## 13.1 Chrome session

These captures come from the local Streamlit interface. They show the visible viewport. Scroll within the application for additional plots and metadata. The manual page serves as the landing screen.

![View 1](screenshots/0.png)

Figure 13.1. Manual predictor — route, schedule and weather controls collect one case.

![View 2](screenshots/1.png)

Figure 13.2. Prediction result — submitting the defaults exposes the decision and input summary. This screen is separate from the Chapter 10 replay.

![View 3](screenshots/2.png)

Figure 13.3. Weather simulator — controls change a hypothetical scenario and show sensitivity.

![View 4](screenshots/3.png)

Figure 13.4. System comparison — historical test metrics and diagnostics compare the selected pipelines.

![View 5](screenshots/4.png)

Figure 13.5. Academic methodology — the page explains the learning and selection procedure.

![View 6](screenshots/5.png)

Figure 13.6. About project — scope and project information for reviewers.

## 13.2 Error view

Figure 13.7. Screenshot placeholder — missing artifact. In a disposable copy without the corrected files, start the app and capture the loader message and selected source together. Never rename the protected original. The message should identify the missing artifact or manifest. A browser capture of that failure is Not Available.

# 14. Advantages, limitations and challenges

## 14.1 Implementation status and readiness

Table 14.1. Project status

|Capability|Status|Evidence or remaining work|
|---|---|---|
|Historical integration|Implemented|Two matched cohorts and manifests|
|Training and selection|Implemented|Ten frozen candidates|
|Prediction and comparison|Implemented|Browser views and focused tests|
|What-if analysis|Implemented|Fixed hypothetical schedule|
|Calibration|Research only|Raw scores remain active|
|Live feeds and flight lookup|Not Implemented|Manual entry required|
|Container|Partial|Recipe exists, runtime Not Verified|
|Public deployment|Not Verified|No confirmed service or LFS distribution|
|Operational monitoring|Not Implemented|No drift or service targets|

## 14.2 Benefits and residual risks

Paired evaluation makes the alert trade-off measurable. Frozen artifacts allow an examiner to reproduce a decision without retraining. The simulator helps students distinguish model sensitivity from handwritten conditions. Complete-date purging addresses a timing problem that a random split would overlook.

The evidence covers only two quarters and six origins. Correlated flights share weather and infrastructure. Treating each row as independent could understate uncertainty. The exclusion of incomplete weather may favour well-observed periods. Missing flight outcomes also limit the population. Observations at the origin cannot account for aircraft rotation or earlier network disruption.

## 14.3 Known issues, security and performance

No new failing assertion was observed in the focused suite. Known review risks include older root documents and a direct Python constructor default that differs from the UI. The handwritten evening warning covers 16–20, while the learned peak field covers 7–9 and 16–19. Presenting them as identical would mislead users. The manual form accepts independently entered schedule fields and does not establish that a flight actually exists.

Only load trusted joblib files. Checksums detect changes relative to trusted manifests but cannot establish the publisher's identity. Restrict write access to artifacts and avoid placing credentials or personal data in summaries and logs. Review authentication, network exposure, input escaping and logging before public hosting. Inference reuses a fitted model. Batch evaluation, repeated scenario sweeps and forest loading can cost more memory and CPU than one prediction. Concurrent capacity is Not Verified.

The project is suitable for an academic demonstration with explicit caveats. It has insufficient evidence for operational passenger alerts.

# 15. Future enhancements

## 15.1 Evidence priorities

First capture actual publication times for weather, schedule changes and labels. Replay each decision using only records available at the cutoff. Extend evaluation to other seasons, smaller airports and disruption periods. Measure recall and false alarms by origin and month, and estimate uncertainty using time blocks. Compare a fallback model on unmatched flights against the complete-case policy.

## 15.2 Models and operations

Reserve separate time windows for calibration and final assessment. Ask stakeholders to quantify alert and miss costs before choosing a cutoff. Evaluate aircraft rotations, congestion and timestamped forecasts as additional features. Compare sequence models only after collecting sufficient histories. Assess explanation stability using held-out permutation tests.

A future service could integrate airline schedules, obtain weather automatically and display data age on a mobile client. Validate container builds, secure access and measure response times first. Versioned retraining should require drift checks, a fresh temporal holdout and rollback capability before replacing the active model.

# 16. Conclusion

## 16.1 Outcome

The project delivers a reproducible comparison of schedule information and schedule plus weather for a defined departure decision. It connects official historical files to fitted pipelines and a working browser demonstration. LightGBM won both validation comparisons. The March weather model raised F1 by about 0.0081 and reduced false alerts, with a measurable loss of recall. The later cohort shows the same change in alert behaviour and weaker ranking than March.

The practical result is a choice between error patterns. The added measurements have predictive value in these comparisons, but many alerts remain incorrect. The replay at exactly 15 minutes illustrates why a predicted status must be interpreted as a model decision. Verified publication times, wider evaluation and an explicit cost policy remain necessary before operational use.

# 17. References

## 17.1 Data and research

[1] U.S. Bureau of Transportation Statistics, [Airline On-Time Statistics and Delay Causes](https://www.transtats.bts.gov/ot_delay/), 2024 reporting-carrier files from [PREZIP](https://transtats.bts.gov/PREZIP/).

[2] NOAA NCEI, [Global Hourly — Integrated Surface Database](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database), [format specification](https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf), 2024 station files.

[3] J. J. Rebollo and H. Balakrishnan, [Characterization and prediction of air traffic delays](https://dspace.mit.edu/entities/publication/22abdfa1-acdc-428b-beec-36f0643099e4), Transportation Research Part C, 2014.

[4] L. Belcastro, F. Marozzo, D. Talia and P. Trunfio, [Using Scalable Data Mining for Predicting Flight Delays](https://doi.org/10.1145/2888402), ACM Trans. Intell. Syst. Technol., vol. 8, no. 1, art. 5, pp. 1–20, 2016.

## 17.2 Technical documentation and primary project records

[5] Scikit-learn developers, [Average precision score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).

[6] LightGBM developers, [Parameters tuning and leaf-wise growth](https://lightgbm.readthedocs.io/en/v3.3.2/Parameters-Tuning.html).

[7] Streamlit, [App testing](https://docs.streamlit.io/develop/concepts/app-testing).

[8] Imbalanced-learn developers, [SMOTENC](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTENC.html).

[9] Pandas developers, [merge_asof](https://pandas.pydata.org/docs/reference/api/pandas.merge_asof.html).

[10] XGBoost developers, [Python API](https://xgboost.readthedocs.io/en/stable/python/python_api.html).

[11] Project evidence, docs/TRAINING_PROTOCOL_V2.md, docs/DATASET_INTEGRITY.md, docs/DEPLOYMENT.md, both source_manifest.json files, corrected experiment FINAL_REPORT.md, frozen_selection.json, model_comparison.csv and individual test score files.

[12] Project evidence, external-q2-2024-frozen-v2-final/REPORT.md, corrected-v2-threshold-calibration-20261113-final/REPORT.md and verification/final-github-20261113/pytest.xml. Local records identify their own runs. The older root narrative and submission-output archive are historical context.

# 18. Appendix

## 18.1 Project layout

The working root contains app/app.py. The outer workspace also contains two Python environments, editor settings and submission-output with an older packaged copy. PROJECT_TREE.txt lists project files excluding generated documentation, hidden work directories and caches. SOURCE_INDEX.txt lists Python definitions with line numbers. The structure below summarizes the primary directories.

```text
app/
data/
data/processed/
data/raw/
data/real/
data/real/processed/
data/real/q2_2024/
data/real/raw/
docs/
models/
reports/
reports/audit/
reports/research/
reports/research/corrected-v2-threshold-calibration-20261113/
reports/research/corrected-v2-threshold-calibration-20261113-final/
reports/results/
reports/results/archive/
reports/results/audit/
reports/results/experiments/
reports/results/external-q2-2024-frozen-v2/
reports/results/external-q2-2024-frozen-v2-final/
reports/results/final/
reports/results/real/
scripts/
src/
src/data_processing/
src/evaluation/
src/feature_engineering/
src/models/
src/prediction/
src/real_data/
src/training/
src/weather/
tests/
verification/
verification/final-github-20261113/
verification/final-github-20261113/fault-fixtures/
verification/final-github-20261113/pytest-temp/
verification/task6-20261113/
verification/task6-20261113/fault-fixtures/
verification/task6-20261113/pytest-temp/
```

## 18.2 Installation and execution

From the inner project directory use Python 3.13 and a separate environment. If working from a Git clone, hydrate large files with git lfs install and git lfs pull first. A remote download is Not Verified. Preserve the original artifact paths and manifests. No API key is required for the local demo.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pip check
python -m streamlit run app/app.py
```

Open http://localhost:8501. The default model and manifest reside under reports/results/experiments/full-training-frozen-v2-20261106-run02. Keep the corresponding selected files, checksums, selection JSON, metrics and predictions together. Preserve models/ and reports/results/real for legacy paths. A pointer-sized joblib, hash mismatch or missing dependency requires restoration of matching original bytes or pinned packages. Never disable integrity checks to bypass a failure.

## 18.3 Research reproduction

Use a disposable research copy for acquisition and fitting. The existing joined Q1 CSV and source manifest belong in data/real/processed. Q2 resides under data/real/q2_2024. When rebuilding from scratch, python -B -m src.real_data.acquire collects Q1 source archives and writes processed data. Do not run acquisition over preserved evidence. The first command below creates a fresh experiment. It does not activate it. Use previously unused output names for subsequent analyses.

```powershell
python -B -m src.real_data.protocol_v2
$experiment = 'reports/results/experiments/full-training-frozen-v2-20261106-run02'
python -B -m src.real_data.quality_gate --experiment-dir $experiment
python -B -m src.real_data.later_period --evaluate-data data/real/q2_2024 --out-dir reports/results/review-q2
python -B -m src.evaluation.threshold_calibration --out-dir reports/research/review-calibration
python -B -m pytest tests -q -p no:cacheprovider
```

For a fresh run point the gate at its new directory. Set FLIGHT_EXPERIMENT_DIR for the artifact-specific tests. To reproduce Chapter 10 from the preserved checkout, run the following Python from the root.

```python
import pandas as pd
from src.prediction.model_sources import CORRECTED_MODEL, CORRECTED_MANIFEST
from src.prediction.predict import FlightDelayPredictor
model = FlightDelayPredictor(str(CORRECTED_MODEL), str(CORRECTED_MANIFEST))
df = pd.read_csv("data/real/processed/flights_with_weather.csv")
case = df.loc[df.flight_id == "BTS-000211446"].iloc[0].to_dict()
print(model.predict_single(case)["delay_probability"])
# Recorded output 0.1404
```

Optional container commands are docker build -t flight-delay . and docker run --rm -p 8501:8501 flight-delay. Container behaviour remains Not Verified. If the local port is occupied use --server.port 8502 for Streamlit and adjust the browser URL.

## 18.4 Interfaces

Table 18.1. HTTP and in-process interfaces

|Method|Address or call|Input|Response|
|---|---|---|---|
|GET|localhost:8501/|Browser|Streamlit client|
|GET|localhost:8501/_stcore/health|None|ok on healthy host|
|GET|transtats.bts.gov/PREZIP/|Monthly reporting filename|ZIP archive|
|GET|www.ncei.noaa.gov/pub/data/noaa/isd-history.csv|None|Station catalogue|
|GET|www.ncei.noaa.gov/data/global-hourly/access/{year}/{station}.csv|Year and station|Observations|
|Python|predict_single|Case mapping|Class and scores|
|Python|simulate_weather|Baseline and changes|Scenario comparison|

## 18.5 Glossary

BTS means Bureau of Transportation Statistics. NOAA means National Oceanic and Atmospheric Administration. ISD means Integrated Surface Database. UTC is Coordinated Universal Time. SMOTENC means Synthetic Minority Over-sampling Technique for Nominal and Continuous features. ROC means receiver operating characteristic. AUC means area under the curve. AP means average precision. A frozen pipeline preserves its fitted transformations and estimator. A cutoff is either a time limit for observations or a score threshold for classification, depending on context.
