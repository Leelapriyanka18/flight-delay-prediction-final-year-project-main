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
