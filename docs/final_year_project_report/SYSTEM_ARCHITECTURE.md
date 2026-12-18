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
