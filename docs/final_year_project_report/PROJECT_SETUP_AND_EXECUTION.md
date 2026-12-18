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
