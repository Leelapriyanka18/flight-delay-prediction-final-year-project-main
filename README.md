# Flight Delay Prediction Using Machine Learning and Weather Data

A final-year research project comparing departure-delay prediction from flight information alone with prediction enhanced by historical airport weather. The Streamlit application uses a verified, frozen LightGBM model; research results are historical evaluations, not operational guarantees.

[Complete project report](docs/final_year_project_report/COMPLETE_PROJECT_REPORT.md) | [PDF](docs/final_year_project_report/COMPLETE_PROJECT_REPORT.pdf)

## Features and architecture

- Official BTS flight records and NOAA Global Hourly observations, quality filtering, unit conversion and point-in-time matching.
- Flight-only (13 features) and flight-plus-weather (17 features) pipelines.
- Logistic Regression, Random Forest, XGBoost, LightGBM and Stacking Ensemble comparisons.
- Five Streamlit pages: prediction, weather simulator, system comparison, methodology and project information.
- Artifact hash verification, saved decision thresholds, explicit legacy selection and clear loading errors.
- Independent April-June evaluation, threshold research, calibration diagrams and automated deployment checks.

```text
BTS flights + NOAA observations
             |
required-field cleaning + weather matched before prediction time
             |
chronological partitions + corrected v2 protocol
             |
frozen preprocessing/model + metadata + hashes + saved predictions
             |                         |
Streamlit prediction/simulator     verified evaluation reports
```

## Data and research scope

Sources: [BTS On-Time Performance](https://transtats.bts.gov/PREZIP/) and [NOAA NCEI Global Hourly](https://www.ncei.noaa.gov/data/global-hourly/access/2024/).
Supported origin airports are **ATL, DFW, JFK, LAX, ORD and SFO**. Manual predictions accept destinations and airlines covered by the fitted encoder. Batch external evaluation records unseen categories and applies the frozen encoder's unknown-category policy.

The original study covers January-March 2024: 313,584 complete matched flights. Training, validation and final test are chronological, with complete-date purging at boundaries in corrected protocol v2. The March 18-31 final test contains **51,468 flights**. Labels are delayed when departure delay is at least 15 minutes. Prediction time is 60 minutes before scheduled departure; weather must be at or before that cutoff and at most six hours old. Historical observation timestamps do not prove actual publication-time availability. The protocol assumes labels become available 24 hours after scheduled departure; this assumption is not an observed reporting timestamp.

See [training protocol v2](docs/TRAINING_PROTOCOL_V2.md) and the [selected experiment report](reports/results/experiments/full-training-frozen-v2-20261106-run02/FINAL_REPORT.md) for exact partitions, embargoes, preprocessing and selection evidence. Candidate search and fitting use eligible training data; model family and thresholds are selected on validation and frozen before test evaluation. The exported selected state is not refitted.

## Corrected existing-versus-proposed comparison

The existing configuration uses flight features; the proposed configuration adds temperature (degrees C), relative humidity (%), wind speed (km/h) and visibility (km). Precipitation, pressure and weather labels are contextual or rule-based warning inputs, not predictors of the current real model.

Both selected models are **LightGBM**, from experiment `full-training-frozen-v2-20261106-run02`. The table below contains rounded **final March test** results from its saved selected-model records, not training or validation scores.

| Metric | Flight-only | Flight + weather |
|---|---:|---:|
| Accuracy | 0.6283 | 0.6550 |
| Precision | 0.3222 | 0.3390 |
| Recall | 0.6313 | 0.6057 |
| Specificity | 0.6275 | 0.6688 |
| F1 | 0.4267 | 0.4347 |
| ROC-AUC | 0.6784 | 0.6853 |
| PR-AUC | 0.3710 | 0.3782 |
| Brier score | 0.1588 | 0.1581 |
| Saved threshold | 0.20 | 0.23 |

Weather improves accuracy, precision, specificity, F1 and ranking metrics, while recall falls. At the weather threshold, TN=26,880, FP=13,313, FN=4,446 and TP=6,829. Many alerts are false positives; probabilities are uncalibrated scores, not guaranteed confidence.

The application defaults to `reports/results/experiments/full-training-frozen-v2-20261106-run02/flight_plus_weather_lightgbm.joblib`, reads its saved threshold from verified metadata and displays algorithm, protocol/configuration and threshold. Historical XGBoost (`models/real_flight_weather.joblib`, threshold 0.21) and the synthetic demonstration remain explicit alternatives. Loading failure never silently selects either alternative. The comparison page builds confusion matrices, ROC and precision-recall curves from the same verified run's test predictions.

## Independent evaluation and threshold research

[April-June frozen-model evaluation](reports/results/external-q2-2024-frozen-v2-final/REPORT.md) uses 347,036 matched flights, 99.9338% weather coverage and unchanged thresholds. No model, encoder or calibrator was fitted on these flights.

| Q2 test metric | Flight-only | Flight + weather |
|---|---:|---:|
| Accuracy | 0.6078 | 0.6430 |
| Precision | 0.3465 | 0.3726 |
| Recall | 0.5839 | 0.5575 |
| F1 | 0.4349 | 0.4466 |
| ROC-AUC | 0.6375 | 0.6552 |
| Brier score | 0.1862 | 0.1829 |

Temporal generalization is mixed: F1 rises slightly relative to March, while recall and ROC-AUC fall and Brier score worsens. Monthly/airport tables, category coverage, distribution shift and source hashes are in the linked report.

[Threshold and calibration research](reports/research/corrected-v2-threshold-calibration-20261113-final/REPORT.md) reproduces validation-F1 thresholds, specifies alternate operating points on validation before evaluating test, and compares reliability diagrams. Exploratory sigmoid/isotonic calibration does not improve the weather model's validation-check or test Brier score. Calibration subsets come from validation already used for model selection, limiting independence. Production thresholds and scores remain unchanged.

![Independent evaluation comparison](reports/results/external-q2-2024-frozen-v2-final/march_vs_external.png)

This is a saved research chart, not a Streamlit screenshot. No new browser screenshots were captured during this review.

## Installation and model availability

Use Python 3.13; the current verified host uses 3.13.9. Direct dependencies are pinned. Model deserialization requires compatible dependencies and trusted artifacts.

```sh
git lfs install
git clone https://github.com/Leelapriyanka18/flight-delay-prediction-final-year-project-main.git
cd flight-delay-prediction-final-year-project-main
git lfs pull
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux/macOS, then:

```sh
python -m pip install -r requirements-dev.txt
python -m pip check
python -m streamlit run app/app.py
```

Open http://localhost:8501. A real checkout must supply the required model files as hydrated Git LFS objects, not pointer text. This project was supplied without Git history. With explicit authorization a new local `main` repository has been initialized; GitHub creation and upload await authentication. The repository owner must publish the LFS objects (and check storage/bandwidth quota) for clone instructions to work. The local artifacts are present and verified; **remote availability has not been verified**.

The application requires the two selected LightGBM artifacts, experiment manifest, frozen selection, metrics, checksum list and selected test predictions in the experiment directory above; preserve historical `models/` and `reports/results/real/` for legacy functionality. Dockerfile lists the corrected comparison inputs explicitly. Do not regenerate selected models to substitute for missing frozen bytes. Obtain their original bytes from the existing repository/artifact owner and verify against the saved manifests.

Large fitted models use Git LFS via `.gitattributes`; the corrected weather Random Forest candidate alone is approximately 325 MB. Raw/processed data CSVs and source ZIPs also use LFS. Full research candidates are retained for reproducibility. An external immutable artifact release is an alternative if LFS quota is insufficient, but no release URL or upload is claimed here. `.gitignore` excludes environments, caches, local secrets and disposable test directories without removing saved experiments.

## Reproduce evaluation and run tests

Run commands from the project root. Acquisition requires network access and substantial disk space; evaluation output directories must be new. These research commands do not retrain selected models.

```sh
python -B -m pytest -q
python -B -m src.real_data.quality_gate --experiment-dir reports/results/experiments/full-training-frozen-v2-20261106-run02
python -B -m src.evaluation.threshold_calibration --out-dir reports/research/new-threshold-analysis
python -B -m src.real_data.later_period --out-dir reports/results/new-q2-evaluation
python -B scripts/verify_project.py --out-dir verification/new-run
```

The later-period command acquires official Q2 inputs or reuses valid local inputs. To evaluate an already processed cohort, add `--evaluate-data data/real/q2_2024`. Original Q1 acquisition is `python -B -m src.real_data.acquire`; avoid overwriting preserved research inputs. See module help and manifests before running acquisition.

The [completed deployment verification](verification/task6-20261113/REPORT.md) records **274 passing tests**, all five AppTest pages, both labels, real artifact failure cases, exact dependencies, ten model integrity checks and live HTTP/health checks on port 8501. Its 270 protected data/model/research files remained unchanged. Current final-review verification is recorded separately under `verification/`.

```sh
docker build -t flight-delay .
docker run --rm -p 8501:8501 flight-delay
```

Health endpoint: `http://localhost:8501/_stcore/health`. Docker includes OpenMP support, pinned application dependencies, legacy models and corrected inference/comparison artifacts. Docker is unavailable on the review host: image build, container startup, health and Linux dependency compatibility remain **unverified**, despite passing static context checks. See [deployment guide](docs/DEPLOYMENT.md).

## Project structure

```text
app/                    Streamlit interface
src/prediction/         verified loading, validation, inference, simulator
src/real_data/          acquisition, protocol, integrity and external evaluation
src/evaluation/         comparison and threshold/calibration analysis
models/                 historical and demonstration artifacts
reports/results/        immutable experiment and external-evaluation evidence
reports/research/       separate threshold/calibration research
data/                   official sources, processed cohorts and metadata
tests/                  automated prediction, evaluation and application tests
scripts/                repeatable final verification
verification/           execution reports and commands
docs/                   methodology and deployment documentation
```

## Academic deliverables and limitations

Root academic documents contain archived project narrative and are marked accordingly; use this README, the corrected experiment report and final Q2/calibration reports for current conclusions. Historical XGBoost experiments and superseded research reports remain preserved and separately labeled; their metrics must not be mixed with v2.

This is an academic decision-support demonstration covering six origins and two quarters of 2024. Complete-case weather selection, assumed label availability, seasonal/category shift, class imbalance and repeated flights by date/airport limit inference. The weather simulator evaluates hypothetical predictor inputs, does not forecast weather, and keeps rule-based explanations separate from ML output. Future work includes genuinely independent calibration data, broader temporal/geographic evaluation, cost-based threshold selection on development data, publication-time weather provenance and monitored deployment. No operational readiness or causal weather effect is claimed.
