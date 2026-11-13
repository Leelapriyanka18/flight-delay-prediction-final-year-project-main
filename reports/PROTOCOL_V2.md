# Frozen estimator protocol

Run from the project directory with `python -m src.real_data.protocol_v2`.
The default destination is a unique experiment directory; existing destinations
are rejected. The legacy training entry point delegates to this protocol.

For each of five model families and both feature configurations, randomized
search uses at most 20,000 deterministically sampled training records, two
configurations, and expanding chronological folds scored by average precision.
Search does not refit. The winning configuration is cloned and fitted on every
eligible training record. Its serialized state is reloaded and used to predict
validation probabilities. Validation F1 selects the threshold on the historical
0.10–0.90 grid; ties prefer proximity to 0.50, then the larger threshold.
Classification uses probability greater than or equal to the threshold.

The model family is selected by validation F1, then lower validation Brier score,
then family name. Both configuration winners are persisted before generating
test probabilities or metrics. There is no training-plus-validation refit.
All ten fitted estimators, thresholds, predictions, and metrics are exported.
Export/reload must reproduce validation probabilities exactly. The fitted-state
identity hashes the immutable estimator payload; artifact byte hashes include
the surrounding metadata. Load these artifacts with `load_frozen`, or use the
existing `FlightDelayPredictor` interface.

## Temporal evidence and limitations

The source provides flight dates and a prediction timestamp derived as scheduled
departure minus one hour. It does not provide actual label reporting times.
The policy **assumes**, rather than observes, label availability at scheduled
departure plus 24 hours (prediction timestamp plus 25 hours). This duration is
not a verified upper bound on reporting latency. Results are conditional
historical evaluations, not proof of operational label availability.

The nominal historical chronological split is preserved. Whole local flight
dates are excluded from the fit side wherever the maximum assumed label
availability is not strictly earlier than the earliest evaluation prediction.
This applies to training/validation, validation/test, search CV, and stacking
out-of-time meta-features. No flight date or equal timestamp can occur on both
sides of a fit/evaluation boundary. Missing dates/timestamps fail closed.
Stacking base learners fit again on the complete training partition as part of
the candidate's initial fit, before any validation threshold is selected.

The cohort and test membership remain historical; purged records are recorded
with explicit exclusion roles. The test set has previously been inspected and
is not independent external validation. Existing fold-local SMOTENC is retained;
no generated fixture records are added to the real cohort. The original source
and dataset integrity checks remain in force. Fixed seeds preserve repeatability
within the recorded runtime; cross-version numerical identity is not promised.

## Evidence

Each run records dataset and source hashes, source snapshots, temporal policy,
partition IDs and hashes, search folds, model parameters, training/validation
dates and row counts, thresholds, validation metrics, and fitted identities.
Historical models and real/final result files are hashed before and after the
run. The dataset integrity contract is included without modification.

`python -m src.real_data.quality_gate --experiment-dir <directory>` performs
read-only acceptance checks, including source/dataset integrity, temporal
boundaries, all ten exports, probability/metric reproduction, validation-only
selection, and historical preservation. Set `FLIGHT_EXPERIMENT_DIR` to that
directory when running `tests/test_protocol_v2_artifacts.py`.

Passing tests does not establish production readiness or performance improvement.
Independent later-time evaluation and observed reporting latency remain needed.
