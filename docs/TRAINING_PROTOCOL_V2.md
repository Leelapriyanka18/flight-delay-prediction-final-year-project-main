# Frozen-model training protocol v2

Run from the project root:

```powershell
python -B -m src.real_data.train
```

This creates a new timestamped directory beneath `reports/results/experiments`.
An explicit `--out-dir` must not already exist. Individual model output paths
are disabled. Historical artifacts, metrics, manifests, predictions and the
dataset-integrity contract are never replaced. The app now defaults to the verified corrected weather LightGBM artifact from
`full-training-frozen-v2-20261106-run02`. Historical XGBoost remains an explicit
legacy option. Training never changes this application selection automatically.

For each of two feature configurations and five model families:

1. Search two parameter configurations on up to 20,000 deterministic training
   samples using average precision and two purged expanding temporal folds.
2. Clone the winning configuration and fit every eligible training row once.
3. Serialize the fitted pipeline into immutable bytes and reload that snapshot.
4. Generate validation probabilities from the snapshot; maximize validation F1
   over the existing threshold grid with the existing tie policy.
5. Select the family by validation F1, then validation Brier, then family name.
6. Persist selection before computing any test predictions or test scores.
7. Evaluate the frozen snapshots, export all ten, and check exact validation
   probabilities after reload. No post-selection fitting is allowed.

Artifacts contain an immutable `pipeline_payload`, its SHA-256 fitted identity,
model and feature configuration, threshold and objective, hyperparameters,
experiment/protocol identifiers, dataset hash, fit/validation dates and counts,
ordered flight-ID digests, temporal policy, search-fold provenance and metrics.
Use `src.real_data.protocol_v2.load_frozen` to hydrate a pipeline. The backend
`FlightDelayPredictor` also understands this artifact format. Only trusted-local
joblib files should be loaded. A model payload digest is an integrity check,
not a signature or protection against an attacker replacing both bytes and hash.

## Conditional temporal policy

Actual label publication/ingestion timestamps are absent. The research policy
ASSUMES availability 24 hours after scheduled departure, equivalently 25 hours
after the prediction timestamp. These are calculated assumptions, never claimed
to be observed reporting timestamps. An operational availability claim cannot
be established from this dataset.

At every main split, search fold and stacking fold, keep complete local flight
dates only when their maximum assumed label availability is strictly earlier
than the first evaluation prediction. Fit and evaluation dates are disjoint,
prediction timestamps strictly ordered, and equal timestamps cannot cross a
boundary. Search samples preserve chronology. Stacking uses two expanding
complete-date partitions at approximately 60% and 80% of available dates.

The nominal historical cohort and date splits remain unchanged. Effective fit
and validation selection sets exclude embargoed dates; the test partition stays
unchanged. Exclusions and full cohort membership are recorded explicitly.

The initial Q1 run retains January 1–March 1 for fitting (204,776 rows), March
4–15 for validation (43,407), and March 18–31 for test (51,468). March 2–3 and
March 16–17 are excluded from the preceding fit/selection sets. They remain
in the dataset and partition-membership evidence.

## Read-only verification

```powershell
python -B -m src.real_data.quality_gate --experiment-dir <new-experiment-directory>
```

The gate verifies dataset identity, artifact hashes, payload identity, partition
provenance and embargo, all ten reloaded probability sets and metrics, and
validation-based family selection. It prints results without rewriting files.
It does not acquire data, train, start a server, or change the frontend.

The retained March test has already been inspected during earlier development.
It supports historical comparison, not an untouched independent validation.
Probabilities remain uncalibrated. No operational cost model, deployment,
real-time label publication evidence or new seasonal coverage is established.
