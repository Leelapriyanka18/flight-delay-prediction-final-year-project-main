"""Generate the final audit report from completed experiment evidence."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

directory = Path(__file__).resolve().parent
manifest = json.loads((directory / 'experiment_manifest.json').read_text())
preservation = json.loads((directory / 'historical_preservation.json').read_text())
with (directory / 'model_comparison.csv').open(newline='') as stream:
    rows = list(csv.DictReader(stream))

for name in ['protocol_v2_tests.xml', 'protocol_v2_regression_tests.xml']:
    destination = directory / name
    if destination.exists():
        raise FileExistsError(destination)
    shutil.copyfile(Path('reports') / name, destination)

lines = ['# Corrected training protocol: final report', '',
    f"Experiment: `{manifest['experiment_id']}`.", '',
    '## 1. Files modified', '',
    '- `src/real_data/protocol_v2.py`: fail-closed temporal checks, complete estimator parameters, automatic source snapshots and historical inventories.',
    '- `src/real_data/verify_protocol_v2.py`: independently verify the historical inventory.',
    '- `tests/test_protocol_v2.py`: missing-time and inventory coverage tests; actual weather-column coverage for every model family.',
    '- `tests/test_protocol_v2_artifacts.py`: support an explicit experiment directory through `FLIGHT_EXPERIMENT_DIR`.',
    '- `reports/PROTOCOL_V2.md`: protocol, commands, evidence and limitations.',
    '- This versioned directory: ten artifacts, twenty prediction CSVs, model comparison, manifests, provenance, source snapshots, test evidence, hashes and this report.',
    '', 'Existing v2 support in the training entry point and predictor was reviewed and exercised. No frontend changes were made. This workspace has no Git metadata, so this is an edit inventory, not a Git diff.',
    '', '## 2. Training protocol', '',
    'All five families in both configurations use training-only randomized search (up to 20,000 deterministic sampled rows, two configurations, average-precision scoring, seed 42, no search refit). Clone the winning settings, fit on every eligible training row, serialize and reload that exact fitted state, predict validation, and choose the validation-F1 threshold. No fitting follows threshold selection. Model-family selection uses validation F1, then lower validation Brier score, then family name. Both winners were persisted before any test predictions or metrics.',
    '', 'Thresholds retain the historical 0.10–0.90 grid. Classification uses probability >= threshold; ties favor the threshold closest to 0.50, then the larger threshold. All ten exact fitted payloads were exported. Fitted-state identity is SHA-256 of the immutable joblib pipeline payload, distinct from the enclosing artifact hash.',
    '', '## 3. Temporal validation', '',
    '**Actual label reporting timestamps are unavailable.** Availability is explicitly assumed at scheduled departure +24 hours, equivalent to prediction timestamp +25 hours. This is not an observed timestamp or a verified latency bound. Temporal conclusions are conditional on this policy.', '',
    'The nominal historical chronological split and entire cohort are retained. Whole local flight dates are purged from fit-side partitions until maximum assumed label availability is strictly earlier than the minimum evaluation prediction timestamp. This applies to train/validation, validation/test, search CV and stacking folds. Equal timestamps and flight dates cannot cross fit/evaluation boundaries. Missing temporal fields fail closed.', '',
    '| Partition | Start flight date | End flight date | Eligible rows |',
    '|---|---|---|---:|']
for role in ['training', 'validation', 'test']:
    p = manifest[role]
    lines.append(f"| {role} | {p['start_date']} | {p['end_date']} | {p['rows']:,} |")
lines += ['', f"Training exclusions: {manifest['excluded_training_rows']:,} rows on {', '.join(manifest['excluded_training_dates'])}. Validation exclusions: {manifest['excluded_validation_rows']:,} rows on {', '.join(manifest['excluded_validation_dates'])}. All excluded IDs remain recorded in partition_membership.csv; test membership is unchanged.",
    '', '## 4. Tests', '',
    'The initial protocol/integrity run passed 51 tests. After the added checks and weather-column coverage, the focused suite and regression suite produced the evidence below. Counts overlap the initial run and should not be summed with it.', '',
    '| Saved suite | Tests | Failures | Errors | Skipped |', '|---|---:|---:|---:|---:|']
for name in ['protocol_v2_tests.xml', 'protocol_v2_regression_tests.xml', 'artifact_tests.xml']:
    suites = ET.parse(directory / name).getroot().findall('testsuite')
    totals = [sum(int(s.get(field, 0)) for s in suites) for field in ['tests', 'failures', 'errors', 'skipped']]
    lines.append('| ' + name + ' | ' + ' | '.join(map(str, totals)) + ' |')
lines += ['', 'Coverage includes full-training fit before validation prediction; no later refit; frozen fitted identity; exact export/reload probabilities; threshold equality and ties; test-score reversal cannot alter selection; embargo, date and timestamp isolation; all five real estimator families; both feature configurations; missing-time rejection; source snapshots; selected-artifact inference; and historical preservation. The optimized, read-only quality gate reproduced all ten artifacts, saved probabilities and metrics, checked raw-source/dataset hashes, and verified validation-only selection.',
    '', 'The first test invocation used an environment missing joblib; another used an inaccessible default temporary directory. Successful runs used the populated .venv environment and workspace-local temporary directories. These setup failures are not counted as passing tests.',
    '', '## 5–7. Model comparison, thresholds and new test metrics', '',
    'All family winners below were selected using validation evidence only. The test set was previously inspected historically and is not independent external validation.', '',
    '| Features | Family | Selected | Threshold | Validation F1 | Test accuracy | Test precision | Test recall | Test F1 | ROC AUC | PR AUC | Brier |',
    '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:
    values = [r['system'], r['model'], r['selected']]
    for field in ['threshold', 'validation_f1', 'accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc', 'brier_score']:
        values.append(f"{float(r[field]):.6f}")
    lines.append('| ' + ' | '.join(values) + ' |')
lines += ['', 'The weather-selected model has higher observed test F1 here. This run does not establish a statistically significant improvement, a causal weather benefit, or improvement over the historical methodology: the embargo also changes eligible training/validation records. No test-score-based model selection was performed.',
    '', '## 8. Artifact hashes', '', f"Dataset SHA-256: `{manifest['dataset_sha256']}`.", '',
    '| Model artifact | SHA-256 |', '|---|---|']
for name, digest in manifest['artifact_sha256'].items():
    lines.append(f'| {name} | `{digest}` |')
lines += ['', 'Selected fitted-payload identities:', '']
for system, selection in manifest['selected_models'].items():
    lines.append(f"- {system}: `{selection['fitted_model_identity']}`.")
lines += ['', 'Each artifact contains experiment/protocol IDs, family/configuration, dates and row counts, training/validation provenance, selected threshold and optimization metric, tuned and complete pipeline parameters, dataset hash, fitted identity, search-fold provenance and the declared availability policy. SHA256SUMS.txt covers the generated experiment files.',
    '', '## 9. Historical preservation', '',
    f"All {preservation['files_verified']} inventoried historical files have identical before/after SHA-256 values. The acceptance verifier independently checked the current files against both inventories. Coverage includes all files under models/, reports/results/real/ and reports/results/final/, including historical models, manifests, test predictions, metrics and the unmodified dataset integrity contract. The dataset and raw source hashes were also verified. Neither historical outputs nor the earlier incomplete experiment directory were overwritten.",
    '', '## 10. Remaining limitations', '',
    '- Label availability is an explicit assumption; observed reporting latency is still required for operational temporal validation.',
    '- The Q1 2024 six-origin cohort and historically inspected test set limit generalization; later-time independent evaluation is needed.',
    '- Search remains limited to 20,000 training rows and two sampled configurations per family; probabilities are not claimed calibrated.',
    '- Existing fold-local SMOTENC was retained. Test fixtures were never added to the real cohort or source data.',
    '- The run gives no within-fit progress or recoverable per-candidate checkpoints; completed candidates are held until final export. This caused poor observability during the long Random Forest fit. Machine memory pressure and paging were observed.',
    '- Passing protocol and artifact tests does not establish production readiness. The application continues to use its historical default artifact; explicit deployment was not performed.', '']
with (directory / 'FINAL_REPORT.md').open('x', encoding='utf-8', newline='\n') as stream:
    stream.write('\n'.join(lines))
with (directory / 'SHA256SUMS.txt').open('x', encoding='utf-8', newline='\n') as stream:
    for path in sorted(directory.rglob('*')):
        if path.is_file() and path.name != 'SHA256SUMS.txt':
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            stream.write(f'{digest}  {path.relative_to(directory).as_posix()}\n')
print(directory / 'FINAL_REPORT.md')
