"""Read-only presentation of one verified frozen-v2 experiment."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from src.prediction.model_sources import CORRECTED_EXPERIMENT
from src.real_data.train import _metrics

METRICS = ['accuracy', 'precision', 'recall', 'specificity', 'f1', 'roc_auc', 'pr_auc', 'brier_score']


class ResultsError(ValueError):
    """Missing or inconsistent saved evaluation evidence."""


def load_comparison(directory=CORRECTED_EXPERIMENT):
    """Verify saved hashes, selection, cohort and metrics without fitting or writes."""
    directory = Path(directory)
    try:
        hashes = dict(line.split('  ', 1)[::-1] for line in
                      (directory / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines() if line)

        def verified(name):
            path = directory / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != hashes.get(name):
                raise ResultsError(f'Saved evidence integrity mismatch: {name}')
            return path

        manifest = json.loads(verified('experiment_manifest.json').read_text(encoding='utf-8'))
        if manifest['protocol_version'] != 'full-training-frozen-v2':
            raise ResultsError('Expected corrected frozen-v2 experiment')
        selection = json.loads(verified('frozen_selection.json').read_text(encoding='utf-8'))
        if selection != manifest['selected_models']:
            raise ResultsError('Frozen selection differs from experiment manifest')
        comparison = pd.read_csv(verified('model_comparison.csv'))
        records, plots, paired = [], {}, None
        for system in ('flight_only', 'flight_plus_weather'):
            winner = selection[system]
            stem = system + '_' + winner['model_family'].lower().replace(' ', '_')
            artifact_path = verified(stem + '.joblib')
            if hashlib.sha256(artifact_path.read_bytes()).hexdigest() != manifest['artifact_sha256'][artifact_path.name]:
                raise ResultsError('Artifact differs from experiment manifest')
            artifact = joblib.load(artifact_path)
            payload = artifact['pipeline_payload']
            if (hashlib.sha256(payload).hexdigest() != winner['fitted_model_identity']
                    or artifact['fitted_model_identity'] != winner['fitted_model_identity']
                    or artifact['experiment_id'] != manifest['experiment_id']
                    or artifact['protocol_version'] != manifest['protocol_version']
                    or artifact['system'] != system or artifact['model_name'] != winner['model_family']
                    or artifact['threshold'] != winner['threshold']):
                raise ResultsError('Selected artifact metadata mismatch')
            saved = pd.read_csv(verified(stem + '_test_predictions.csv'))
            cohort = manifest['test']
            ids_hash = hashlib.sha256(('\n'.join(saved.flight_id.astype(str)) + '\n').encode()).hexdigest()
            if (len(saved) != cohort['rows'] or saved.flight_id.duplicated().any()
                    or ids_hash != cohort['ordered_flight_ids_sha256']
                    or not saved.is_delayed.isin([0, 1]).all()
                    or not saved.delay_probability.between(0, 1).all()):
                raise ResultsError('Test prediction cohort or probability mismatch')
            if paired is not None and not saved[['flight_id', 'is_delayed']].equals(paired):
                raise ResultsError('Selected models do not share the same test cohort')
            paired = saved[['flight_id', 'is_delayed']]
            pred = (saved.delay_probability >= artifact['threshold']).astype(int)
            if not np.array_equal(pred, saved.prediction):
                raise ResultsError('Saved classification differs from frozen threshold')
            rows = comparison[(comparison.system == system) & (comparison.model == winner['model_family'])]
            if len(rows) != 1 or not bool(rows.iloc[0]['selected']):
                raise ResultsError('Selected comparison row missing or ambiguous')
            row = rows.iloc[0]
            metrics = _metrics(saved.is_delayed, saved.delay_probability, artifact['threshold'])
            for name, value in metrics.items():
                if not (np.isclose(value, row[name], atol=1e-10, rtol=0)
                        and np.isclose(value, artifact['test_metrics'][name], atol=1e-10, rtol=0)):
                    raise ResultsError(f'Test metric mismatch: {system}/{name}')
            for name, value in [('threshold', artifact['threshold']),
                                ('validation_f1', artifact['validation_metrics']['f1']),
                                ('validation_brier_score', artifact['validation_metrics']['brier_score'])]:
                if not np.isclose(row[name], value, atol=1e-12, rtol=0):
                    raise ResultsError(f'Selection metric mismatch: {name}')
            records.append({'model': winner['model_family'], 'system': system, 'split': 'test',
                            **metrics, 'threshold': artifact['threshold'],
                            'validation_f1': row.validation_f1,
                            'validation_brier_score': row.validation_brier_score})
            fpr, tpr, _ = roc_curve(saved.is_delayed, saved.delay_probability)
            precision, recall, _ = precision_recall_curve(saved.is_delayed, saved.delay_probability)
            plots[system] = {'confusion_matrix': confusion_matrix(saved.is_delayed, pred, labels=[0, 1]),
                             'roc': (fpr, tpr), 'pr': (recall, precision)}
        return {'manifest': manifest, 'metrics': pd.DataFrame(records), 'plots': plots}
    except ResultsError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ResultsError(f'Corrected comparison evidence unavailable or invalid: {exc}') from exc


def comparison_figures(results):
    """Build figures in memory solely from the verified test records."""
    from matplotlib.figure import Figure
    from sklearn.metrics import ConfusionMatrixDisplay
    matrix = Figure(figsize=(10, 4), layout='constrained')
    axes = matrix.subplots(1, 2)
    roc = Figure(figsize=(6, 4), layout='constrained')
    roc_ax = roc.subplots()
    pr = Figure(figsize=(6, 4), layout='constrained')
    pr_ax = pr.subplots()
    for ax, (system, data) in zip(axes, results['plots'].items()):
        row = results['metrics'].set_index('system').loc[system]
        label = f"{system}: {row['model']}"
        ConfusionMatrixDisplay(data['confusion_matrix'], display_labels=['On time', 'Delayed']).plot(ax=ax, colorbar=False)
        ax.set_title(f"{label}\nTest threshold {row['threshold']:.2f}")
        roc_ax.plot(*data['roc'], label=label)
        pr_ax.plot(*data['pr'], label=label)
    roc_ax.plot([0, 1], [0, 1], '--', color='grey')
    roc_ax.set(xlabel='False positive rate', ylabel='True positive rate', title='Test ROC curves')
    pr_ax.set(xlabel='Recall', ylabel='Precision', title='Test precision-recall curves')
    for ax in (roc_ax, pr_ax):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend()
    return matrix, roc, pr
