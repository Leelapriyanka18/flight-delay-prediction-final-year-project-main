"""Separate, reproducible research analysis of saved frozen-v2 probabilities.

No classifier fitting, source writes, application updates or test optimization.
Run: python -B -m src.evaluation.threshold_calibration --out-dir <new-directory>
"""
import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import matplotlib
from matplotlib.figure import Figure
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, confusion_matrix, f1_score, precision_score, recall_score

from src.prediction.model_sources import CORRECTED_EXPERIMENT


def metrics(y, probabilities, threshold):
    """Count-based metrics independently checked against sklearn in tests."""
    y, p = np.asarray(y), np.asarray(probabilities, dtype=float)
    if (y.ndim != 1 or p.shape != y.shape or not len(y) or not np.isin(y, [0, 1]).all()
            or not np.isfinite(p).all() or np.any((p < 0) | (p > 1))
            or not np.isfinite(threshold) or not 0 <= threshold <= 1):
        raise ValueError('Expected nonempty binary labels, finite probabilities and threshold in [0, 1]')
    pred = p >= threshold
    tn, fp = int(np.sum((y == 0) & ~pred)), int(np.sum((y == 0) & pred))
    fn, tp = int(np.sum((y == 1) & ~pred)), int(np.sum((y == 1) & pred))
    div = lambda a, b: a / b if b else 0.0
    return {'threshold': float(threshold), 'precision': div(tp, tp + fp), 'recall': div(tp, tp + fn),
            'f1': div(2 * tp, 2 * tp + fp + fn), 'specificity': div(tn, tn + fp),
            'false_positive_rate': div(fp, tn + fp), 'false_alert_fraction': div(fp, tp + fp),
            'true_negatives': tn, 'false_positives': fp, 'false_negatives': fn, 'true_positives': tp,
            'alerts': tp + fp, 'rows': len(y)}


def threshold_table(y, probabilities, thresholds):
    return pd.DataFrame([metrics(y, probabilities, t) for t in thresholds])


def choose_f1(table):
    # Match the original protocol exactly, including floating-point grid and tie policy.
    return max(table.to_dict('records'), key=lambda r: (r['f1'], -abs(r['threshold'] - .5), r['threshold']))['threshold']


def operating_thresholds(validation, saved_threshold):
    original_grid = np.unique(np.r_[np.arange(.10, .901, .01), .5])
    original = threshold_table(validation.is_delayed, validation.delay_probability, original_grid)
    optimum = choose_f1(original)
    if not np.isclose(optimum, saved_threshold, atol=1e-12, rtol=0):
        raise ValueError('Validation-F1 optimum does not reproduce saved threshold')
    full = threshold_table(validation.is_delayed, validation.delay_probability,
                           np.unique(np.r_[np.arange(0, 1.001, .01), saved_threshold]))
    # Research policies fixed before looking at test labels; no operational cost claim.
    beta2 = .25
    full['f0_5'] = ((1 + beta2) * full.precision * full.recall /
                    (beta2 * full.precision + full.recall).replace(0, np.nan)).fillna(0)
    precision_choice = full.sort_values(['f0_5', 'threshold'], ascending=[False, False]).iloc[0].threshold
    low_fpr = full[full.false_positive_rate <= .10]
    choices = {'saved_validation_f1': float(saved_threshold), 'validation_f0_5': float(precision_choice),
               'validation_f1_with_fpr_at_most_0_10': float(choose_f1(low_fpr))}
    return original, full, choices


def reliability(y, probabilities, bins=10):
    y, p = np.asarray(y), np.asarray(probabilities)
    # Reuse validation of arrays; threshold has no effect on calibration evaluation.
    metrics(y, p, .5)
    # Match sklearn's uniform calibration bins: boundary values enter the lower bin.
    indices = np.searchsorted(np.linspace(0, 1, bins + 1)[1:-1], p)
    records = []
    for i in range(bins):
        selected = indices == i
        n = int(selected.sum())
        records.append({'bin': i, 'lower': i / bins, 'upper': (i + 1) / bins, 'count': n,
                        'mean_probability': float(p[selected].mean()) if n else np.nan,
                        'observed_delay_rate': float(y[selected].mean()) if n else np.nan})
    table = pd.DataFrame(records)
    ece = float((table['count'] * (table.mean_probability - table.observed_delay_rate).abs()).sum() / len(y))
    brier = float(np.mean((p - y) ** 2))
    if not np.isclose(brier, brier_score_loss(y, p), atol=1e-14):
        raise ValueError('Independent Brier check failed')
    return {'rows': len(y), 'delayed': int(y.sum()), 'brier_score': brier, 'ece_10_uniform_bins': ece}, table


def calibration_partition(validation, membership):
    """Chronological 5-day fit / 5-day check, purging under v2's assumed latency."""
    joined = validation.merge(membership, on='flight_id', how='left', validate='one_to_one')
    if joined.role.isna().any() or not joined.role.eq('validation').all():
        raise ValueError('Calibration rows must belong to original validation partition')
    dates = sorted(joined.flight_date.unique())
    check_dates = dates[-5:]
    check = joined[joined.flight_date.isin(check_dates)].copy()
    cutoff = pd.to_datetime(check.prediction_timestamp_utc).min()
    maxima = joined.groupby('flight_date').assumed_label_available_utc.apply(lambda x: pd.to_datetime(x).max())
    eligible = [date for date in dates[:5] if maxima.loc[date] < cutoff]
    fit = joined[joined.flight_date.isin(eligible)].copy()
    if fit.empty or check.empty or fit.is_delayed.nunique() != 2 or check.is_delayed.nunique() != 2:
        raise ValueError('Insufficient chronological calibration fit/check data')
    if set(fit.flight_id) & set(check.flight_id):
        raise ValueError('Calibration fit/check overlap')
    return fit, check


def logit(probabilities):
    p = np.clip(np.asarray(probabilities), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrators(fit):
    sigmoid = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000, random_state=42)
    sigmoid.fit(logit(fit.delay_probability), fit.is_delayed)
    isotonic = IsotonicRegression(out_of_bounds='clip').fit(fit.delay_probability, fit.is_delayed)
    return {'raw': lambda p: np.asarray(p),
            'sigmoid_logit': lambda p: sigmoid.predict_proba(logit(p))[:, 1],
            'isotonic': lambda p: isotonic.predict(np.asarray(p))}


def run(experiment_dir=CORRECTED_EXPERIMENT, out_dir=None):
    directory = Path(experiment_dir).resolve()
    if out_dir is None:
        raise ValueError('An explicit new research output directory is required')
    out = Path(out_dir).resolve()
    if out == directory or directory in out.parents:
        raise ValueError('Research outputs must be outside the frozen experiment')
    out.mkdir(parents=True, exist_ok=False)
    source_bytes = Path(__file__).read_bytes()
    (out / 'analysis_source.py').write_bytes(source_bytes)
    hashes = dict(line.split('  ', 1)[::-1] for line in (directory / 'SHA256SUMS.txt').read_text().splitlines() if line)
    used = {'SHA256SUMS.txt': hashlib.sha256((directory / 'SHA256SUMS.txt').read_bytes()).hexdigest()}

    def verified(name):
        path = directory / name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != hashes.get(name):
            raise ValueError(f'Input evidence hash mismatch: {name}')
        used[name] = digest
        return path

    manifest = json.loads(verified('experiment_manifest.json').read_text())
    selection = json.loads(verified('frozen_selection.json').read_text())
    if selection != manifest['selected_models'] or manifest['protocol_version'] != 'full-training-frozen-v2':
        raise ValueError('Unexpected experiment or selection')
    membership = pd.read_csv(verified('partition_membership.csv'))

    def predictions(stem, split):
        frame = pd.read_csv(verified(f'{stem}_{split}_predictions.csv'))
        meta = manifest[split]
        digest = hashlib.sha256(('\n'.join(frame.flight_id.astype(str)) + '\n').encode()).hexdigest()
        if len(frame) != meta['rows'] or digest != meta['ordered_flight_ids_sha256'] or frame.flight_id.duplicated().any():
            raise ValueError(f'{split} cohort mismatch')
        metrics(frame.is_delayed, frame.delay_probability, .5)
        return frame

    config = {'experiment_id': manifest['experiment_id'], 'protocol_version': manifest['protocol_version'],
              'experiment_directory': str(directory), 'created_at_utc': datetime.now(timezone.utc).isoformat(),
              'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
              'sklearn': sklearn.__version__, 'matplotlib': matplotlib.__version__, 'seed': 42, 'test_used_for_optimization': False,
              'original_grid': 'np.unique(np.r_[np.arange(.10,.901,.01),.5])',
              'research_grid': '0 to 1 inclusive, step .01 plus saved threshold',
              'policies': ['saved validation F1', 'validation F0.5', 'validation F1 subject to FPR <= 0.10'],
              'calibration': 'first 5 validation dates fit; last 5 check; purge per assumed label availability',
              'calibration_methods': ['raw', 'sigmoid on clipped logit(p), C=1e6', 'isotonic'],
              'sigmoid_parameters': {'C': 1e6, 'solver': 'lbfgs', 'max_iter': 1000, 'clip_epsilon': 1e-6},
              'isotonic_parameters': {'out_of_bounds': 'clip'},
              'calibrator_selection': 'lowest calibration-check Brier, ties prefer raw then method name',
              'reliability_bins': '10 equal-width bins; p=1 included in last bin',
              'production_changed': False, 'systems': {}}
    states = {}
    for system, chosen in selection.items():
        if chosen['model_family'] != 'LightGBM':
            raise ValueError('This analysis expects selected LightGBM models')
        stem = system + '_lightgbm'
        # Hash source model bytes without loading or fitting the classifier.
        model_file = verified(stem + '.joblib')
        if used[model_file.name] != manifest['artifact_sha256'][model_file.name]:
            raise ValueError('Model hash differs from manifest')
        validation = predictions(stem, 'validation')
        grid, extended, choices = operating_thresholds(validation, chosen['threshold'])
        fit, check = calibration_partition(validation, membership)
        calibrators = fit_calibrators(fit)
        check_scores = {method: reliability(check.is_delayed, transform(check.delay_probability))[0]
                        for method, transform in calibrators.items()}
        winner = min(check_scores, key=lambda method: (check_scores[method]['brier_score'], method != 'raw', method))
        describe = lambda frame: {'rows': len(frame), 'delayed': int(frame.is_delayed.sum()),
                                  'first_date': frame.flight_date.min(), 'last_date': frame.flight_date.max(),
                                  'flight_ids_sha256': hashlib.sha256(('\n'.join(frame.flight_id) + '\n').encode()).hexdigest()}
        config['systems'][system] = {'thresholds': choices, 'selected_calibration_method': winner,
            'calibration_fit': describe(fit), 'calibration_check': describe(check),
            'max_fit_assumed_label_available_utc': str(pd.to_datetime(fit.assumed_label_available_utc).max()),
            'min_check_prediction_utc': str(pd.to_datetime(check.prediction_timestamp_utc).min()),
            'embargo_excluded_validation_rows': len(validation) - len(fit) - len(check)}
        states[system] = (stem, validation, grid, extended, choices, check, calibrators, winner)
    # Persist all operating policies and calibration choices BEFORE reading any test predictions.
    config['input_sha256_before_test'] = used.copy()
    (out / 'frozen_analysis_plan.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    operating, scores, bins = [], [], []
    for system, (stem, validation, grid, extended, choices, check, calibrators, winner) in states.items():
        test = predictions(stem, 'test')
        if set(test.flight_id) & set(validation.flight_id):
            raise ValueError('Validation/test overlap')
        expected = pd.read_csv(verified('model_comparison.csv'))
        row = expected[(expected.system == system) & (expected.model == 'LightGBM')].iloc[0]
        stored = metrics(test.is_delayed, test.delay_probability, choices['saved_validation_f1'])
        for field in ['precision', 'recall', 'f1', 'specificity', 'true_negatives', 'false_positives', 'false_negatives', 'true_positives']:
            if not np.isclose(stored[field], row[field], rtol=0, atol=1e-12):
                raise ValueError(f'Stored confusion/metric not reproduced: {field}')
        if not np.array_equal((test.delay_probability >= choices['saved_validation_f1']).astype(int), test.prediction):
            raise ValueError('Stored test predictions differ at saved threshold')
        for split, frame in [('validation', validation), ('test', test)]:
            for policy, threshold in choices.items():
                operating.append({'system': system, 'split': split, 'policy': policy,
                                  **metrics(frame.is_delayed, frame.delay_probability, threshold)})
        extended.to_csv(out / f'{system}_validation_thresholds.csv', index=False)
        fig = Figure(figsize=(8, 4), layout='constrained'); ax = fig.subplots()
        for metric in ['precision', 'recall', 'f1']:
            ax.plot(extended.threshold, extended[metric], label=metric)
        ax.axvline(choices['saved_validation_f1'], linestyle='--', color='grey', label='saved validation-F1 threshold')
        ax.set(xlabel='Decision threshold', ylabel='Metric', title=f'{system}: validation threshold analysis', ylim=(0, 1)); ax.legend()
        fig.savefig(out / f'{system}_validation_thresholds.png', dpi=160)
        fig = Figure(figsize=(12, 4), layout='constrained'); axes = fig.subplots(1, 3)
        for ax, split, frame, methods in zip(axes, ['full_validation_raw', 'calibration_check', 'test'],
                                           [validation, check, test], [['raw'], list(calibrators), list(calibrators)]):
            for method in methods:
                summary, table = reliability(frame.is_delayed, calibrators[method](frame.delay_probability))
                scores.append({'system': system, 'split': split, 'method': method,
                               'selected_on_calibration_check': method == winner, **summary})
                bins.append(table.assign(system=system, split=split, method=method))
                valid = table[table['count'] > 0]
                ax.plot(valid.mean_probability, valid.observed_delay_rate, 'o-', label=f"{method} (Brier {summary['brier_score']:.4f})")
            ax.plot([0, 1], [0, 1], '--', color='grey')
            ax.set(title=split, xlabel='Mean predicted probability', ylabel='Observed delay fraction', xlim=(0, 1), ylim=(0, 1)); ax.legend(fontsize=7)
        fig.suptitle(system + ': reliability (10 uniform bins)')
        fig.savefig(out / f'{system}_reliability.png', dpi=160)
    pd.DataFrame(operating).to_csv(out / 'operating_points.csv', index=False)
    pd.DataFrame(scores).to_csv(out / 'calibration_scores.csv', index=False)
    pd.concat(bins, ignore_index=True).to_csv(out / 'reliability_bins.csv', index=False)
    config['input_sha256'] = used
    config['source_sha256'] = hashlib.sha256(source_bytes).hexdigest()
    # Verify every consumed source file again after analysis.
    config['input_artifacts_unchanged'] = all(hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest for name, digest in used.items())
    if not config['input_artifacts_unchanged']:
        raise ValueError('Source evidence changed during analysis')
    if Path(__file__).read_bytes() != source_bytes:
        raise ValueError('Analysis source changed while the analysis was running; rerun with a new directory')
    (out / 'analysis_manifest.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    write_report(out, config, pd.DataFrame(operating), pd.DataFrame(scores))
    return config


def write_report(out, config, operating, scores):
    lines = ['# Corrected LightGBM threshold and calibration research', '',
             f"Experiment: `{config['experiment_id']}`. No model, application threshold or production probabilities changed.", '',
             '## Method', '',
             'All inputs were checked against saved SHA-256 evidence. Only validation labels chose thresholds. '
             'The original 0.10-0.90 grid and deterministic tie policy reproduce the saved F1 thresholds. '
             'Additional research policies maximize validation F0.5 or validation F1 subject to FPR <= 0.10 on a 0-1 grid. '
             'These are illustrative policies, not airline cost requirements. The analysis plan was persisted before reading test predictions.', '',
             'Sigmoid-logit and isotonic calibrators fit only the first five validation dates. The last five dates form a '
             'chronological calibration check; boundary dates are purged using the original assumed label latency. '
             'Calibration-check Brier selects among raw and both transforms before test access. No calibrator is refitted on '
             'the full validation set. All three fixed methods are reported on test, without test-based reselection.', '']
    for system, detail in config['systems'].items():
        lines += [f'## {system}', '', f"Calibration fit: {detail['calibration_fit']}. Check: {detail['calibration_check']}. "
                  f"Excluded boundary rows: {detail['embargo_excluded_validation_rows']}.", '',
                  '| Split / policy | Threshold | Precision | Recall | F1 | Specificity | FPR | TN | FP | FN | TP |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in operating[operating.system == system].to_dict('records'):
            lines.append(f"| {r['split']} / {r['policy']} | {r['threshold']:.2f} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['specificity']:.4f} | {r['false_positive_rate']:.4f} | {r['true_negatives']} | {r['false_positives']} | {r['false_negatives']} | {r['true_positives']} |")
        current = operating[(operating.system == system) & (operating.split == 'test')].set_index('policy')
        base = current.loc['saved_validation_f1']
        lines += ['', f"At the saved threshold, {100 * base.false_alert_fraction:.1f}% of delay alerts are false; "
                  f"{100 * (1 - base.recall):.1f}% of actual delays are missed."]
        for policy in ['validation_f0_5', 'validation_f1_with_fpr_at_most_0_10']:
            other = current.loc[policy]
            lines.append(f"- {policy}: false alerts change by {int(other.false_positives - base.false_positives):+d}; "
                         f"missed delays change by {int(other.false_negatives - base.false_negatives):+d}. The validation FPR constraint is not guaranteed on test.")
        lines += ['', '| Split | Method | Brier (lower is better) | ECE (10 bins) | Rows |', '|---|---|---:|---:|---:|']
        for r in scores[scores.system == system].to_dict('records'):
            lines.append(f"| {r['split']} | {r['method']} | {r['brier_score']:.6f} | {r['ece_10_uniform_bins']:.6f} | {r['rows']} |")
        selected = detail['selected_calibration_method']
        test = scores[(scores.system == system) & (scores.split == 'test')].set_index('method')
        difference = test.loc[selected, 'brier_score'] - test.loc['raw', 'brier_score']
        lines += ['', f"Pre-test calibration choice: **{selected}**. Test Brier change relative to raw: {difference:+.6f}. "
                  + ('The chosen transform improves observed test Brier.' if difference < 0 else 'The chosen method does not improve observed test Brier.')]
        lines += ['', f'![Validation threshold curves]({system}_validation_thresholds.png)', '',
                  f'![Reliability diagrams]({system}_reliability.png)', '']
    lines += ['', '## Limits and interpretation', '',
              '- Calibration fit/check dates were already used in the original model-family/threshold selection. '
              'They are disjoint for calibrator fitting/checking, but are not a pristine independent model-selection holdout; selection optimism remains.',
              '- Only five local flight dates per calibration subset, one quarter and six airports are represented. '
              'Large row counts do not remove date/airport correlation or seasonal shift. Sparse high-probability bins are unstable; bin counts are exported.',
              '- The retained test was inspected historically. This is descriptive research, not new independent external validation. '
              'No significance claim or confidence interval is made.',
              '- Brier combines calibration and probability resolution; ECE depends on binning. A lower Brier alone does not prove universal reliability. '
              'Reliability diagrams are descriptive; calibrated outputs are not guaranteed probabilities.',
              '- Publication/label availability is an assumption from v2, not measured operational latency.',
              '- Calibrating probabilities changes their scale; raw-model thresholds must not be reused blindly. '
              'This analysis evaluates calibration reliability only and proposes no calibrated deployment threshold.',
              '- Models and production outputs remain unchanged. A deployment change requires separate evaluation on a later untouched period.', '',
              '## Reproduce', '',
              '`python -B -m src.evaluation.threshold_calibration --out-dir <new-research-directory>`', '',
              'See frozen_analysis_plan.json for pre-test choices, analysis_manifest.json for hashes/configuration, '
              'operating_points.csv for confusion counts, calibration_scores.csv and reliability_bins.csv for calibration evidence.']
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir', default=str(CORRECTED_EXPERIMENT))
    parser.add_argument('--out-dir', required=True)
    args = parser.parse_args()
    result = run(args.experiment_dir, args.out_dir)
    print(json.dumps({'status': 'completed', 'experiment_id': result['experiment_id'],
                      'input_artifacts_unchanged': result['input_artifacts_unchanged']}, indent=2))
