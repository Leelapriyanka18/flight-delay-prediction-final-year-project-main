"""Independent April-June 2024 evaluation of selected corrected frozen models.

python -B -m src.real_data.later_period --data-dir data/real/q2_2024 --out-dir <new-directory>
No fitting, calibration, resampling or threshold selection is performed.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import zipfile
import urllib.request
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import sklearn
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay

from src.evaluation.comparison import load_comparison, METRICS
from src.real_data import acquire
from src.real_data.external_validation import _scores
from src.real_data.protocol_v2 import load_frozen
from src.real_data.train import _prepare
from src.prediction.model_sources import CORRECTED_EXPERIMENT, ROOT

START, END = '2024-04-01', '2024-07-01'
PERIODS = [(2024, 4), (2024, 5), (2024, 6)]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str, allow_nan=False), encoding='utf-8')


def download_bts(url, destination, chunk_bytes=65536, workers=16):
    """Bounded HTTPS ranges avoid stalled full-body transfers; verify each range."""
    destination = Path(destination)
    if destination.exists() and zipfile.is_zipfile(destination):
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.zip.part')
    def fetch(start, end, total=None):
        for attempt in range(2):
            request = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end}'})
            try:
                # Default TLS verification and trust store; no insecure context.
                with urllib.request.urlopen(request, timeout=30) as response:
                    match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
                    if response.status != 206 or not match:
                        raise ValueError('BTS range response lacks a valid Content-Range')
                    actual_start, actual_end, actual_total = map(int, match.groups())
                    if (actual_start != start or actual_end != min(end, actual_total - 1)
                            or (total is not None and total != actual_total)):
                        raise ValueError('BTS response range/size changed during download')
                    body = response.read(actual_end - actual_start + 2)
                    if len(body) != actual_end - actual_start + 1:
                        raise ValueError('Incomplete BTS range response')
                    return body, actual_total
            except (OSError, ValueError):
                if attempt:
                    raise
    first, total = fetch(0, chunk_bytes - 1)
    starts = range(len(first), total, chunk_bytes)
    with temporary.open('wb') as stream, ThreadPoolExecutor(max_workers=workers) as pool:
        stream.write(first)
        ranges = ((start, min(start + chunk_bytes, total) - 1) for start in starts)
        for body, _ in pool.map(lambda bounds: fetch(*bounds, total), ranges):
            stream.write(body)
    if not zipfile.is_zipfile(temporary):
        raise ValueError('Completed BTS transfer is not a ZIP archive')
    temporary.replace(destination)
    return destination


def coverage(flights, joined):
    candidates = flights.copy()
    candidates['month'] = pd.to_datetime(candidates.flight_date).dt.strftime('%Y-%m')
    candidates['matched'] = candidates.flight_id.isin(joined.flight_id)
    rows = []
    for keys in [['month'], ['origin_airport'], ['month', 'origin_airport'], ['is_delayed']]:
        for group, frame in candidates.groupby(keys):
            group = group if isinstance(group, tuple) else (group,)
            rows.append({'grouping': '+'.join(keys), **dict(zip(keys, group)), 'candidates': len(frame),
                         'matched': int(frame.matched.sum()), 'coverage': float(frame.matched.mean())})
    return pd.DataFrame(rows)


def acquire_q2(data_dir, local_raw=ROOT / 'data/real/raw'):
    """Resume source downloads, but never replace a completed processed cohort."""
    data_dir, local_raw = Path(data_dir).resolve(), Path(local_raw)
    historical = (ROOT / 'data/real').resolve()
    if data_dir == historical or any(data_dir == p or p in data_dir.parents
                                      for p in [historical / 'raw', historical / 'processed']):
        raise ValueError('Use a separate later-period data directory')
    raw, processed = data_dir / 'raw', data_dir / 'processed'
    if (processed / 'source_manifest.json').exists():
        raise FileExistsError('A completed later-period dataset already exists; use --evaluate-data to evaluate it')
    raw.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    q1_manifest = json.loads((ROOT / 'data/real/processed/source_manifest.json').read_text())
    stations = {a: value['noaa_station'] for a, value in q1_manifest['airport_timezones'].items()}
    sources, failures = [], []
    for year, month in PERIODS:
        name = f'bts_{year}_{month:02d}.zip'
        destination = raw / 'bts' / name
        cached = local_raw / 'bts' / name
        url = f'{acquire.BTS_ROOT}/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip'
        try:
            if not destination.exists() and cached.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(cached, destination)
            existed = destination.exists()
            download_bts(url, destination)
            if not zipfile.is_zipfile(destination):
                raise ValueError('Official BTS response is not a ZIP archive')
            sources.append({'path': str(destination), 'url': url, 'sha256': sha(destination),
                            'bytes': destination.stat().st_size, 'cached_before_attempt': existed,
                            'download_method': 'verified HTTPS byte ranges; default TLS verification',
                            'verified_at_utc': datetime.now(timezone.utc).isoformat()})
        except Exception as exc:
            failures.append({'url': url, 'error_type': type(exc).__name__, 'error': str(exc)})
    # NOAA annual files already contain the later observations. Check their recorded hashes before reusing them.
    known = {Path(record['path'].replace('\\', '/')).name: record['sha256'] for record in q1_manifest['noaa_station_files']}
    for airport, station in stations.items():
        name = f'{station}_2024.csv'
        cached, destination = local_raw / 'noaa' / name, raw / 'noaa' / name
        url = f'{acquire.NOAA_ROOT}/2024/{station}.csv'
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists() and cached.exists():
                if sha(cached) != known[name]:
                    raise ValueError('Local NOAA source hash differs from Q1 source manifest')
                shutil.copyfile(cached, destination)
            acquire._download(url, destination)
            sources.append({'airport': airport, 'path': str(destination), 'url': url,
                            'sha256': sha(destination), 'bytes': destination.stat().st_size,
                            'acquisition_time': 'unknown for reused annual files; verified now'})
        except Exception as exc:
            failures.append({'url': url, 'error_type': type(exc).__name__, 'error': str(exc)})
    status = {'status': 'blocked' if failures else 'sources_available', 'period': [START, END],
              'sources': sources, 'failures': failures, 'stations': stations,
              'no_data_fabricated': True, 'verified_at_utc': datetime.now(timezone.utc).isoformat()}
    dump(data_dir / 'acquisition_status.json', status)
    if failures:
        return status
    flights = acquire.acquire_flights(str(raw), periods=PERIODS, processed_dir=str(processed),
                                      date_start=START, date_end=END, id_prefix='BTS-Q2-2024')
    # Buffer UTC boundary days: local June 30 departures may occur on July 1 UTC.
    weather = acquire.acquire_weather(stations, output_dir=str(raw), processed_dir=str(processed),
                                      date_start='2024-03-31', date_end='2024-07-02')
    joined = acquire.match_weather(flights, weather, stations)
    if joined.empty:
        raise ValueError('No eligible point-in-time weather matches')
    joined.to_csv(processed / 'flights_with_weather.csv', index=False, lineterminator='\n')
    cov = coverage(flights, joined)
    cov.to_csv(processed / 'coverage.csv', index=False)
    counts = dict(acquire.FLIGHT_STAGE_COUNTS)
    counts['after_required_fields_and_period_filter'] = counts.pop('after_required_fields_and_q1_date_filter')
    metadata = {**status, 'status': 'processed', 'period_end_exclusive': END,
        'flight_processing_stages': counts, 'flight_candidates': len(flights), 'matched_flights': len(joined),
        'complete_weather_fraction': len(joined) / len(flights), 'processed_weather_rows': len(weather),
        'prediction_policy': 'scheduled departure minus 60 minutes, airport local timezone to UTC',
        'weather_policy': 'same station, backward only, maximum age 360 minutes; same four weather fields',
        'target_policy': 'DepDelay >= 15 minutes',
        'timezones': {airport: value[1] for airport, value in acquire.AIRPORTS.items()},
        'processed_sha256': {p.name: sha(p) for p in processed.glob('*.csv')},
        'acquisition_code_sha256': sha(Path(acquire.__file__))}
    dump(processed / 'source_manifest.json', metadata)
    return metadata


def load_later_data(data_dir, original_manifest):
    processed = Path(data_dir) / 'processed'
    source = json.loads((processed / 'source_manifest.json').read_text())
    for name, digest in source['processed_sha256'].items():
        if sha(processed / name) != digest:
            raise ValueError(f'Later processed data hash mismatch: {name}')
    for record in source['sources']:
        if sha(record['path']) != record['sha256']:
            raise ValueError('Later raw source hash mismatch')
    frame = _prepare(pd.read_csv(processed / 'flights_with_weather.csv'))
    dates = pd.to_datetime(frame.flight_date)
    if (frame.empty or dates.isna().any() or dates.min() < pd.Timestamp(START)
            or dates.max() >= pd.Timestamp(END) or dates.min() <= pd.Timestamp(original_manifest['test']['end_date'])):
        raise ValueError('Expected nonempty April-June data strictly after the original test period')
    if frame.flight_id.duplicated().any() or not frame.origin_airport.isin(acquire.AIRPORTS).all():
        raise ValueError('Duplicate flight IDs or unsupported origins')
    if not np.array_equal((frame.dep_delay_min >= 15).astype(int), frame.is_delayed):
        raise ValueError('Target definition mismatch')
    if frame[['dep_delay_min', 'is_delayed']].isna().any().any():
        raise ValueError('Missing labels are not permitted')
    for column in ['scheduled_dep_hour', 'scheduled_arr_hour']:
        if not (frame[column].between(0, 23) & frame[column].eq(frame[column].round())).all():
            raise ValueError('Invalid scheduled hour')
    for column in ['distance_km', 'scheduled_elapsed_time_min']:
        if not (np.isfinite(frame[column]) & frame[column].gt(0)).all():
            raise ValueError('Invalid positive schedule quantity')
    for column in ['carrier', 'origin_airport', 'destination_airport']:
        if frame[column].isna().any() or frame[column].astype(str).str.strip().eq('').any():
            raise ValueError('Missing categorical input')
    ages = (pd.to_datetime(frame.prediction_timestamp_utc) - pd.to_datetime(frame.weather_timestamp_utc)).dt.total_seconds() / 60
    if not ages.between(0, 360).all() or not np.allclose(ages, frame.weather_age_minutes, atol=1e-8):
        raise ValueError('Weather age must be 0-360 minutes and match saved timestamps')
    stations = source['stations']
    if not frame.station_id.astype(str).eq(frame.origin_airport.map(stations).astype(str)).all():
        raise ValueError('Weather station mapping mismatch')
    return frame, source


def evaluate_frame(frame, artifacts, minimum_group_rows=100, minimum_class_rows=20):
    """Inference only: callers must validate provenance/time policy before entry."""
    frame = frame.reset_index(drop=True)
    summaries, groups, predictions, unseen = [], [], {}, []
    for system, artifact in artifacts.items():
        pipeline = artifact['pipeline']
        columns = artifact['features_numeric'] + artifact['features_categorical']
        if frame[columns].isna().any().any() or not np.isfinite(frame[artifact['features_numeric']]).all().all():
            raise ValueError('Nonfinite or missing model inputs')
        categories = pipeline.named_steps['encode_for_smote'].named_transformers_['cat'].named_steps['ordinal'].categories_
        for column, known in zip(artifact['features_categorical'], categories):
            mask = ~frame[column].isin(known)
            unseen.append({'system': system, 'feature': column, 'rows': int(mask.sum()),
                           'fraction': float(mask.mean()), 'values': sorted(frame.loc[mask, column].unique().tolist()),
                           'handling': 'saved ordinal unknown=-1 and one-hot handle_unknown=ignore; no refit'})
        p = np.asarray(pipeline.predict_proba(frame[columns]))[:, 1]
        if not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
            raise ValueError('Invalid inference probabilities')
        threshold = artifact['threshold']
        summary = _scores(frame.is_delayed.to_numpy(), p, threshold)
        summaries.append({'system': system, 'model': artifact['model_name'], 'split': 'external_2024_Q2',
                          'rows': len(frame), 'threshold': threshold, **summary})
        predictions[system] = pd.DataFrame({'flight_id': frame.flight_id, 'flight_date': frame.flight_date,
            'origin_airport': frame.origin_airport, 'is_delayed': frame.is_delayed,
            'delay_probability': p, 'prediction': (p >= threshold).astype(int)})
        grouping = frame.assign(month=pd.to_datetime(frame.flight_date).dt.strftime('%Y-%m'))
        for keys in [['month'], ['origin_airport'], ['month', 'origin_airport']]:
            for key, indices in grouping.groupby(keys[0] if len(keys) == 1 else keys).groups.items():
                labels = frame.loc[indices, 'is_delayed'].to_numpy()
                enough = len(indices) >= minimum_group_rows and min(int(labels.sum()), int((labels == 0).sum())) >= minimum_class_rows
                key = key if isinstance(key, tuple) else (key,)
                result = {'system': system, 'grouping': '+'.join(keys), **dict(zip(keys, key)),
                          'rows': len(indices), 'threshold': threshold,
                          'status': 'evaluated' if enough else 'insufficient_group_sample'}
                if enough:
                    result.update(_scores(labels, p[np.asarray(indices)], threshold))
                groups.append(result)
    return pd.DataFrame(summaries), pd.DataFrame(groups), predictions, unseen


def evaluate(data_dir, out_dir, experiment_dir=CORRECTED_EXPERIMENT):
    directory, out = Path(experiment_dir), Path(out_dir)
    if out.resolve() == directory.resolve() or directory.resolve() in out.resolve().parents:
        raise ValueError('Evaluation output must be outside the frozen experiment')
    out.mkdir(parents=True, exist_ok=False)
    baseline = load_comparison(directory)
    manifest = baseline['manifest']
    frame, source = load_later_data(data_dir, manifest)
    original_hashes = {p.name: sha(p) for p in directory.iterdir() if p.is_file()}
    artifacts = {}
    for system, selection in manifest['selected_models'].items():
        path = directory / (system + '_lightgbm.joblib')
        if sha(path) != manifest['artifact_sha256'][path.name]:
            raise ValueError('Frozen model hash mismatch')
        artifact = load_frozen(path)
        if (artifact['model_name'] != 'LightGBM' or artifact['system'] != system
                or artifact['experiment_id'] != manifest['experiment_id'] or artifact['threshold'] != selection['threshold']
                or artifact['fitted_model_identity'] != selection['fitted_model_identity']):
            raise ValueError('Selected frozen model identity mismatch')
        artifacts[system] = artifact
    summary, groups, predictions, unseen = evaluate_frame(frame, artifacts)
    summary.to_csv(out / 'external_metrics.csv', index=False)
    groups.to_csv(out / 'monthly_airport_metrics.csv', index=False)
    for system, prediction in predictions.items():
        prediction.to_csv(out / f'{system}_external_predictions.csv', index=False)
    dump(out / 'unseen_categories.json', unseen)
    pd.read_csv(Path(data_dir) / 'processed/coverage.csv').to_csv(out / 'weather_coverage.csv', index=False)
    comparison = baseline['metrics'][['system'] + METRICS].merge(summary[['system'] + METRICS], on='system', suffixes=('_march_test', '_external_q2'))
    for metric in METRICS:
        comparison[metric + '_change'] = comparison[metric + '_external_q2'] - comparison[metric + '_march_test']
    comparison.to_csv(out / 'march_vs_external.csv', index=False)
    # Describe numerical shifts against the eligible Q1 training cohort, not model refits.
    training_path = ROOT / manifest['dataset_path']
    if sha(training_path) != manifest['dataset_sha256']:
        raise ValueError('Original dataset hash mismatch during shift analysis')
    original = _prepare(pd.read_csv(training_path))
    train_dates = pd.to_datetime(original.flight_date)
    train = original[train_dates.between(manifest['training']['start_date'], manifest['training']['end_date'])]
    if len(train) != manifest['training']['rows']:
        raise ValueError('Training cohort for shift analysis does not match original manifest')
    shifts = []
    for column in artifacts['flight_plus_weather']['features_numeric']:
        a, b = train[column], frame[column]
        scale = float(a.std())
        shifts.append({'feature': column, 'training_mean': float(a.mean()), 'external_mean': float(b.mean()),
                       'training_min': float(a.min()), 'training_max': float(a.max()),
                       'external_min': float(b.min()), 'external_max': float(b.max()),
                       'standardized_mean_difference': float((b.mean() - a.mean()) / scale) if scale > 0 else None,
                       'outside_training_range_fraction': float((b.lt(a.min()) | b.gt(a.max())).mean())})
    pd.DataFrame(shifts).to_csv(out / 'numeric_distribution_shift.csv', index=False)
    fig = Figure(figsize=(11, 4), layout='constrained'); axes = fig.subplots(1, 2)
    for ax, row in zip(axes, summary.to_dict('records')):
        ConfusionMatrixDisplay(np.array([[row['tn'], row['fp']], [row['fn'], row['tp']]]), display_labels=['On time', 'Delayed']).plot(ax=ax, colorbar=False)
        ax.set_title(f"{row['system']} Q2\nFrozen threshold {row['threshold']:.2f}")
    fig.savefig(out / 'external_confusion_matrices.png', dpi=160)
    fig = Figure(figsize=(12, 4), layout='constrained'); axes = fig.subplots(1, 2)
    for ax, row in zip(axes, comparison.to_dict('records')):
        positions = np.arange(len(METRICS))
        ax.bar(positions - .2, [row[m + '_march_test'] for m in METRICS], .4, label='March test')
        ax.bar(positions + .2, [row[m + '_external_q2'] for m in METRICS], .4, label='April-June external')
        ax.set_xticks(positions, METRICS, rotation=45, ha='right'); ax.set_title(row['system']); ax.set_ylim(0, 1); ax.legend()
    fig.savefig(out / 'march_vs_external.png', dpi=160)
    fig = Figure(figsize=(10, 4), layout='constrained'); axes = fig.subplots(1, 2)
    for ax, metric in zip(axes, ['f1', 'recall']):
        for system in artifacts:
            monthly = groups[(groups.system == system) & groups.grouping.eq('month') & groups.status.eq('evaluated')].sort_values('month')
            ax.plot(monthly.month, monthly[metric], 'o-', label=system)
        ax.set(title=f'External monthly {metric}', ylabel=metric, ylim=(0, 1)); ax.legend()
    fig.savefig(out / 'monthly_performance.png', dpi=160)
    metadata = {'status': 'evaluated', 'experiment_id': manifest['experiment_id'], 'period': [START, END],
        'date_start': str(pd.to_datetime(frame.flight_date).min().date()), 'date_end': str(pd.to_datetime(frame.flight_date).max().date()),
        'rows': len(frame), 'delayed_fraction': float(frame.is_delayed.mean()), 'training_delayed_fraction': float(train.is_delayed.mean()),
        'thresholds': {s: a['threshold'] for s, a in artifacts.items()}, 'models_refit': False,
        'thresholds_selected_on_external': False, 'probabilities_calibrated': False,
        'group_policy': {'minimum_rows': 100, 'minimum_rows_each_class': 20},
        'source_manifest_sha256': sha(Path(data_dir) / 'processed/source_manifest.json'),
        'input_sources': source, 'original_experiment_sha256': original_hashes,
        'original_experiment_unchanged': all(sha(directory / n) == h for n, h in original_hashes.items()),
        'model_identity': {s: a['fitted_model_identity'] for s, a in artifacts.items()},
        'python': platform.python_version(), 'pandas': pd.__version__, 'numpy': np.__version__, 'sklearn': sklearn.__version__,
        'source_code_sha256': {str(Path(__file__).name): sha(__file__), 'acquire.py': sha(acquire.__file__)},
        'created_at_utc': datetime.now(timezone.utc).isoformat()}
    if not metadata['original_experiment_unchanged']:
        raise ValueError('Original corrected experiment changed')
    dump(out / 'evaluation_manifest.json', metadata)
    report = ['# Independent April-June 2024 generalization assessment', '',
        f"Frozen experiment: `{manifest['experiment_id']}`. Both selected LightGBM models used their saved thresholds with no fitting, calibration or threshold selection on Q2.", '',
        f"Cohort: {len(frame):,} matched flights, {metadata['date_start']} through {metadata['date_end']}. "
        f"Complete weather coverage: {source['complete_weather_fraction']:.4%}. Both models use exactly the same matched cohort.", '',
        '| System | Threshold | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | PR-AUC | Brier |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary.to_dict('records'):
        report.append(f"| {r['system']} | {r['threshold']:.2f} | " + ' | '.join(f"{r[m]:.4f}" for m in METRICS) + ' |')
    report += ['', '## Changes from the March test', '']
    for r in comparison.to_dict('records'):
        report.append(f"- {r['system']}: F1 change {r['f1_change']:+.4f}; recall change {r['recall_change']:+.4f}; "
                      f"ROC-AUC change {r['roc_auc_change']:+.4f}; Brier change {r['brier_score_change']:+.4f} (lower Brier is better).")
    report += ['', 'Both models have higher Q2 F1 but lower recall/ROC-AUC and worse Brier score than March. '
        'This is mixed temporal generalization, not uniform improvement. Changing class prevalence affects precision and F1. '
        'The weather model retains higher Q2 F1/ROC-AUC and lower Brier than flight-only, with lower recall at the frozen thresholds. '
        'Cross-period differences compare different flights and are descriptive, not paired significance tests.', '',
        '## External confusion counts', '', '| System | TN | FP | FN | TP | Total |', '|---|---:|---:|---:|---:|---:|']
    for r in summary.to_dict('records'):
        report.append(f"| {r['system']} | {r['tn']} | {r['fp']} | {r['fn']} | {r['tp']} | {r['rows']} |")
    report += ['', '## Monthly and airport performance', '',
        '| Group | System | Rows | Precision | Recall | F1 | ROC-AUC | Brier |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in groups[groups.grouping.isin(['month', 'origin_airport']) & groups.status.eq('evaluated')].to_dict('records'):
        label = r['month'] if r['grouping'] == 'month' else r['origin_airport']
        report.append(f"| {label} | {r['system']} | {r['rows']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['roc_auc']:.4f} | {r['brier_score']:.4f} |")
    report += ['', '## Coverage, shift and interpretation', '',
        f"Delay prevalence: Q2 {metadata['delayed_fraction']:.2%}, eligible Q1 training {metadata['training_delayed_fraction']:.2%}. "
        'See numeric_distribution_shift.csv for calendar/weather/schedule shifts, unseen_categories.json for unseen carrier/destination values and their frequencies, '
        'weather_coverage.csv for monthly/airport/class coverage, and monthly_airport_metrics.csv for stratified results.', '',
        'Unseen categories use the frozen encoder unknown-category policy; no categories are learned from Q2. Month/season values outside the original training range are explicitly recorded.', '']
    for value in unseen:
        if value['system'] == 'flight_plus_weather' and value['rows']:
            report.append(f"- Unseen {value['feature']}: {value['rows']:,} rows ({value['fraction']:.3%}); values: {', '.join(value['values'])}.")
    for shift in shifts:
        if shift['feature'] in ['month', 'season', 'temperature_c']:
            report.append(f"- {shift['feature']}: training mean {shift['training_mean']:.2f}, Q2 mean {shift['external_mean']:.2f}; {shift['outside_training_range_fraction']:.2%} of Q2 values fall outside the training range.")
    cov = pd.read_csv(Path(data_dir) / 'processed/coverage.csv')
    monthly_cov = cov[cov.grouping.eq('month')]
    report += ['', f"Weather-unmatched flights: {source['flight_candidates'] - source['matched_flights']:,}. "
               + '; '.join(f"{r['month']}: {r['coverage']:.3%} coverage" for r in monthly_cov.to_dict('records')) + '.', '',
        'This is a later-period evaluation independent of model fitting and threshold selection, not evidence of year-round or operational performance. '
        'Public historical observations do not establish actual publication-time availability. Complete-case weather matching selects a cohort. '
        'Group results require at least 100 flights and 20 examples of each class; smaller groups are marked insufficient. '
        'No significance claim is made: date/airport dependence, seasonal shift and changing prevalence limit inference. Probabilities remain uncalibrated. '
        'Do not tune thresholds or refit models using this evaluation while calling it an untouched holdout.', '',
        '![Confusion matrices](external_confusion_matrices.png)', '', '![March comparison](march_vs_external.png)', '',
        '![Monthly performance](monthly_performance.png)', '',
        '## Reproduce', '',
        '`python -B -m src.real_data.later_period --evaluate-data data/real/q2_2024 --out-dir <new-output-directory>`', '',
        'All source hashes, frozen identities, software versions and cohort policies are in evaluation_manifest.json. The original corrected experiment was verified unchanged.']
    (out / 'REPORT.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    shutil.copyfile(__file__, out / 'analysis_source.py')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default='data/real/q2_2024')
    parser.add_argument('--evaluate-data', help='Use a completed processed later-period directory without acquisition')
    parser.add_argument('--out-dir', required=True)
    args = parser.parse_args()
    if args.evaluate_data:
        result = evaluate(args.evaluate_data, args.out_dir)
    else:
        status = acquire_q2(args.data_dir)
        if status['status'] == 'blocked':
            out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=False)
            dump(out / 'acquisition_blocked.json', status)
            (out / 'REPORT.md').write_text('# Later-period evaluation blocked\n\nOfficial flight/weather sources could not all be acquired. '
                'No later-period scores or generalization claim were produced. See acquisition_blocked.json for exact errors and URLs. '
                'Resume acquisition with a new output directory after source access is restored.\n', encoding='utf-8')
            result = status
        else:
            result = evaluate(args.data_dir, args.out_dir)
    print(json.dumps({'status': result['status'], 'rows': result.get('rows'), 'models_refit': False}, indent=2))


if __name__ == '__main__':
    main()
