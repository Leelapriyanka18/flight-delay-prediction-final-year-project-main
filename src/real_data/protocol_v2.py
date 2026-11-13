"""Full-training fit, validation-only selection, immutable export.

Label availability is ASSUMED scheduled departure + 24 hours, not observed
reporting time. Complete local flight dates are purged at every boundary.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from lightgbm import LGBMClassifier

from src.real_data.integrity import require, verify_csv
from src.real_data.train import (FLIGHT_NUM, FLIGHT_CAT, WEATHER_NUM, SEED,
    _models, _pipeline, _prepare, _split, _threshold, _metrics, _majority_baseline_metrics)

PROTOCOL = 'full-training-frozen-v2'
META = ['flight_id', 'flight_date', 'prediction_timestamp_utc', 'assumed_label_available_utc']
POLICY = {'status': 'assumption; actual reporting timestamps unavailable',
          'label_available': 'scheduled departure UTC + 24 hours',
          'equivalent': 'prediction timestamp UTC + 25 hours',
          'strict_boundary': 'maximum assumed fit-label availability < minimum evaluation prediction timestamp',
          'purge_unit': 'entire local flight date',
          'claim': 'conditional historical evaluation, not verified real-time label availability'}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def historical_inventory():
    """Record bytes of historical outputs, including the integrity contract."""
    return {str(path): sha256(path.read_bytes())
            for root in [Path('models'), Path('reports/results/real'), Path('reports/results/final')]
            for path in sorted(root.rglob('*')) if path.is_file()}


def serialized(model):
    stream = io.BytesIO()
    joblib.dump(model, stream)
    return stream.getvalue()


def with_availability(frame):
    result = frame.copy()
    result['prediction_timestamp_utc'] = pd.to_datetime(result.prediction_timestamp_utc)
    require(result['prediction_timestamp_utc'].notna().all(),
            'Temporal validation requires prediction timestamps for every flight')
    require(result['flight_date'].notna().all(), 'Temporal validation requires flight dates')
    result['assumed_label_available_utc'] = result.prediction_timestamp_utc + pd.Timedelta(hours=25)
    return result


def ensure_boundary(fit, evaluation):
    require(len(fit) > 0 and len(evaluation) > 0, 'Temporal boundary has an empty partition')
    require(set(fit.flight_date).isdisjoint(evaluation.flight_date), 'Flight dates cross temporal boundary')
    require(fit.prediction_timestamp_utc.max() < evaluation.prediction_timestamp_utc.min(),
            'Fit prediction timestamps must be strictly earlier; equal timestamps are forbidden')
    require(fit.assumed_label_available_utc.max() < evaluation.prediction_timestamp_utc.min(),
            'Assumed label-availability embargo violated')


def purge_dates(fit, evaluation):
    require(len(evaluation) > 0, 'Cannot establish embargo without evaluation timestamps')
    cutoff = evaluation.prediction_timestamp_utc.min()
    maxima = fit.groupby('flight_date').assumed_label_available_utc.max()
    eligible = maxima[maxima < cutoff].index
    kept = fit[fit.flight_date.isin(eligible)].copy()
    removed = fit[~fit.flight_date.isin(eligible)].copy()
    ensure_boundary(kept, evaluation)
    return kept, removed


def temporal_folds(frame, fractions=(1 / 3, 2 / 3)):
    """Expanding complete-date folds, purged using the declared availability policy."""
    dates = sorted(frame.flight_date.unique())
    require(len(dates) >= 6, 'Temporal folds require at least six distinct flight dates')
    cuts = [int(len(dates) * fraction) for fraction in fractions] + [len(dates)]
    result = []
    for start, stop in zip(cuts, cuts[1:]):
        evaluation = frame[frame.flight_date.isin(dates[start:stop])]
        prefix = frame[frame.flight_date.isin(dates[:start])]
        fit, _ = purge_dates(prefix, evaluation)
        result.append((frame.index.get_indexer(fit.index), frame.index.get_indexer(evaluation.index)))
    return result


class StrictTemporalStacking(ClassifierMixin, BaseEstimator):
    def __init__(self, base_estimators, final_c=1.0):
        self.base_estimators = base_estimators
        self.final_c = final_c

    def fit(self, X, y):
        require(set(META).issubset(X.columns), 'Stacking fit requires temporal provenance columns')
        y = np.asarray(y)
        predictions, labels = [], []
        self.fold_provenance_ = []
        for fit, evaluation in temporal_folds(X, fractions=(.6, .8)):
            ensure_boundary(X.iloc[fit], X.iloc[evaluation])
            require(len(np.unique(y[fit])) == 2, 'Stacking training prefix needs both classes')
            columns = []
            for _, estimator in self.base_estimators:
                fitted = clone(estimator).fit(X.iloc[fit], y[fit])
                columns.append(fitted.predict_proba(X.iloc[evaluation])[:, 1])
            predictions.append(np.column_stack(columns))
            labels.append(y[evaluation])
            self.fold_provenance_.append({'fit': provenance(X.iloc[fit]),
                                          'evaluation': provenance(X.iloc[evaluation])})
        self.meta_model_ = LogisticRegression(C=self.final_c, max_iter=1000, random_state=SEED)
        self.meta_model_.fit(np.vstack(predictions), np.concatenate(labels))
        self.estimators_ = [(name, clone(estimator).fit(X, y)) for name, estimator in self.base_estimators]
        self.classes_ = self.meta_model_.classes_
        return self

    def predict_proba(self, X):
        return self.meta_model_.predict_proba(np.column_stack([
            estimator.predict_proba(X)[:, 1] for _, estimator in self.estimators_]))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def candidate_pipeline(name, numeric, categorical, estimator):
    if name != 'Stacking Ensemble':
        return _pipeline(numeric, categorical, clone(estimator))
    bases = [('logistic', _pipeline(numeric, categorical,
                LogisticRegression(max_iter=1000, random_state=SEED))),
             ('random_forest', _pipeline(numeric, categorical,
                RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=1, random_state=SEED))),
             ('lightgbm', _pipeline(numeric, categorical,
                LGBMClassifier(n_estimators=60, learning_rate=.05, verbosity=-1, n_jobs=1, random_state=SEED)))]
    return Pipeline([('model', StrictTemporalStacking(bases))])


def provenance(frame):
    return {'start_date': str(pd.to_datetime(frame.flight_date).min().date()),
            'end_date': str(pd.to_datetime(frame.flight_date).max().date()), 'rows': len(frame),
            'ordered_flight_ids_sha256': sha256(('\n'.join(frame.flight_id.astype(str)) + '\n').encode()),
            'min_prediction_utc': str(frame.prediction_timestamp_utc.min()),
            'max_prediction_utc': str(frame.prediction_timestamp_utc.max()),
            'max_assumed_label_available_utc': str(frame.assumed_label_available_utc.max())}


@dataclass
class FrozenCandidate:
    pipeline: object
    model_family: str
    system: str
    numeric: list
    categorical: list
    threshold: float
    validation_metrics: dict
    validation_probabilities: np.ndarray
    hyperparameters: dict
    state_sha256: str
    search_details: dict
    pipeline_payload: bytes


def fit_candidate(name, system, pipeline, params, training, validation, numeric, categorical):
    """No test data accepted here. Exactly one full-training fit after search."""
    ensure_boundary(training, validation)
    columns = numeric + categorical + META
    X, y = training[columns], training.is_delayed.astype(int).to_numpy()
    indices = np.linspace(0, len(X) - 1, min(20000, len(X)), dtype=int)
    sample = training.iloc[indices].reset_index(drop=True)
    folds = temporal_folds(sample)
    search = RandomizedSearchCV(pipeline, params, n_iter=2, scoring='average_precision',
        cv=folds, random_state=SEED, n_jobs=1, refit=False, error_score='raise')
    search.fit(sample[columns], sample.is_delayed.astype(int).to_numpy())
    fitted = clone(pipeline).set_params(**search.best_params_)
    fitted.fit(X, y)
    require(list(fitted.classes_) == [0, 1], 'Expected binary classes ordered [0, 1]')
    payload = serialized(fitted)
    fitted = joblib.load(io.BytesIO(payload))
    probability = fitted.predict_proba(validation[columns])[:, 1]
    state = sha256(payload)
    threshold = _threshold(validation.is_delayed.astype(int).to_numpy(), probability)
    require(np.array_equal(fitted.predict_proba(validation[columns])[:, 1], probability),
            'Threshold selection changed validation probabilities')
    details = {'sampling': 'deterministic evenly spaced training rows', 'rows': len(sample),
               'sample_flight_ids_sha256': provenance(sample)['ordered_flight_ids_sha256'],
               'candidate_configurations': 2, 'scoring': 'average_precision', 'refit': False,
               'best_cv_average_precision': float(search.best_score_),
               'folds': [{'fit': provenance(sample.iloc[a]), 'evaluation': provenance(sample.iloc[b])}
                         for a, b in folds]}
    return FrozenCandidate(fitted, name, system, numeric, categorical, threshold,
        _metrics(validation.is_delayed, probability, threshold), probability,
        search.best_params_, state, details, payload)


def select_winner(candidates):
    return sorted(candidates, key=lambda c: (-c.validation_metrics['f1'],
                  c.validation_metrics['brier_score'], c.model_family))[0]


def export_frozen(candidate, path, metadata, validation):
    require(sha256(candidate.pipeline_payload) == candidate.state_sha256, 'Frozen snapshot identity changed')
    artifact = {**metadata, 'pipeline_payload': candidate.pipeline_payload,
                'model_name': candidate.model_family, 'system': candidate.system,
                'features_numeric': candidate.numeric, 'features_categorical': candidate.categorical,
                'threshold': candidate.threshold, 'best_params': candidate.hyperparameters,
                'hyperparameters': candidate.pipeline.get_params(deep=True),
                'threshold_optimization_metric': 'validation F1',
                'fitted_model_identity': candidate.state_sha256,
                'fitted_model_identity_definition': 'SHA-256 of immutable joblib pipeline payload used for validation; no refitting',
                'validation_metrics': candidate.validation_metrics,
                'search': candidate.search_details}
    with Path(path).open('xb') as stream:
        joblib.dump(artifact, stream)
    loaded = load_frozen(path)
    probability = loaded['pipeline'].predict_proba(validation[candidate.numeric + candidate.categorical + META])[:, 1]
    require(np.array_equal(probability, candidate.validation_probabilities),
            'Export/reload changed validation probabilities')
    require(sha256(loaded['pipeline_payload']) == candidate.state_sha256,
            'Export/reload changed frozen snapshot identity')
    return sha256(Path(path).read_bytes())


def load_frozen(path):
    artifact = joblib.load(path)
    require(sha256(artifact['pipeline_payload']) == artifact['fitted_model_identity'],
            'Frozen model payload hash mismatch')
    artifact['pipeline'] = joblib.load(io.BytesIO(artifact['pipeline_payload']))
    return artifact


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, indent=2, default=str)
        stream.write('\n')


def write_csv(path, frame):
    with Path(path).open('x', encoding='utf-8', newline='') as stream:
        frame.to_csv(stream, index=False, lineterminator='\n')


def run(data_path='data/real/processed/flights_with_weather.csv', out_dir=None):
    experiment_id = PROTOCOL + '-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = Path(out_dir) if out_dir else Path('reports/results/experiments') / experiment_id
    output.mkdir(parents=True, exist_ok=False)
    historical_before = historical_inventory()
    write_json(output / 'historical_inventory_before.json', historical_before)
    contract = json.loads(Path('reports/results/real/dataset_integrity_contract.json').read_text())
    observed = verify_csv(data_path, contract)
    raw = pd.read_csv(data_path)
    require(not raw.flight_id.duplicated().any(), 'Duplicate flight IDs')
    require(not raw.isna().any().any(), 'Missing values in complete-weather cohort')
    require(np.array_equal((raw.dep_delay_min >= 15).astype(int), raw.is_delayed), 'Target definition mismatch')
    require(set(raw.origin_airport) <= {'ATL', 'ORD', 'DFW', 'JFK', 'LAX', 'SFO'}, 'Unexpected real-data origins')
    require((raw.weather_age_minutes.between(0, 360)).all(), 'Weather freshness limit violated')
    frame = with_availability(_prepare(raw))
    nominal_train, nominal_validation, test, nominal_split = _split(frame)
    training, train_removed = purge_dates(nominal_train, nominal_validation)
    validation, val_removed = purge_dates(nominal_validation, test)
    ensure_boundary(training, validation)
    for part in (training, validation, test):
        require(part.is_delayed.nunique() == 2, 'Each effective partition needs both target classes')
    manifest = {'experiment_id': experiment_id, 'protocol_version': PROTOCOL,
        'created_at_utc': datetime.now(timezone.utc).isoformat(), 'dataset_sha256': observed['sha256'],
        'dataset_path': str(data_path), 'label_availability_policy': POLICY, 'seed': SEED,
        'nominal_split': nominal_split, 'training': provenance(training),
        'validation': provenance(validation), 'test': provenance(test),
        'excluded_training_dates': sorted(train_removed.flight_date.unique().tolist()),
        'excluded_validation_dates': sorted(val_removed.flight_date.unique().tolist()),
        'excluded_training_rows': len(train_removed), 'excluded_validation_rows': len(val_removed),
        'test_used_for_selection': False, 'refit_after_threshold_selection': False,
        'test_status': 'previously inspected historical test; not independent external validation',
        'python': platform.python_version(),
        'versions': {name: __import__('importlib.metadata', fromlist=['version']).version(name)
                     for name in ['pandas', 'numpy', 'scikit-learn', 'imbalanced-learn', 'xgboost', 'lightgbm', 'joblib']},
        'source_code_sha256': {str(p): sha256(p.read_bytes()) for p in
            [Path(__file__), Path('src/real_data/train.py'), Path('src/real_data/integrity.py')]}}
    write_json(output / 'protocol_plan.json', manifest)
    snapshot = output / 'source_snapshot'
    snapshot.mkdir()
    for original in manifest['source_code_sha256']:
        with (snapshot / Path(original).name).open('xb') as stream:
            stream.write(Path(original).read_bytes())
    membership = pd.concat([training.assign(role='training'), validation.assign(role='validation'),
        test.assign(role='test'), train_removed.assign(role='embargo_excluded_training'),
        val_removed.assign(role='embargo_excluded_validation')])
    write_csv(output / 'partition_membership.csv', membership[['flight_id', 'flight_date',
        'prediction_timestamp_utc', 'assumed_label_available_utc', 'role']])
    candidates = []
    for system, weather in [('flight_only', []), ('flight_plus_weather', WEATHER_NUM)]:
        numeric = FLIGHT_NUM + weather
        for name, estimator, parameters in _models():
            print(f'Tuning and full-training fit: {system} / {name}', flush=True)
            candidate = fit_candidate(name, system, candidate_pipeline(name, numeric, FLIGHT_CAT, estimator),
                parameters, training, validation, numeric, FLIGHT_CAT)
            candidates.append(candidate)
            print(f'Frozen: validation F1={candidate.validation_metrics["f1"]:.6f}; threshold={candidate.threshold:.2f}', flush=True)
    winners = {system: select_winner([c for c in candidates if c.system == system])
               for system in ['flight_only', 'flight_plus_weather']}
    manifest['selected_models'] = {system: {'model_family': c.model_family,
        'threshold': c.threshold, 'fitted_model_identity': c.state_sha256}
        for system, c in winners.items()}
    # Persist selection before any final-test predictions or scores are generated.
    write_json(output / 'frozen_selection.json', manifest['selected_models'])
    rows, artifacts = [], {}
    for number, candidate in enumerate(candidates):
        require(sha256(candidate.pipeline_payload) == candidate.state_sha256, 'Frozen snapshot mutated')
        frozen = joblib.load(io.BytesIO(candidate.pipeline_payload))
        probability = frozen.predict_proba(test[candidate.numeric + candidate.categorical + META])[:, 1]
        metrics = _metrics(test.is_delayed, probability, candidate.threshold)
        key = f'{candidate.system}_{candidate.model_family.lower().replace(" ", "_")}'
        row = {'model': candidate.model_family, 'system': candidate.system,
               'selected': winners[candidate.system] is candidate, 'threshold': candidate.threshold,
               'validation_f1': candidate.validation_metrics['f1'],
               'validation_brier_score': candidate.validation_metrics['brier_score'], **metrics}
        rows.append(row)
        write_csv(output / f'{key}_test_predictions.csv', pd.DataFrame({'flight_id': test.flight_id,
            'is_delayed': test.is_delayed, 'delay_probability': probability,
            'prediction': (probability >= candidate.threshold).astype(int)}))
        write_csv(output / f'{key}_validation_predictions.csv', pd.DataFrame({'flight_id': validation.flight_id,
            'is_delayed': validation.is_delayed, 'delay_probability': candidate.validation_probabilities}))
        metadata = {'experiment_id': experiment_id, 'protocol_version': PROTOCOL,
            'version': PROTOCOL, 'model_family': candidate.model_family,
            'feature_configuration': candidate.system, 'dataset_sha256': observed['sha256'],
            'training_provenance': provenance(training), 'validation_provenance': provenance(validation),
            'training_start_date': provenance(training)['start_date'],
            'training_end_date': provenance(training)['end_date'], 'training_row_count': len(training),
            'validation_start_date': provenance(validation)['start_date'],
            'validation_end_date': provenance(validation)['end_date'], 'validation_row_count': len(validation),
            'dataset_max_date': str(pd.to_datetime(frame.flight_date).max().date()),
            'label_availability_policy': POLICY, 'test_metrics': metrics,
            'selected_threshold': candidate.threshold, 'refit_after_threshold_selection': False}
        path = output / f'{key}.joblib'
        artifacts[path.name] = export_frozen(candidate, path, metadata, validation)
        print(f'Export verified: {key}; test F1={metrics["f1"]:.6f}', flush=True)
    baseline = _majority_baseline_metrics(training.is_delayed.to_numpy(), validation.is_delayed.to_numpy(), test.is_delayed.to_numpy())
    rows.append({**baseline, 'selected': False})
    write_csv(output / 'model_comparison.csv', pd.DataFrame(rows))
    manifest['artifact_sha256'] = artifacts
    historical_after = historical_inventory()
    require(historical_before == historical_after, 'Historical artifacts changed during training')
    write_json(output / 'historical_preservation.json', {
        'unchanged': True, 'files_verified': len(historical_before),
        'before': historical_before, 'after': historical_after})
    manifest['completed_at_utc'] = datetime.now(timezone.utc).isoformat()
    manifest['status'] = 'completed; all ten frozen artifact reloads verified'
    write_json(output / 'experiment_manifest.json', manifest)
    print(f'Completed experiment: {output}', flush=True)
    return pd.DataFrame(rows), manifest


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-path', default='data/real/processed/flights_with_weather.csv')
    parser.add_argument('--out-dir', default=None)
    args = parser.parse_args()
    # Keep custom estimator pickle references importable outside this CLI process.
    from src.real_data.protocol_v2 import run as canonical_run
    canonical_run(args.data_path, args.out_dir)
