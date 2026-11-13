"""Small fixtures exercise orchestration; they are never written into real data."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline

from src.real_data.integrity import IntegrityError
from src.real_data.train import _models, _metrics, _threshold
from src.real_data.protocol_v2 import (META, PROTOCOL, StrictTemporalStacking,
    candidate_pipeline, ensure_boundary, export_frozen, fit_candidate, purge_dates,
    select_winner, serialized, sha256, temporal_folds, with_availability, load_frozen)

EVENTS = []


class TraceClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, bias=0.0):
        self.bias = bias

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.fit_ids_ = X.flight_id.tolist()
        self.fit_calls_ = getattr(self, 'fit_calls_', 0) + 1
        EVENTS.append(('fit', self.fit_ids_))
        return self

    def predict_proba(self, X):
        EVENTS.append(('predict', X.flight_id.tolist()))
        p = np.clip(.25 + .5 * X.value.to_numpy() + self.bias, .01, .99)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= .5).astype(int)


def fixture_frame(start='2024-01-01', days=60):
    dates = pd.date_range(start, periods=days)
    rows = []
    for day in dates:
        for hour in [8, 8, 12, 12, 16, 16, 20, 20]:
            i = len(rows)
            rows.append({'flight_id': f'{start}-{i}', 'flight_date': str(day.date()),
                         'prediction_timestamp_utc': day + pd.Timedelta(hours=hour),
                         'is_delayed': i % 2, 'value': float(i % 2), 'carrier': 'A' if i % 2 else 'B'})
    return with_availability(pd.DataFrame(rows))


@pytest.mark.parametrize('name', [name for name, _, _ in _models()])
@pytest.mark.parametrize('system', ['flight_only', 'flight_plus_weather'])
def test_same_fitted_state_through_threshold_and_reload(tmp_path, name, system):
    training, validation = fixture_frame(), fixture_frame('2024-03-05', 12)
    EVENTS.clear()
    candidate = fit_candidate(name, system, Pipeline([('model', TraceClassifier())]),
        {'model__bias': [0, .01]}, training, validation, ['value'], ['carrier'])
    full = ('fit', training.flight_id.tolist())
    predict = ('predict', validation.flight_id.tolist())
    assert EVENTS.count(full) == 1
    full_position = EVENTS.index(full)
    assert EVENTS.index(predict) > full_position
    assert all(event[0] != 'fit' for event in EVENTS[full_position + 1:])
    assert candidate.pipeline.named_steps['model'].fit_calls_ == 1
    path = tmp_path / 'frozen.joblib'
    export_frozen(candidate, path, {'protocol_version': PROTOCOL}, validation)
    artifact = load_frozen(path)
    assert artifact['fitted_model_identity'] == candidate.state_sha256
    assert sha256(artifact['pipeline_payload']) == candidate.state_sha256
    assert np.array_equal(artifact['pipeline'].predict_proba(validation)[:, 1], candidate.validation_probabilities)
    assert all(event[0] != 'fit' for event in EVENTS[full_position + 1:])
    # Test labels are never accepted by fit_candidate or select_winner.
    import inspect
    assert not any('test' in key for key in inspect.signature(fit_candidate).parameters)


def test_test_score_reversal_cannot_change_validation_winner():
    from types import SimpleNamespace
    validation_winner = SimpleNamespace(model_family='A',
        validation_metrics={'f1': .8, 'brier_score': .1})
    test_favorite = SimpleNamespace(model_family='B',
        validation_metrics={'f1': .7, 'brier_score': .1})
    candidates = [test_favorite, validation_winner]
    first = np.array([0, 0, 1, 1])
    reverse = 1 - first
    for test_labels in (first, reverse):
        # Which candidate has higher test F1 reverses; selection stays frozen.
        validation_winner.test_metrics = _metrics(test_labels, np.array([.1, .1, .9, .9]), .5)
        test_favorite.test_metrics = _metrics(test_labels, np.array([.9, .9, .1, .1]), .5)
        assert select_winner(candidates) is validation_winner


def test_threshold_boundary_and_tie_policy():
    p = np.array([.209999, .21, .210001])
    metrics = _metrics(np.array([0, 1, 1]), p, .21)
    assert metrics['false_positives'] == 0
    assert metrics['true_positives'] == 2
    assert _threshold(np.array([0, 0]), np.array([.1, .1])) == .5


def test_embargo_purges_entire_dates():
    fit = fixture_frame(days=10)
    evaluation = fixture_frame('2024-01-11', 3)
    with pytest.raises(IntegrityError, match='embargo'):
        ensure_boundary(fit, evaluation)
    kept, removed = purge_dates(fit, evaluation)
    ensure_boundary(kept, evaluation)
    assert set(kept.flight_date).isdisjoint(removed.flight_date)
    assert len(kept) + len(removed) == len(fit)


def test_temporal_folds_group_dates_and_equal_timestamps():
    frame = fixture_frame()
    for a, b in temporal_folds(frame):
        fit, evaluation = frame.iloc[a], frame.iloc[b]
        ensure_boundary(fit, evaluation)
        assert set(fit.prediction_timestamp_utc).isdisjoint(evaluation.prediction_timestamp_utc)
    stack = StrictTemporalStacking([('trace', TraceClassifier())]).fit(frame, frame.is_delayed)
    for fold in stack.fold_provenance_:
        assert fold['fit']['max_assumed_label_available_utc'] < fold['evaluation']['min_prediction_utc']


@pytest.mark.parametrize('name,estimator,params', _models())
@pytest.mark.parametrize('system', ['flight_only', 'flight_plus_weather'])
def test_real_family_pipeline_and_reload(tmp_path, name, estimator, params, system):
    training, validation = fixture_frame(), fixture_frame('2024-03-05', 12)
    numeric = ['value']
    if system == 'flight_plus_weather':
        for frame in (training, validation):
            frame['temperature_c'] = 18.0 + frame.value
        numeric = numeric + ['temperature_c']
    pipeline = candidate_pipeline(name, numeric, ['carrier'], estimator)
    candidate = fit_candidate(name, system, pipeline, params, training, validation, numeric, ['carrier'])
    path = tmp_path / 'family.joblib'
    export_frozen(candidate, path, {}, validation)
    reloaded = load_frozen(path)['pipeline']
    assert np.array_equal(reloaded.predict_proba(validation[numeric + ['carrier']])[:, 1],
                          candidate.validation_probabilities)
    assert candidate.pipeline.classes_.tolist() == [0, 1]


def test_existing_output_directory_rejected(tmp_path):
    from src.real_data.protocol_v2 import run
    with pytest.raises(FileExistsError):
        run(out_dir=tmp_path)


def test_missing_temporal_data_fails_closed():
    frame = fixture_frame()
    frame.loc[0, 'prediction_timestamp_utc'] = pd.NaT
    with pytest.raises(IntegrityError, match='requires prediction timestamps'):
        with_availability(frame)


def test_historical_inventory_covers_contract_models_and_predictions():
    from src.real_data.protocol_v2 import historical_inventory
    files = {Path(path).as_posix() for path in historical_inventory()}
    assert 'reports/results/real/dataset_integrity_contract.json' in files
    assert 'reports/results/real/paired_test_predictions.csv' in files
    assert 'models/real_flight_weather.joblib' in files


def test_legacy_output_path_disabled():
    from src.real_data.train import run
    with pytest.raises(ValueError, match='disabled'):
        run(model_path='models/real_flight_weather.joblib')


def test_historical_artifact_inventory_unchanged():
    import hashlib
    root = Path('reports/results/real')
    contract = json.loads((root / 'dataset_integrity_contract.json').read_text())
    assert hashlib.sha256((root / 'experiment_manifest.json').read_bytes()).hexdigest() == contract['historical_manifest_sha256']
    expected = {
        'real_flight_weather.joblib': '0e3866bcdb1c220f006e83b6b2f7d6228cc52460315dfa68607be4d6b1dcea6b',
        'real_flight_only.joblib': '27902647be6b4798aa3f2b5589f8d1ca289555dc7ff9bfc1a6e6b485c1e6ea48',
        'proposed_model.joblib': 'c359200f1f430e2f221a992bef3aa684e1d19a9a1af149aacf1f683d2912c5b9'}
    for name, digest in expected.items():
        assert hashlib.sha256((Path('models') / name).read_bytes()).hexdigest() == digest
