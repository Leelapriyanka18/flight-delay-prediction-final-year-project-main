"""Acceptance tests for the separately generated v2 experiment."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.prediction.predict import FlightDelayPredictor
from src.real_data.protocol_v2 import load_frozen, sha256

DIRECTORY = Path(os.environ.get('FLIGHT_EXPERIMENT_DIR',
    'reports/results/experiments/full-training-frozen-v2-20261106'))


@pytest.fixture
def completed_experiment():
    manifest = DIRECTORY / 'experiment_manifest.json'
    if not manifest.exists():
        pytest.skip('Versioned real training experiment has not completed')
    return json.loads(manifest.read_text())


def inventory():
    return {str(p): (sha256(p.read_bytes()), p.stat().st_mtime_ns)
            for root in ['data', 'models', 'reports']
            for p in Path(root).rglob('*') if p.is_file()}


def test_v2_gate_optimized_read_only(completed_experiment):
    before = inventory()
    result = subprocess.run([sys.executable, '-B', '-O', '-m', 'src.real_data.quality_gate',
        '--experiment-dir', str(DIRECTORY)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)
    assert output['status'] == 'passed'
    assert output['verified_artifacts'] == 10
    assert output['read_only'] is True
    assert output['refitting'] is False
    assert inventory() == before


@pytest.mark.parametrize('system', ['flight_only', 'flight_plus_weather'])
def test_selected_artifact_predictor_matches_frozen_probabilities(completed_experiment, system):
    selection = completed_experiment['selected_models'][system]
    name = system + '_' + selection['model_family'].lower().replace(' ', '_')
    path = DIRECTORY / (name + '.joblib')
    artifact = load_frozen(path)
    saved = pd.read_csv(DIRECTORY / (name + '_test_predictions.csv'))
    # One actual held-out row; no fitting or changes to the test set.
    source = pd.read_csv('data/real/processed/flights_with_weather.csv')
    row = source.set_index('flight_id').loc[saved.flight_id.iloc[0]].to_dict()
    predictor = FlightDelayPredictor(str(path))
    prediction = predictor.predict_single(row)
    assert prediction['delay_probability'] == pytest.approx(round(saved.delay_probability.iloc[0], 4))
    assert prediction['pred_class'] == int(saved.delay_probability.iloc[0] >= artifact['threshold'])
    assert prediction['decision_threshold'] == artifact['threshold']


def test_source_snapshot_matches_recorded_training_code(completed_experiment):
    for original, digest in completed_experiment['source_code_sha256'].items():
        name = Path(original).name
        assert sha256((DIRECTORY / 'source_snapshot' / name).read_bytes()) == digest


def test_test_cohort_matches_historical(completed_experiment):
    original = pd.read_csv('reports/results/real/paired_test_predictions.csv')
    new = pd.read_csv(DIRECTORY / 'flight_only_logistic_regression_test_predictions.csv')
    assert original.flight_id.tolist() == new.flight_id.tolist()
    assert np.array_equal(original.is_delayed, new.is_delayed)
