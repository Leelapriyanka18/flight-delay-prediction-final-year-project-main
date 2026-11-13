"""Regression coverage for activating the saved corrected weather model."""
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.feature_engineering.pipeline import add_temporal_features
from src.prediction.model_sources import (
    CORRECTED_MODEL, CORRECTED_MANIFEST, CORRECTED_EXPERIMENT,
    MODEL_SOURCES, DEFAULT_SOURCE, HISTORICAL_SOURCE,
)
from src.prediction.predict import FlightDelayPredictor, ModelCompatibilityError


@pytest.fixture(scope='module')
def corrected():
    return FlightDelayPredictor(str(CORRECTED_MODEL), CORRECTED_MANIFEST)


def test_default_and_legacy_sources(corrected):
    assert next(iter(MODEL_SOURCES)) == DEFAULT_SOURCE
    assert corrected.model_name == 'LightGBM'
    assert corrected.model_configuration == 'flight_plus_weather'
    assert corrected.model_version == 'full-training-frozen-v2'
    assert corrected.threshold == corrected.artifact['threshold'] == pytest.approx(.23)
    assert len(corrected.num_cols + corrected.cat_cols) == 17
    legacy = FlightDelayPredictor(str(MODEL_SOURCES[HISTORICAL_SOURCE]))
    assert legacy.model_name == 'XGBoost'
    assert legacy.threshold == pytest.approx(.21)


def test_known_evaluation_rows_match_saved_outputs_and_both_classes(corrected):
    saved = pd.read_csv(CORRECTED_EXPERIMENT / 'flight_plus_weather_lightgbm_test_predictions.csv')
    # Include both outcomes, low/high probabilities and rows near the threshold.
    selected = pd.concat([
        saved.nsmallest(3, 'delay_probability'), saved.nlargest(3, 'delay_probability'),
        saved.assign(distance=(saved.delay_probability - corrected.threshold).abs()).nsmallest(6, 'distance'),
    ]).drop_duplicates('flight_id')
    source = pd.read_csv('data/real/processed/flights_with_weather.csv').set_index('flight_id')
    rows = source.loc[selected.flight_id].reset_index()
    features = add_temporal_features(rows)[corrected.num_cols + corrected.cat_cols]
    actual = corrected.model.predict_proba(features)[:, 1]
    np.testing.assert_allclose(actual, selected.delay_probability, rtol=0, atol=1e-12)
    outcomes = set()
    for (_, row), probability in zip(rows.iterrows(), selected.delay_probability):
        result = corrected.predict_single(row.to_dict())
        assert result['delay_probability'] == round(float(probability), 4)
        assert result['pred_class'] == int(probability >= corrected.artifact['threshold'])
        outcomes.add(result['prediction'])
    assert outcomes == {'DELAYED', 'ON TIME'}


def test_manifest_rejects_changed_artifact_before_deserialization(tmp_path, monkeypatch):
    corrupt = tmp_path / CORRECTED_MODEL.name
    corrupt.write_bytes(b'corrupt artifact')
    def must_not_load(*args, **kwargs):
        pytest.fail('Hash mismatch must be rejected before deserialization')
    monkeypatch.setattr(joblib, 'load', must_not_load)
    with pytest.raises(ModelCompatibilityError, match='integrity mismatch'):
        FlightDelayPredictor(str(corrupt), CORRECTED_MANIFEST)


def test_frozen_payload_integrity_is_still_checked(tmp_path):
    artifact = joblib.load(CORRECTED_MODEL)
    artifact['pipeline_payload'] += b'changed'
    changed = tmp_path / CORRECTED_MODEL.name
    joblib.dump(artifact, changed)
    manifest = json.loads(CORRECTED_MANIFEST.read_text())
    manifest['artifact_sha256'][changed.name] = hashlib.sha256(changed.read_bytes()).hexdigest()
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(manifest))
    with pytest.raises(ModelCompatibilityError, match='payload integrity mismatch'):
        FlightDelayPredictor(str(changed), path)


def test_missing_manifest_fails_closed(tmp_path):
    with pytest.raises(FileNotFoundError, match='verification manifest'):
        FlightDelayPredictor(str(CORRECTED_MODEL), tmp_path / 'missing.json')


def test_exact_threshold_boundary_uses_saved_threshold(corrected, monkeypatch):
    source = pd.read_csv('data/real/processed/flights_with_weather.csv', nrows=1).iloc[0].to_dict()
    threshold = corrected.artifact['threshold']
    for probability, expected in [(np.nextafter(threshold, 0), 0), (threshold, 1),
                                  (np.nextafter(threshold, 1), 1)]:
        monkeypatch.setattr(corrected.model, 'predict_proba',
                            lambda frame, p=probability: np.array([[1 - p, p]]))
        assert corrected.predict_single(source)['pred_class'] == expected
