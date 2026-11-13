"""Unit fixtures are synthetic test cases, never later-period research evidence."""
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest

from src.real_data import acquire
from src.real_data.later_period import load_later_data, evaluate_frame, coverage, sha, acquire_q2, download_bts
from src.real_data.protocol_v2 import load_frozen
from src.real_data.train import _prepare
from src.prediction.model_sources import CORRECTED_EXPERIMENT


@pytest.fixture
def unit_frame():
    # Shift known rows only to exercise validation and inference in unit tests.
    # This fixture is not written to the actual external-study directories.
    frame = pd.read_csv('data/real/processed/flights_with_weather.csv', nrows=150)
    frame['flight_date'] = '2024-04-02'
    frame['prediction_timestamp_utc'] = pd.Timestamp('2024-04-02 12:00:00')
    frame['weather_timestamp_utc'] = pd.Timestamp('2024-04-02 11:00:00')
    frame['weather_age_minutes'] = 60.
    return _prepare(frame)


def make_dataset(tmp_path, frame):
    processed = tmp_path / 'processed'; processed.mkdir()
    path = processed / 'flights_with_weather.csv'
    frame.to_csv(path, index=False)
    stations = {a: str(frame.loc[frame.origin_airport.eq(a), 'station_id'].iloc[0]) for a in frame.origin_airport.unique()}
    manifest = {'processed_sha256': {path.name: sha(path)}, 'sources': [], 'stations': stations}
    (processed / 'source_manifest.json').write_text(json.dumps(manifest))
    return tmp_path


def test_later_data_loads_valid_period_and_original_target(tmp_path, unit_frame):
    directory = make_dataset(tmp_path, unit_frame)
    frame, _ = load_later_data(directory, {'test': {'end_date': '2024-03-31'}})
    assert len(frame) == len(unit_frame)
    assert frame.flight_date.min() == '2024-04-02'
    assert np.array_equal(frame.is_delayed, (frame.dep_delay_min >= 15).astype(int))


@pytest.mark.parametrize('field,value', [('flight_date', '2024-03-31'), ('flight_date', '2024-07-01'),
    ('origin_airport', 'MIA'), ('is_delayed', 7), ('weather_age_minutes', 400),
    ('scheduled_dep_hour', 24), ('distance_km', -1), ('carrier', None),
    ('weather_timestamp_utc', pd.Timestamp('2024-04-02 13:00:00'))])
def test_later_data_rejects_invalid_inputs(tmp_path, unit_frame, field, value):
    unit_frame.loc[0, field] = value
    directory = make_dataset(tmp_path, unit_frame)
    with pytest.raises((ValueError, AssertionError)):
        load_later_data(directory, {'test': {'end_date': '2024-03-31'}})


def test_changed_later_csv_rejected(tmp_path, unit_frame):
    directory = make_dataset(tmp_path, unit_frame)
    with (directory / 'processed/flights_with_weather.csv').open('a') as stream:
        stream.write('\n')
    with pytest.raises(ValueError, match='hash mismatch'):
        load_later_data(directory, {'test': {'end_date': '2024-03-31'}})


def test_inference_uses_frozen_thresholds_and_never_fits(unit_frame, monkeypatch):
    artifacts = {s: load_frozen(CORRECTED_EXPERIMENT / f'{s}_lightgbm.joblib')
                 for s in ['flight_only', 'flight_plus_weather']}
    def forbidden(*args, **kwargs):
        pytest.fail('External evaluation must never fit or resample')
    unit_frame.loc[0, 'carrier'] = 'UNSEEN'
    for artifact in artifacts.values():
        for step in artifact['pipeline'].named_steps.values():
            for name in ['fit', 'fit_transform', 'fit_resample']:
                if hasattr(step, name):
                    monkeypatch.setattr(step, name, forbidden)
    summary, groups, predictions, unseen = evaluate_frame(unit_frame, artifacts, minimum_group_rows=1000)
    assert len(summary) == 2
    assert groups.status.eq('insufficient_group_sample').all()
    for system, pred in predictions.items():
        threshold = artifacts[system]['threshold']
        assert np.array_equal(pred.prediction, (pred.delay_probability >= threshold).astype(int))
        row = summary[summary.system == system].iloc[0]
        assert row.tn + row.fp + row.fn + row.tp == len(unit_frame)
        assert row.threshold == threshold
    assert any(r['feature'] == 'carrier' and r['rows'] == 1 for r in unseen)


def test_coverage_retains_unmatched_denominator(unit_frame):
    joined = unit_frame.iloc[:50]
    table = coverage(unit_frame, joined)
    monthly = table[table.grouping.eq('month')].iloc[0]
    assert monthly.candidates == 150 and monthly.matched == 50
    assert monthly.coverage == pytest.approx(1 / 3)


def test_period_aware_bts_cleaning_and_unit_conversion(tmp_path, monkeypatch):
    raw = tmp_path / 'raw/bts'; raw.mkdir(parents=True)
    rows = pd.DataFrame({'FlightDate': ['2024-04-02', '2024-04-03', '2024-03-31', '2024-04-02'],
        'Reporting_Airline': ['AA'] * 4, 'Origin': ['ATL'] * 4, 'Dest': ['LAX'] * 4,
        'CRSDepTime': [800, 1900, 800, 2560], 'CRSArrTime': [1000] * 4,
        'DepDelay': [14, 15, 15, 15], 'Distance': [100] * 4, 'CRSElapsedTime': [120] * 4})
    archive = raw / 'bts_2024_04.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('flights.csv', rows.to_csv(index=False))
    monkeypatch.setattr(acquire, '_download', lambda url, path: path)
    result = acquire.acquire_flights(str(tmp_path / 'raw'), periods=[(2024, 4)], processed_dir=str(tmp_path / 'processed'),
                                    date_start='2024-04-01', date_end='2024-07-01', id_prefix='TEST-Q2')
    assert len(result) == 2
    assert result.is_delayed.tolist() == [0, 1]
    assert result.distance_km.tolist() == pytest.approx([160.9344] * 2)
    assert result.prediction_timestamp_utc.iloc[0] == pd.Timestamp('2024-04-02 11:00')
    assert result.flight_id.str.startswith('TEST-Q2').all()
    with pytest.raises(ValueError, match='separate processed_dir'):
        acquire.acquire_flights(periods=[(2024, 4)])


def test_weather_utc_buffer_includes_july_boundary(tmp_path, monkeypatch):
    raw = tmp_path / 'raw/noaa'; raw.mkdir(parents=True)
    frame = pd.DataFrame({'DATE': ['2024-03-30T12:00:00', '2024-04-01T00:00:00', '2024-07-01T06:00:00'],
        'TMP': ['+0200,1'] * 3, 'DEW': ['+0100,1'] * 3, 'WND': ['180,1,N,0010,1'] * 3,
        'VIS': ['016093,5,N,5'] * 3})
    frame.to_csv(raw / 'station_2024.csv', index=False)
    monkeypatch.setattr(acquire, '_download', lambda url, path: path)
    result = acquire.acquire_weather({'ATL': 'station'}, output_dir=str(tmp_path / 'raw'),
        processed_dir=str(tmp_path / 'processed'), date_start='2024-03-31', date_end='2024-07-02')
    assert len(result) == 2
    assert result.weather_timestamp_utc.max() == pd.Timestamp('2024-07-01 06:00:00')
    assert result.wind_speed_kmh.tolist() == pytest.approx([3.6, 3.6])


def test_download_system_trust_fallback_keeps_tls_verification(tmp_path, monkeypatch):
    import io
    import requests
    def ssl_error(*args, **kwargs):
        raise requests.exceptions.SSLError('certifi unavailable')
    monkeypatch.setattr(acquire.requests, 'get', ssl_error)
    calls = []
    def trusted_open(url, **kwargs):
        calls.append(kwargs)
        return io.BytesIO(b'official bytes fixture')
    monkeypatch.setattr(acquire.urllib.request, 'urlopen', trusted_open)
    destination = tmp_path / 'source.zip'
    acquire._download('https://official.example/source.zip', destination)
    assert destination.read_bytes() == b'official bytes fixture'
    assert calls == [{'timeout': 180}]
    assert not destination.with_suffix('.zip.part').exists()


def test_ranged_download_checks_boundaries_and_assembles_zip(tmp_path, monkeypatch):
    import io
    import re
    import src.real_data.later_period as module
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, 'w') as z:
        z.writestr('fixture.csv', 'a,b\n1,2\n')
    content = payload.getvalue()
    class Response(io.BytesIO):
        status = 206
        def __init__(self, start, end):
            super().__init__(content[start:end + 1])
            self.headers = {'Content-Range': f'bytes {start}-{end}/{len(content)}'}
    def ranged(request, **kwargs):
        assert kwargs == {'timeout': 30}
        start, end = map(int, re.search(r'bytes=(\d+)-(\d+)', request.get_header('Range')).groups())
        return Response(start, min(end, len(content) - 1))
    monkeypatch.setattr(module.urllib.request, 'urlopen', ranged)
    destination = tmp_path / 'archive.zip'
    download_bts('https://official.example/fixture.zip', destination, chunk_bytes=19, workers=2)
    assert destination.read_bytes() == content
    assert zipfile.ZipFile(destination).read('fixture.csv') == b'a,b\n1,2\n'
    assert not destination.with_suffix('.zip.part').exists()


def test_ranged_download_rejects_wrong_offsets(tmp_path, monkeypatch):
    import io
    import src.real_data.later_period as module
    class Response(io.BytesIO):
        status = 206
        headers = {'Content-Range': 'bytes 1-9/10'}
    monkeypatch.setattr(module.urllib.request, 'urlopen', lambda *args, **kwargs: Response(b'123456789'))
    destination = tmp_path / 'archive.zip'
    with pytest.raises(ValueError, match='range/size'):
        download_bts('https://official.example/fixture.zip', destination, chunk_bytes=10)
    assert not destination.exists()


def test_acquisition_failure_is_explicit_and_produces_no_scores(tmp_path, monkeypatch):
    import src.real_data.later_period as module
    def unavailable(*args, **kwargs):
        raise OSError('test network failure')
    monkeypatch.setattr(module, 'download_bts', unavailable)
    monkeypatch.setattr(acquire, '_download', unavailable)
    status = acquire_q2(tmp_path / 'external', local_raw=tmp_path / 'empty-cache')
    assert status['status'] == 'blocked'
    assert len(status['failures']) == 9
    assert status['no_data_fabricated'] is True
    assert not (tmp_path / 'external/processed/flights_with_weather.csv').exists()


def test_actual_q2_evaluation_matches_independent_metrics_and_frozen_predictions():
    """Verify real official-source results when the acquired cohort is present."""
    from src.prediction.model_sources import ROOT
    from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, brier_score_loss
    directory = ROOT / 'reports/results/external-q2-2024-frozen-v2-final'
    if not (directory / 'evaluation_manifest.json').exists():
        pytest.skip('Official-source Q2 evaluation is not present; unit pipeline tests still run')
    manifest = json.loads((directory / 'evaluation_manifest.json').read_text())
    original = json.loads((CORRECTED_EXPERIMENT / 'experiment_manifest.json').read_text())
    frame, source = load_later_data(ROOT / 'data/real/q2_2024', original)
    assert manifest['rows'] == source['matched_flights'] == len(frame)
    assert manifest['models_refit'] is False and manifest['thresholds_selected_on_external'] is False
    assert manifest['original_experiment_unchanged'] is True
    metrics_table = pd.read_csv(directory / 'external_metrics.csv').set_index('system')
    for system in ['flight_only', 'flight_plus_weather']:
        saved = pd.read_csv(directory / f'{system}_external_predictions.csv')
        assert saved.flight_id.tolist() == frame.flight_id.tolist()
        assert np.array_equal(saved.is_delayed, frame.is_delayed)
        row = metrics_table.loc[system]
        threshold = original['selected_models'][system]['threshold']
        assert row.threshold == pytest.approx(threshold)
        y, p = saved.is_delayed.to_numpy(), saved.delay_probability.to_numpy()
        pred = p >= threshold
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        assert [row.tn, row.fp, row.fn, row.tp] == [tn, fp, fn, tp]
        assert tn + fp + fn + tp == len(frame)
        for name, expected in {'accuracy': accuracy_score(y, pred), 'precision': precision_score(y, pred),
            'recall': recall_score(y, pred), 'f1': f1_score(y, pred), 'specificity': tn / (tn + fp),
            'roc_auc': roc_auc_score(y, p), 'pr_auc': average_precision_score(y, p), 'brier_score': brier_score_loss(y, p)}.items():
            assert row[name] == pytest.approx(expected, abs=1e-12)
        artifact = load_frozen(CORRECTED_EXPERIMENT / f'{system}_lightgbm.joblib')
        cols = artifact['features_numeric'] + artifact['features_categorical']
        probability = artifact['pipeline'].predict_proba(frame.iloc[:12][cols])[:, 1]
        np.testing.assert_allclose(probability, p[:12], rtol=0, atol=1e-12)
    groups = pd.read_csv(directory / 'monthly_airport_metrics.csv')
    assert groups[groups.grouping.eq('month')].shape[0] == 6
    assert groups[groups.grouping.eq('origin_airport')].shape[0] == 12
    assert groups.status.eq('evaluated').all()
    lines = (directory / 'REPORT.md').read_text().splitlines()
    header = next(line for line in lines if line.startswith('| System | Threshold'))
    values = next(line for line in lines if line.startswith('| flight_plus_weather |'))
    mapping = dict(zip([x.strip() for x in header.split('|')[1:-1]], [x.strip() for x in values.split('|')[1:-1]]))
    assert float(mapping['F1']) == pytest.approx(metrics_table.loc['flight_plus_weather', 'f1'], abs=5e-5)
    assert float(mapping['Specificity']) == pytest.approx(metrics_table.loc['flight_plus_weather', 'specificity'], abs=5e-5)
    for name, digest in manifest['original_experiment_sha256'].items():
        assert sha(CORRECTED_EXPERIMENT / name) == digest
