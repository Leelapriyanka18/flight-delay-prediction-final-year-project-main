"""Deployment-contract checks and actual local HTTP smoke verification."""
import hashlib
import json
from pathlib import Path

import joblib
import pytest

from scripts.verify_project import docker_static, context_included, environment
from src.prediction.model_sources import CORRECTED_MODEL, CORRECTED_MANIFEST
from src.prediction.predict import FlightDelayPredictor, ModelCompatibilityError
from src.real_data.streamlit_smoke import run


def test_active_environment_matches_all_pinned_direct_dependencies():
    report = environment()
    assert report['all_pins_match'], report
    assert report['dependencies_installed_or_changed'] is False


def test_docker_required_runtime_and_artifacts_are_in_build_context():
    report = docker_static()
    assert report['status'] == 'passed', report
    assert report['native_openmp_runtime_declared']
    assert report['build_time_artifact_and_comparison_check_declared']
    assert report['port_8501_declared'] and report['health_endpoint_declared']
    assert report['image_execution_verified'] is False


def test_docker_context_excludes_research_but_keeps_selected_evidence():
    patterns = Path('.dockerignore').read_text().splitlines()
    assert not context_included('data/real/q2_2024/processed/flights.csv', patterns)
    assert context_included('data/real/q2_2024/raw/bts/bts_2024_04.zip', patterns)
    assert not context_included('reports/results/external-q2-2024-frozen-v2-final/REPORT.md', patterns)
    assert not context_included('reports/research/analysis.csv', patterns)
    prefix = 'reports/results/experiments/full-training-frozen-v2-20261106-run02/'
    assert context_included(prefix + 'flight_plus_weather_lightgbm.joblib', patterns)
    assert context_included(prefix + 'flight_only_lightgbm_test_predictions.csv', patterns)
    assert not context_included(prefix + 'flight_plus_weather_random_forest.joblib', patterns)
    assert context_included('models/proposed_model.joblib', patterns)


def test_live_smoke_preserves_saved_historical_report(tmp_path):
    historical = Path('reports/results/real/streamlit_server_smoke.json')
    before = (historical.read_bytes(), historical.stat().st_mtime_ns)
    result = run(output_path=tmp_path / 'smoke.json', log_path=tmp_path / 'server.log')
    assert result['status'] == 'passed'
    assert result['health_response'] == 'ok' and result['root_http_status'] == 200
    assert result['server_stopped_after_check']
    assert (historical.read_bytes(), historical.stat().st_mtime_ns) == before
    assert json.loads((tmp_path / 'smoke.json').read_text())['status'] == 'passed'
    assert 'Traceback' not in (tmp_path / 'server.log').read_text()
    with pytest.raises(FileExistsError):
        run(output_path=tmp_path / 'smoke.json')


def test_smoke_does_not_write_report_unless_requested():
    historical = Path('reports/results/real/streamlit_server_smoke.json')
    before = (historical.read_bytes(), historical.stat().st_mtime_ns)
    assert run()['status'] == 'passed'
    assert (historical.read_bytes(), historical.stat().st_mtime_ns) == before


def altered_artifact(tmp_path, change):
    artifact = joblib.load(CORRECTED_MODEL)
    change(artifact)
    path = tmp_path / CORRECTED_MODEL.name
    joblib.dump(artifact, path)
    manifest = json.loads(CORRECTED_MANIFEST.read_text())
    manifest['artifact_sha256'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata = tmp_path / 'manifest.json'
    metadata.write_text(json.dumps(manifest))
    return path, metadata


def test_frozen_payload_corruption_has_a_clear_error(tmp_path):
    def corrupt(artifact):
        artifact['pipeline_payload'] = b'\x00invalid pickle with an intentionally matching payload hash'
        artifact['fitted_model_identity'] = hashlib.sha256(artifact['pipeline_payload']).hexdigest()
    path, manifest = altered_artifact(tmp_path, corrupt)
    with pytest.raises(ValueError, match='payload is unreadable or corrupt'):
        FlightDelayPredictor(str(path), manifest)


def test_incomplete_manifest_selection_has_a_clear_error(tmp_path):
    path, metadata = altered_artifact(tmp_path, lambda artifact: None)
    manifest = json.loads(metadata.read_text())
    del manifest['selected_models']
    metadata.write_text(json.dumps(manifest))
    with pytest.raises(ModelCompatibilityError, match='manifest selection metadata'):
        FlightDelayPredictor(str(path), metadata)
