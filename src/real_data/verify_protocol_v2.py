"""Read-only acceptance checks for a completed frozen-model experiment."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.real_data.integrity import require, verify_csv
from src.real_data.protocol_v2 import (PROTOCOL, POLICY, META, ensure_boundary, load_frozen,
    historical_inventory, provenance, sha256, with_availability)
from src.real_data.train import _prepare, _metrics


def run(experiment_dir):
    directory = Path(experiment_dir)
    manifest = json.loads((directory / 'experiment_manifest.json').read_text())
    require(manifest['protocol_version'] == PROTOCOL, 'Unexpected training protocol')
    require(manifest['label_availability_policy'] == POLICY, 'Undeclared label availability policy')
    require(manifest['refit_after_threshold_selection'] is False, 'Refitting was not disabled')
    require(manifest['test_used_for_selection'] is False, 'Test selection was not disabled')
    before = json.loads((directory / 'historical_inventory_before.json').read_text())
    preservation = json.loads((directory / 'historical_preservation.json').read_text())
    require(before == preservation['before'] == preservation['after'] == historical_inventory(),
            'Historical artifact preservation verification failed')
    require(json.loads((directory / 'frozen_selection.json').read_text()) == manifest['selected_models'],
            'Persisted pre-test selection differs from completed manifest')
    contract = json.loads(Path('reports/results/real/dataset_integrity_contract.json').read_text())
    historical = Path('reports/results/real/experiment_manifest.json')
    require(sha256(historical.read_bytes()) == contract['historical_manifest_sha256'],
            'Historical manifest integrity mismatch')
    source = json.loads(Path('data/real/processed/source_manifest.json').read_text())
    for record in source['bts_archives'] + source['noaa_station_files'] + [source['noaa_station_history']]:
        require(sha256(Path(record['path']).read_bytes()) == record['sha256'],
                f"Raw source hash mismatch: {record['path']}")
    observed = verify_csv(manifest['dataset_path'], contract)
    require(observed['sha256'] == manifest['dataset_sha256'], 'Experiment dataset hash mismatch')
    frame = with_availability(_prepare(pd.read_csv(manifest['dataset_path'])))
    require(not frame.flight_id.duplicated().any() and not frame.isna().any().any(),
            'Cohort contains duplicate IDs or missing cells')
    require(frame.weather_age_minutes.between(0, 360).all(), 'Weather freshness policy violated')
    require(np.array_equal((frame.dep_delay_min >= 15).astype(int), frame.is_delayed), 'Target definition mismatch')
    membership = pd.read_csv(directory / 'partition_membership.csv')
    require(len(membership) == len(frame) and not membership.flight_id.duplicated().any(),
            'Partition membership loses or duplicates cohort records')
    roles = membership.set_index('flight_id').role
    require(set(roles.index) == set(frame.flight_id), 'Partition IDs differ from source cohort')
    partitions = {role: frame[frame.flight_id.map(roles).eq(role)]
                  for role in ['training', 'validation', 'test']}
    training, validation, test = (partitions[k] for k in ['training', 'validation', 'test'])
    ensure_boundary(training, validation)
    ensure_boundary(validation, test)
    for role, part in partitions.items():
        require(provenance(part) == manifest[role], f'{role} provenance mismatch')
    comparison = pd.read_csv(directory / 'model_comparison.csv')
    families = {'Logistic Regression', 'Random Forest', 'XGBoost', 'LightGBM', 'Stacking Ensemble'}
    require(len(manifest['artifact_sha256']) == 10, 'Expected all ten model artifacts')
    validated = []
    for name, digest in manifest['artifact_sha256'].items():
        path = directory / name
        require(sha256(path.read_bytes()) == digest, f'Artifact byte hash mismatch: {name}')
        artifact = load_frozen(path)
        required = {'experiment_id', 'protocol_version', 'model_family', 'feature_configuration',
                    'training_start_date', 'training_end_date', 'training_row_count',
                    'validation_start_date', 'validation_end_date', 'validation_row_count',
                    'selected_threshold', 'threshold_optimization_metric', 'best_params',
                    'dataset_sha256', 'fitted_model_identity', 'training_provenance',
                    'validation_provenance'}
        require(required.issubset(artifact), f'Missing artifact provenance: {sorted(required - artifact.keys())}')
        require(artifact['protocol_version'] == PROTOCOL, 'Artifact protocol mismatch')
        require(artifact['model_family'] == artifact['model_name'] and
                artifact['feature_configuration'] == artifact['system'], 'Artifact family/configuration mismatch')
        require(artifact['selected_threshold'] == artifact['threshold'], 'Artifact threshold provenance mismatch')
        require(artifact['experiment_id'] == manifest['experiment_id'], 'Artifact experiment ID mismatch')
        require(artifact['dataset_sha256'] == observed['sha256'], 'Artifact dataset mismatch')
        require(artifact['training_provenance'] == manifest['training'], 'Artifact fit provenance mismatch')
        require(artifact['validation_provenance'] == manifest['validation'], 'Artifact validation provenance mismatch')
        require(artifact['label_availability_policy'] == POLICY, 'Artifact temporal policy mismatch')
        for role in ['training', 'validation']:
            for suffix, field in [('start_date', 'start_date'), ('end_date', 'end_date'), ('row_count', 'rows')]:
                require(artifact[f'{role}_{suffix}'] == manifest[role][field], f'Artifact {role} {suffix} mismatch')
        row = comparison[(comparison.model == artifact['model_name']) & (comparison.system == artifact['system'])]
        require(len(row) == 1, 'Comparison row must uniquely identify artifact')
        row = row.iloc[0]
        require(np.isclose(row.threshold, artifact['threshold'], atol=1e-14, rtol=0), 'Threshold mismatch')
        require(np.isclose(row.validation_f1, artifact['validation_metrics']['f1'], atol=1e-12, rtol=0),
                'Validation selection F1 mismatch')
        require(np.isclose(row.validation_brier_score, artifact['validation_metrics']['brier_score'], atol=1e-12, rtol=0),
                'Validation selection Brier mismatch')
        key = path.stem
        for role, part in [('validation', validation), ('test', test)]:
            saved = pd.read_csv(directory / f'{key}_{role}_predictions.csv')
            require(saved.flight_id.tolist() == part.flight_id.tolist(), f'{role} prediction ordering mismatch')
            require(np.array_equal(saved.is_delayed, part.is_delayed), f'{role} target mismatch')
            probability = artifact['pipeline'].predict_proba(part[
                artifact['features_numeric'] + artifact['features_categorical'] + META])[:, 1]
            require(np.allclose(saved.delay_probability, probability, atol=1e-7, rtol=0),
                    f'{role} frozen probabilities not reproduced')
            metrics = _metrics(part.is_delayed, probability, artifact['threshold'])
            reference = artifact['validation_metrics'] if role == 'validation' else artifact['test_metrics']
            for field, value in metrics.items():
                require(np.isclose(value, reference[field], atol=1e-8, rtol=0), f'{role} metric mismatch: {field}')
                if role == 'test':
                    require(np.isclose(value, row[field], atol=1e-8, rtol=0), f'Comparison metric mismatch: {field}')
        validated.append((artifact['system'], artifact['model_name']))
    for system, selection in manifest['selected_models'].items():
        require({family for config, family in validated if config == system} == families,
                'Missing model family or feature configuration')
        candidates = comparison[(comparison.system == system) & comparison.model.isin(families)]
        best = candidates.sort_values(['validation_f1', 'validation_brier_score', 'model'],
                                     ascending=[False, True, True]).iloc[0]
        require(best.model == selection['model_family'], 'Winner differs from validation-only selection')
        flagged = candidates[candidates.selected.eq(True)]
        require(len(flagged) == 1 and flagged.iloc[0].model == best.model, 'Selected comparison flag mismatch')
        require(np.isclose(best.threshold, selection['threshold'], atol=1e-14, rtol=0), 'Selected threshold mismatch')
        selected_name = system + '_' + best.model.lower().replace(' ', '_') + '.joblib'
        require(load_frozen(directory / selected_name)['fitted_model_identity'] == selection['fitted_model_identity'],
                'Selected fitted model identity mismatch')
    return {'status': 'passed', 'protocol_version': PROTOCOL, 'experiment_id': manifest['experiment_id'],
            'verified_artifacts': len(validated), 'dataset_sha256': observed['sha256'],
            'temporal_validation': 'passed under declared availability assumption',
            'selection': 'validation only', 'refitting': False,
            'probabilities_and_metrics_reproduced': True, 'read_only': True,
            'raw_source_hashes_match': True,
            'acquisition_executed': False, 'live_server_checked': False}
