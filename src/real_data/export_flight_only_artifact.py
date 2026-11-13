"""Read a frozen flight-only artifact; standalone refitting is prohibited."""
import json
from pathlib import Path
import joblib
from src.real_data.integrity import require
from src.real_data.protocol_v2 import PROTOCOL, sha256, load_frozen


def run(experiment_dir):
    directory = Path(experiment_dir)
    manifest = json.loads((directory / 'experiment_manifest.json').read_text())
    require(manifest['protocol_version'] == PROTOCOL, 'Expected corrected protocol experiment')
    selected = manifest['selected_models']['flight_only']
    name = 'flight_only_' + selected['model_family'].lower().replace(' ', '_') + '.joblib'
    path = directory / name
    require(sha256(path.read_bytes()) == manifest['artifact_sha256'][name], 'Frozen artifact hash mismatch')
    artifact = load_frozen(path)
    require(sha256(artifact['pipeline_payload']) == selected['fitted_model_identity'], 'Fitted state mismatch')
    return artifact


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment_dir')
    args = parser.parse_args()
    artifact = run(args.experiment_dir)
    print(f"Verified frozen {artifact['model_name']}; threshold={artifact['threshold']:.2f}. No refit or write performed.")
