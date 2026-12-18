"""Run host, application, artifact and optional Docker verification without installs.

Run with the populated .venv interpreter, using a new output directory outside
data/models/reports so that verification never mutates saved research evidence.
"""
import argparse
from datetime import datetime, timezone
import fnmatch
import hashlib
import importlib.metadata
import json
import logging
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import time
import traceback
import uuid
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding='utf-8')


def inventory():
    return {str(path.relative_to(ROOT)): {'sha256': sha(path), 'mtime_ns': path.stat().st_mtime_ns}
            for name in ['data', 'models', 'reports'] for path in sorted((ROOT / name).rglob('*')) if path.is_file()}


def pins(path):
    result = {}
    for raw in Path(path).read_text().splitlines():
        line = raw.strip()
        if line.startswith('-r '):
            result.update(pins(Path(path).parent / line[3:].strip()))
        elif line and not line.startswith('#'):
            name, version = line.split('==')
            result[name] = version
    return result


def environment():
    packages = {}
    for name, expected in pins(ROOT / 'requirements-dev.txt').items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = None
        packages[name] = {'expected': expected, 'installed': actual, 'matches': actual == expected}
    return {'interpreter': sys.executable, 'python': sys.version, 'packages': packages,
            'all_pins_match': all(item['matches'] for item in packages.values()),
            'dependencies_installed_or_changed': False}


def context_included(relative, patterns):
    """Evaluate the simple anchored patterns used by this project's .dockerignore."""
    included = True
    relative = relative.replace('\\', '/')
    for line in patterns:
        if not line or line.startswith('#'):
            continue
        negate = line.startswith('!')
        pattern = line[1:] if negate else line
        if pattern.endswith('/'):
            prefix = pattern.rstrip('/')
            matches = fnmatch.fnmatchcase(relative, prefix) or any(
                fnmatch.fnmatchcase('/'.join(relative.split('/')[:i]), prefix)
                for i in range(1, len(relative.split('/'))))
        else:
            matches = fnmatch.fnmatchcase(relative, pattern)
        if matches:
            included = negate
    return included


def docker_static():
    from src.prediction.model_sources import CORRECTED_EXPERIMENT
    recipe = (ROOT / 'Dockerfile').read_text()
    patterns = (ROOT / '.dockerignore').read_text().splitlines()
    mapped, missing = {}, []
    for line in recipe.replace('\\\n', ' ').splitlines():
        if not line.startswith('COPY '):
            continue
        tokens = shlex.split(line)[1:]
        destination = tokens[-1].removeprefix('./')
        for source in tokens[:-1]:
            if "*" in source:
                files = list(ROOT.glob(source))
                if not files:
                    missing.append(source)
                for item in files:
                    relative = item.relative_to(ROOT).as_posix()
                    if context_included(relative, patterns):
                        mapped[(Path(destination) / item.name).as_posix()] = relative
                continue
            path = ROOT / source
            if not path.exists():
                missing.append(source)
                continue
            files = [path] if path.is_file() else [p for p in path.rglob('*') if p.is_file()]
            for item in files:
                relative = item.relative_to(ROOT).as_posix()
                if not context_included(relative, patterns):
                    continue
                if path.is_dir():
                    target = Path(destination) / item.relative_to(path)
                elif destination.endswith('/') or len(tokens[:-1]) > 1:
                    target = Path(destination) / item.name
                else:
                    target = Path(destination)
                mapped[target.as_posix()] = relative
    prefix = CORRECTED_EXPERIMENT.relative_to(ROOT).as_posix()
    required = ['requirements.txt', 'app/app.py', 'src/prediction/predict.py',
        'src/prediction/model_sources.py', 'src/evaluation/comparison.py', 'src/real_data/train.py',
        'src/real_data/protocol_v2.py', 'models/real_flight_weather.joblib', 'models/proposed_model.joblib']
    required += [prefix + '/' + name for name in ['flight_only_lightgbm.joblib', 'flight_plus_weather_lightgbm.joblib',
        'experiment_manifest.json', 'frozen_selection.json', 'model_comparison.csv', 'SHA256SUMS.txt',
        'flight_only_lightgbm_test_predictions.csv', 'flight_plus_weather_lightgbm_test_predictions.csv']]
    required += ['src/prediction/schedules.py', 'src/weather/automatic.py',
                 'reports/results/external-q2-2024-frozen-v2-final/external_metrics.csv']
    for folder, months in [('data/real', range(1,4)), ('data/real/q2_2024', range(4,7))]:
        required.append(folder + '/processed/weather.csv')
        required.extend(f'{folder}/raw/bts/bts_2024_{month:02d}.zip' for month in months)
    absent = [name for name in required if name not in mapped]
    return {'status': 'passed' if not missing and not absent else 'failed',
            'missing_copy_sources': missing, 'required_files_missing_from_mapping': absent,
            'required_files': {name: {'source': mapped.get(name), 'sha256': sha(ROOT / mapped[name]) if name in mapped else None}
                               for name in required},
            'native_openmp_runtime_declared': 'libgomp1' in recipe,
            'build_time_artifact_and_comparison_check_declared': 'r = load_comparison()' in recipe,
            'port_8501_declared': 'EXPOSE 8501' in recipe, 'health_endpoint_declared': '/_stcore/health' in recipe,
            'image_execution_verified': False}


def pages_and_faults(out):
    import joblib
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from unittest.mock import patch
    from src.prediction import model_sources as sources

    results = {'pages': [], 'faults': [], 'explicit_legacy_selection': []}
    handler = logging.FileHandler(out / 'application.log', encoding='utf-8')
    root_logger = logging.getLogger(); root_logger.addHandler(handler)
    try:
        st.cache_resource.clear()
        app = AppTest.from_file(ROOT / 'app/app.py', default_timeout=60).run()
        options = list(app.radio[0].options)
        for option in options:
            app.radio[0].set_value(option).run()
            if app.exception or app.error:
                raise AssertionError(f'Healthy page failed: {option}: {[str(x.value) for x in app.error]}')
            result = {'page': option, 'status': 'passed', 'exceptions': 0, 'errors': 0,
                      'warnings': [str(x.value) for x in app.warning]}
            if 'Predictor' in option:
                app.button[0].click().run()
                if app.exception or app.error or not any('PREDICTION: NO DELAY' in str(x.value) for x in app.markdown):
                    raise AssertionError('Default ON TIME prediction failed')
                fields = {x.label: x for x in app.selectbox}
                for label, value in [('Airline Carrier', 'DL'), ('Origin Airport', 'ATL'),
                                     ('Scheduled Departure Time', 17), ('Scheduled Arrival Hour (destination local time)', 19)]:
                    fields[label].set_value(value)
                next(x for x in app.number_input if x.label == 'Flight Distance (km)').set_value(975.262464)
                next(x for x in app.number_input if x.label == "Scheduled Duration (min)").set_value(120)
                for label, value in [('Temperature (°C)', 12.), ('Relative Humidity (%)', 55.), ('Wind Speed (km/h)', 14.)]:
                    next(x for x in app.slider if x.label == label).set_value(value)
                app.button[0].click().run()
                if app.exception or app.error or not any('PREDICTION: DELAYED' in str(x.value) for x in app.markdown):
                    raise AssertionError('DELAYED prediction failed')
                result['outcomes'] = ['ON TIME', 'DELAYED']
            if 'Results' in option:
                result['tables'] = len(app.dataframe)
                result['figures'] = len(app.get('image'))
                if result['tables'] < 2 or result['figures'] != 3:
                    raise AssertionError('Corrected results tables or plots missing')
            results['pages'].append(result)
        if any(x.label == "Model source" for x in app.selectbox):
            raise AssertionError("Archived model selector exposed")
        from src.prediction.predict import FlightDelayPredictor
        for source in (sources.HISTORICAL_SOURCE, sources.DEMO_SOURCE):
            legacy = FlightDelayPredictor(sources.MODEL_SOURCES[source])
            results['explicit_legacy_selection'].append({'source': source, 'status': 'passed', 'internal': True, 'model': legacy.model_name})
    finally:
        root_logger.removeHandler(handler); handler.close(); st.cache_resource.clear()
    # Deliberate fault logs are kept separate from healthy-page runtime logs.
    handler = logging.FileHandler(out / 'expected_faults.log', encoding='utf-8')
    root_logger.addHandler(handler)
    try:
        manifest = json.loads(sources.CORRECTED_MANIFEST.read_text())
        for case in ['missing', 'corrupt', 'incompatible']:
            directory = out / 'fault-fixtures' / case; directory.mkdir(parents=True)
            path = directory / sources.CORRECTED_MODEL.name
            if case == 'corrupt':
                path.write_bytes(b'intentionally corrupt test artifact')
            elif case == 'incompatible':
                joblib.dump({'unsupported_schema': True}, path)
            local_manifest = directory / 'experiment_manifest.json'
            copy = json.loads(json.dumps(manifest))
            if case == 'incompatible':
                copy['artifact_sha256'][path.name] = sha(path)
            write(local_manifest, copy)
            st.cache_resource.clear()
            with patch.dict(sources.MODEL_SOURCES, {sources.DEFAULT_SOURCE: path}), patch.object(sources, 'CORRECTED_MANIFEST', local_manifest):
                app = AppTest.from_file(ROOT / 'app/app.py', default_timeout=60).run()
                messages = [str(x.value) for x in app.error]
                if app.exception or not messages or any('Model Artifact Loaded' in str(x.value) for x in app.markdown):
                    raise AssertionError(f'Fault did not fail closed: {case}')
                if any('Synthetic demonstration model' in str(x.value) for x in app.caption):
                    raise AssertionError('Synthetic fallback occurred')
                results['faults'].append({'case': case, 'status': 'passed', 'messages': messages, 'fallback': False})
    finally:
        root_logger.removeHandler(handler); handler.close(); st.cache_resource.clear()
    return results


def verify(out_dir):
    out = Path(out_dir).resolve()
    if any(out == ROOT / name or ROOT / name in out.parents for name in ['data', 'models', 'reports']):
        raise ValueError('Place verification evidence outside saved data/models/reports')
    out.mkdir(parents=True, exist_ok=False)
    commands = []
    result = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'environment': environment()}
    print('Recording protected artifact hashes...', flush=True)
    before = inventory(); write(out / 'protected_before.json', before)

    def command(args, label, timeout=None):
        print(f'Running {label}...', flush=True)
        start = time.monotonic()
        log = out / (label + '.log')
        with log.open('w', encoding='utf-8') as stream:
            process = subprocess.run(args, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
        entry = {'argv': [str(x) for x in args], 'command': subprocess.list2cmdline([str(x) for x in args]),
                 'exit_code': process.returncode, 'seconds': round(time.monotonic() - start, 2), 'log': log.name}
        commands.append(entry)
        write(out / 'commands.json', commands)
        return entry

    try:
        result['pip_check'] = command([sys.executable, '-m', 'pip', 'check'], 'pip-check')
        other = ROOT.parent / '.venv-1/Scripts/python.exe'
        if other.exists():
            entry = command([str(other), '-B', '-c', "import sys,importlib.util,json; print(json.dumps({'python':sys.version,'executable':sys.executable,'available':{n:importlib.util.find_spec(n) is not None for n in ['pandas','numpy','joblib','streamlit','pytest']}}))"], 'alternate-environment')
            result['alternate_environment'] = json.loads((out / entry['log']).read_text())
        result['docker_static'] = docker_static()
        print('Executing all five Streamlit pages and real fault fixtures...', flush=True)
        result['application'] = pages_and_faults(out)
        from src.real_data.streamlit_smoke import run
        result['live_streamlit'] = run(port=8501, output_path=out / 'streamlit-health.json', log_path=out / 'streamlit-server.log')
        result['tests'] = command([sys.executable, '-B', '-m', 'pytest', 'tests/', '-q', '-p', 'no:cacheprovider',
            '--basetemp', str(out / 'pytest-temp'), '--junitxml', str(out / 'pytest.xml')], 'pytest-full', timeout=1200)
        xml = ET.parse(out / 'pytest.xml').getroot()
        suites = list(xml.iter('testsuite'))
        result['test_totals'] = {key: sum(int(s.attrib.get(key, 0)) for s in suites)
                                 for key in ['tests', 'failures', 'errors', 'skipped']}
        from src.prediction.model_sources import CORRECTED_EXPERIMENT
        result['model_gate'] = command([sys.executable, '-B', '-m', 'src.real_data.quality_gate',
            '--experiment-dir', str(CORRECTED_EXPERIMENT)], 'corrected-model-gate', timeout=300)
        result['model_gate_details'] = json.loads((out / result['model_gate']['log']).read_text())
        docker = shutil.which('docker')
        result['docker'] = {'executable': docker, 'status': 'blocked',
            'reason': 'Docker executable not installed or not available on PATH',
            'build': 'blocked', 'container_start': 'blocked', 'container_port_8501': 'blocked',
            'container_health': 'blocked', 'dependencies_in_running_image': 'blocked'}
        if docker:
            version = command([docker, 'version'], 'docker-version', timeout=30)
            if version['exit_code']:
                result['docker']['reason'] = 'Docker CLI exists but daemon is unavailable; see docker-version.log'
            else:
                tag = 'flight-delay-verification:task6-' + uuid.uuid4().hex[:10]
                built = command([docker, 'build', '-t', tag, '.'], 'docker-build', timeout=1200)
                result['docker']['build'] = 'passed' if built['exit_code'] == 0 else 'failed'
                if built['exit_code'] != 0:
                    result['docker']['status'] = 'failed'
                if built['exit_code'] == 0:
                    name = 'flight-delay-task6-' + uuid.uuid4().hex[:10]
                    try:
                        started = command([docker, 'run', '-d', '--name', name, '-p', '127.0.0.1:8501:8501', tag], 'docker-start', timeout=60)
                        if started['exit_code']:
                            raise RuntimeError('Container failed to start')
                        from urllib.request import urlopen
                        healthy = False
                        for _ in range(180):
                            try:
                                with urlopen('http://127.0.0.1:8501/_stcore/health', timeout=2) as response:
                                    if response.status == 200 and response.read().strip() == b'ok':
                                        healthy = True; break
                            except OSError:
                                time.sleep(.5)
                        result['docker'].update(container_start='passed', container_port_8501='passed' if healthy else 'failed',
                                                container_health='passed' if healthy else 'failed')
                        check = "import json,importlib.metadata as m; from src.prediction.predict import FlightDelayPredictor; from src.prediction.model_sources import CORRECTED_MODEL,CORRECTED_MANIFEST; from src.evaluation.comparison import load_comparison; p=FlightDelayPredictor(str(CORRECTED_MODEL),CORRECTED_MANIFEST); print(json.dumps({'algorithm':p.model_name,'features':len(p.num_cols+p.cat_cols),'threshold':p.threshold,'comparison_rows':len(load_comparison()['metrics']),'packages':{n:m.version(n) for n in ['lightgbm','streamlit','scikit-learn','imbalanced-learn','xgboost']}}))"
                        probe = command([docker, 'exec', name, 'python', '-B', '-c', check], 'docker-import-artifact-probe', timeout=120)
                        result['docker']['dependencies_in_running_image'] = 'passed' if probe['exit_code'] == 0 else 'failed'
                        result['docker']['status'] = 'passed' if healthy and probe['exit_code'] == 0 else 'failed'
                        command([docker, 'inspect', name], 'docker-inspect', timeout=30)
                    finally:
                        command([docker, 'logs', name], 'docker-container-logs', timeout=30)
                        command([docker, 'rm', '-f', name], 'docker-cleanup', timeout=30)
        failures = (not result['environment']['all_pins_match'] or any(result[key]['exit_code'] for key in ['pip_check', 'tests', 'model_gate'])
                    or result['docker_static']['status'] == 'failed' or result['docker']['status'] == 'failed')
        result['status'] = 'failed' if failures else ('passed_host_checks_docker_blocked' if result['docker']['status'] == 'blocked' else 'passed')
    except Exception as exc:
        result['status'] = 'failed'
        result['error'] = {'type': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc()}
    finally:
        print('Checking preservation of saved data, models and research...', flush=True)
        after = inventory()
        changed = [name for name in sorted(set(before) | set(after)) if before.get(name) != after.get(name)]
        result['preservation'] = {'files_checked': len(before), 'changed': changed, 'unchanged': not changed}
        if changed:
            result['status'] = 'failed'
        result['commands'] = commands
        write(out / 'verification.json', result)
        lines = ['# Project testing and deployment verification', '', f"Status: **{result['status']}**.", '',
                 f"Interpreter: `{sys.executable}`. Python: `{sys.version.split()[0]}`. No dependencies installed or versions changed.", '',
                 f"Full test totals: `{result.get('test_totals', 'not reached')}`.", '',
                 f"Protected data/models/research: {len(before)} files; unchanged: {not changed}.", '',
                 '## Executed commands', '', '```text']
        lines += [f"{entry['command']}\nExit {entry['exit_code']}; {entry['seconds']}s; log: {entry['log']}" for entry in commands]
        lines += ['```', '', '## Application and live server', '',
                  'See verification.json for every page, deliberate fault case, model gate and live HTTP health result. '
                  'application.log contains healthy-page logs; expected_faults.log contains intentional artifact failures. '
                  'streamlit-server.log records the actual local server startup and shutdown. '
                  'AppTest executes page code; HTTP health alone does not prove model inference.', '',
                  '## Docker', '', str(result.get('docker', 'not reached')), '',
                  'Dockerfile COPY sources, required model/evidence files, native runtime, port and health declaration were inspected statically. '
                  'Static verification is not an image build or container runtime result. '
                  'The image contains a build-time artifact/comparison probe; its execution remains unverified when Docker is absent.', '',
                  'The explicit libgomp1 runtime addresses LightGBM native OpenMP requirements on a slim Linux base. '
                  'Reference: https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html#build-threadless-version-not-recommended .', '',
                  '## Limits', '',
                  'Host verification does not establish Linux container compatibility, cloud deployment or operational reliability. '
                  'Probabilities remain uncalibrated. Healthy-page warnings and full pytest warning output are retained in the logs. '
                  'Expected artifact-failure tracebacks are isolated from healthy-page logs.']
        if 'error' in result:
            lines += ['', '## Failure', '', '```text', result['error']['traceback'], '```']
        (out / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', required=True)
    args = parser.parse_args()
    result = verify(args.out_dir)
    print(json.dumps({'status': result['status'], 'tests': result.get('test_totals'), 'preservation': result['preservation']}, indent=2))
    raise SystemExit(1 if result['status'] == 'failed' else 0)
