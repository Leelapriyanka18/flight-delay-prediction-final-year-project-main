import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from src.real_data.integrity import IntegrityError, describe_bytes, verify_csv


BASE = b'id,value\na,1\nb,2\n'


def contract():
    lf = describe_bytes(BASE)
    return {'representations': [lf, describe_bytes(BASE.replace(b'\n', b'\r\n'))],
            'ordered_cells_sha256': lf['ordered_cells_sha256']}


@pytest.mark.parametrize('data', [BASE, BASE.replace(b'\n', b'\r\n')])
def test_declared_representations(tmp_path, data):
    path = tmp_path / 'data.csv'
    path.write_bytes(data)
    assert verify_csv(path, contract())['records'] == 2


@pytest.mark.parametrize('data', [b'id,value\na,9\nb,2\n', b'id,value\na,1\n',
    BASE + b'c,3\n', b'id,value\nb,2\na,1\n', b'value,id\n1,a\n2,b\n',
    BASE[:-1], b'\xef\xbb\xbf' + BASE, b'id,value\r\na,1\nb,2\n'])
def test_changed_content_and_serialization_rejected(tmp_path, data):
    path = tmp_path / 'data.csv'
    path.write_bytes(data)
    with pytest.raises(IntegrityError):
        verify_csv(path, contract())


@pytest.mark.parametrize('field,value', [('encoding', 'latin-1'), ('bom', 'required'),
    ('delimiter', ';'), ('line_ending', 'CRLF'), ('final_newline', 'optional'),
    ('records', 3), ('columns', ['value', 'id']), ('ordered_cells_sha256', 'bad')])
def test_metadata_is_enforced(tmp_path, field, value):
    path = tmp_path / 'data.csv'; path.write_bytes(BASE)
    c = copy.deepcopy(contract()); c['representations'][0][field] = value
    with pytest.raises(IntegrityError, match='metadata mismatch'):
        verify_csv(path, c)


def test_semantic_digest_rejects_changes_even_with_updated_byte_hash(tmp_path):
    data = BASE.replace(b'a,1', b'a,9')
    path = tmp_path / 'data.csv'; path.write_bytes(data)
    c = contract(); c['representations'][0] = describe_bytes(data)
    with pytest.raises(IntegrityError, match='ordered cell'):
        verify_csv(path, c)


def test_verifier_read_only(tmp_path, monkeypatch):
    path = tmp_path / 'data.csv'; path.write_bytes(BASE)
    before = path.stat().st_mtime_ns
    original = Path.open
    def guarded(self, mode='r', *args, **kwargs):
        if any(flag in mode for flag in 'wax+'):
            raise RuntimeError('Unexpected write')
        return original(self, mode, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', guarded)
    verify_csv(path, contract())
    assert path.stat().st_mtime_ns == before
    assert path.read_bytes() == BASE


def test_optimized_python_rejects_changed_cell(tmp_path):
    path = tmp_path / 'data.csv'; path.write_bytes(BASE.replace(b'a,1', b'a,9'))
    code = ('import json,sys; from src.real_data.integrity import verify_csv; '
            'verify_csv(sys.argv[1], json.loads(sys.argv[2]))')
    result = subprocess.run([sys.executable, '-B', '-O', '-c', code, str(path),
                             json.dumps(contract())], capture_output=True, text=True)
    assert result.returncode != 0
    assert 'IntegrityError' in result.stderr


def test_project_dataset_contract():
    c = json.loads(Path('reports/results/real/dataset_integrity_contract.json').read_text())
    result = verify_csv(c['dataset_path'], c)
    assert result['sha256'] == c['current_artifact_sha256']
    assert result['records'] == 313584


def test_quality_gate_has_no_asserts_or_write_calls():
    import ast
    tree = ast.parse(Path('src/real_data/quality_gate.py').read_text())
    assert not any(isinstance(n, ast.Assert) for n in ast.walk(tree))
    assert not any(isinstance(n, ast.Attribute) and n.attr in
                   {'write_text', 'write_bytes', 'dump', 'to_csv'} for n in ast.walk(tree))


def test_full_gate_read_only_under_optimization():
    paths = [p for directory in ('data', 'models', 'reports')
             for p in Path(directory).rglob('*') if p.is_file()]
    before = {p: (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
              for p in paths}
    result = subprocess.run([sys.executable, '-B', '-O', '-m', 'src.real_data.quality_gate'],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)
    assert output['status'] == 'passed'
    assert output['acquisition_executed'] is False
    assert output['read_only'] is True
    after = {p: (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
             for directory in ('data', 'models', 'reports')
             for p in Path(directory).rglob('*') if p.is_file()}
    assert after == before
