"""Strict byte and ordered-cell verification. No filesystem writes."""
import csv
import hashlib
import io
import json
from pathlib import Path


class IntegrityError(ValueError):
    """An artifact does not satisfy its declared integrity contract."""


def require(condition, message):
    if not condition:
        raise IntegrityError(message)


def describe_bytes(data):
    require(not data.startswith(b'\xef\xbb\xbf'), 'CSV BOM is forbidden')
    try:
        text = data.decode('utf-8', errors='strict')
    except UnicodeDecodeError as exc:
        raise IntegrityError('CSV must be strict UTF-8') from exc
    crlf = data.count(b'\r\n')
    bare_lf = data.count(b'\n') - crlf
    require(not (crlf and bare_lf) and data.count(b'\r') == crlf,
            'Mixed or standalone CR line endings are forbidden')
    ending = 'CRLF' if crlf else 'LF'
    require(data.endswith(b'\r\n' if crlf else b'\n'), 'Final newline is required')
    try:
        rows = list(csv.reader(io.StringIO(text, newline=''), delimiter=',', strict=True))
    except csv.Error as exc:
        raise IntegrityError('Invalid comma-delimited CSV') from exc
    require(bool(rows) and bool(rows[0]), 'CSV header is required')
    require(all(len(row) == len(rows[0]) for row in rows[1:]), 'CSV record width mismatch')
    semantic = hashlib.sha256()
    for row in rows:
        semantic.update(json.dumps(row, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))
        semantic.update(b'\n')
    return {'encoding': 'utf-8', 'bom': 'forbidden', 'delimiter': ',',
            'line_ending': ending, 'final_newline': 'required',
            'sha256': hashlib.sha256(data).hexdigest(), 'size_bytes': len(data),
            'records': len(rows) - 1, 'columns': rows[0],
            'ordering': 'exact stored order',
            'ordered_cells_sha256': semantic.hexdigest()}


def describe_csv(path):
    return describe_bytes(Path(path).read_bytes())


def verify_csv(path, contract):
    """Accept only explicitly enumerated byte representations, never arbitrary normalization."""
    observed = describe_csv(path)
    representations = contract['representations']
    matching = [r for r in representations if r['sha256'] == observed['sha256']]
    require(len(matching) == 1, 'CSV stored-byte SHA-256 is not an approved representation')
    declared = matching[0]
    for field in observed:
        require(field in declared and observed[field] == declared[field],
                f'CSV serialization/semantic metadata mismatch: {field}')
    require(observed['ordered_cells_sha256'] == contract['ordered_cells_sha256'],
            'CSV ordered cell values differ from the integrity contract')
    return observed
