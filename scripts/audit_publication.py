"""Read-only publication inventory; never stages files or prints secret values.

This is a supplemental audit, not a substitute for reviewing a real Git diff.
"""
from pathlib import Path
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[1]
SKIP = {'.git', '__pycache__', '.pytest_cache', '.vscode', '.idea',
        'pytest-temp', 'fault-fixtures', 'venv', 'env', 'ENV'}
PREFIXES = ('.venv', '.task', '.audit', '.protocol', '.integrity',
            '.regression', '.activation-tests')
PATTERNS = {
    'private_key': re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
    'github_token': re.compile(r'\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{50,})\b'),
    'aws_access_key': re.compile(r'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b'),
    'openai_token': re.compile(r'\bsk-(?:proj-)?[A-Za-z0-9_-]{40,}\b'),
}

def audit():
    candidates, excluded, findings, large = [], [], [], []
    def walk(folder):
        for path in sorted(folder.iterdir()):
            rel = path.relative_to(ROOT).as_posix()
            if path.is_dir():
                if path.name in SKIP or path.name.startswith(PREFIXES):
                    excluded.append(rel + '/')
                else:
                    yield from walk(path)
            elif (path.suffix in {'.log', '.pyc', '.pyo', '.tmp', '.temp', '.pem', '.key'}
                  or path.name in {'secrets.toml', 'credentials.json'}
                  or (path.name.startswith('.env') and path.name != '.env.example')
                  or path.name.startswith('service-account')):
                excluded.append(rel)
            else:
                yield path
    for path in walk(ROOT):
        rel = path.relative_to(ROOT).as_posix()
        size = path.stat().st_size
        lfs = path.suffix == '.joblib' or (rel.startswith('data/') and path.suffix in {'.zip', '.csv'})
        candidates.append({'path': rel, 'bytes': size, 'lfs': lfs})
        if size >= 50 * 1024**2:
            large.append({'path': rel, 'bytes': size, 'lfs': lfs})
        if path.suffix.lower() in {'.py','.md','.txt','.json','.yaml','.yml','.toml','.ini','.cfg','.env'} and size < 10 * 1024**2:
            for line_number, line in enumerate(path.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
                for kind, pattern in PATTERNS.items():
                    if pattern.search(line):
                        findings.append({'path': rel, 'line': line_number, 'kind': kind})
    return {'scope': 'Supplemental filesystem publication candidates. Review the actual Git index separately. Explicit pattern scan, not a guarantee of absence of every secret.',
            'candidates': candidates, 'excluded': excluded, 'secret_pattern_findings': findings,
            'large_files_50_mib': large,
            'unmanaged_files_over_github_100_mib': [r for r in large if r['bytes'] > 100*1024**2 and not r['lfs']]}

if __name__ == '__main__':
    result = audit()
    out = ROOT / 'verification/publication-audit.json'
    out.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'candidates': len(result['candidates']), 'excluded': len(result['excluded']),
                      'secret_pattern_findings': result['secret_pattern_findings'],
                      'large_files': len(result['large_files_50_mib']),
                      'unmanaged_over_100_mib': result['unmanaged_files_over_github_100_mib']}, indent=2))
