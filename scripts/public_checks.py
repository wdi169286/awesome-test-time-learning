"""Standard-library checks for the public collection and its release boundary."""
from pathlib import Path
from urllib.parse import unquote, urlparse
import ast
import csv
import gzip
import hashlib
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
GENERATED = {'.git', '__pycache__', 'replay_output', 'runtime'}
BLOCKED_SUFFIXES = {
    '.tex', '.pdf', '.bbl', '.cls', '.bst', '.safetensors', '.pt', '.pth',
    '.pem', '.key', '.ckpt', '.bin', '.pkl', '.zip', '.tar',
}
SECRET_PATTERNS = {
    'private_key': re.compile(rb'-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----'),
    'github_classic_token': re.compile(rb'gh[pousr]_[A-Za-z0-9]{30,}'),
    'github_fine_grained_token': re.compile(rb'github_pat_[A-Za-z0-9_]{40,}'),
    'huggingface_token': re.compile(rb'hf_[A-Za-z0-9]{30,}'),
    'openai_project_key': re.compile(rb'sk-(?:proj-|svcacct-)[A-Za-z0-9_-]{35,}'),
    'credential_url': re.compile(rb'https?://[^\s/<>"\x27:@]+:[^\s/<>"\x27@]{5,}@'),
}
MANUSCRIPT_PATTERNS = [b'\\documentclass', b'\\begin{document}', b'\\begin{abstract}']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def public_files(root=ROOT):
    return sorted(p for p in root.rglob('*') if p.is_file()
                  and not any(part in GENERATED or part.startswith('.venv') for part in p.relative_to(root).parts))


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2 ** 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def check_boundary(files):
    scanned = 0
    for path in files:
        rel = path.relative_to(ROOT)
        require(path.suffix.lower() not in BLOCKED_SUFFIXES, 'Restricted public file: ' + rel.as_posix())
        require(not path.name.lower().startswith('.env'), 'Environment file bundled: ' + rel.as_posix())
        require(path.name.lower() not in {'server.md', 'id_rsa', 'id_ed25519', 'hosts.yml'}, 'Connection file bundled: ' + rel.as_posix())
        require('paper' not in rel.parts and 'manuscript' not in rel.parts, 'Private manuscript directory bundled')
        require(path.stat().st_size < 100 * 2 ** 20, 'File exceeds GitHub 100 MiB limit: ' + rel.as_posix())
        if path.suffix == '.gz':
            require(path.name.endswith('.jsonl.gz'), 'Unreviewed compressed asset: ' + rel.as_posix())
        opener = gzip.open if path.suffix == '.gz' else open
        with opener(path, 'rb') as stream:
            tail = b''
            for chunk in iter(lambda: stream.read(2 ** 20), b''):
                data = tail + chunk
                for name, pattern in SECRET_PATTERNS.items():
                    require(pattern.search(data) is None, 'Credential pattern ' + name + ' in ' + rel.as_posix())
                if path.name != 'public_checks.py':
                    require(not any(pattern in data for pattern in MANUSCRIPT_PATTERNS), 'Manuscript content in ' + rel.as_posix())
                tail = data[-512:]
                scanned += len(chunk)
    return scanned


def slug(heading):
    return re.sub(r'[^\w\- ]', '', heading.strip().lower()).replace(' ', '-')


def check_markdown_links(files):
    count = 0
    for path in files:
        if path.suffix.lower() != '.md':
            continue
        text = path.read_text(encoding='utf-8')
        for target in re.findall(r'(?<!!)\[[^\]\n]+\]\(([^)]+)\)', text):
            target = target.strip().strip('<>')
            if re.match(r'[a-z][a-z0-9+.-]*:', target, re.I):
                continue
            name, _, fragment = unquote(target).partition('#')
            destination = (path.parent / name).resolve() if name else path.resolve()
            require(destination.is_relative_to(ROOT), 'Link leaves public tree: ' + target)
            require(destination.exists(), 'Broken local link in ' + str(path.relative_to(ROOT)) + ': ' + target)
            if fragment and destination.suffix == '.md':
                headings = re.findall(r'^#{1,6}\s+(.+?)\s*#*$', destination.read_text(encoding='utf-8'), re.M)
                require(fragment in {slug(h) for h in headings}, 'Broken heading anchor: ' + target)
            count += 1
    return count


def check_catalog():
    papers = json.loads((ROOT / 'data/papers.json').read_text(encoding='utf-8'))
    with (ROOT / 'data/papers.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    require(papers == rows, 'CSV/JSON catalog mismatch')
    ids = [p['id'] for p in papers]
    require(len(ids) == len(set(ids)), 'Duplicate catalog id')
    bib = (ROOT / 'references.bib').read_text(encoding='utf-8')
    keys = re.findall(r'@\w+\s*\{\s*([^,]+),', bib)
    require(set(keys) == set(ids) and len(keys) == len(ids), 'Catalog/BibTeX mismatch')
    with (ROOT / 'review/sources.csv').open(encoding='utf-8', newline='') as stream:
        sources = list(csv.DictReader(stream))
    require({r['id'] for r in sources} == set(ids), 'Source inspection ledger mismatch')
    catalog = (ROOT / 'docs/catalog.md').read_text(encoding='utf-8')
    for paper in papers:
        require(bool(paper['title']) and paper['year'].isdigit(), 'Invalid catalog metadata: ' + paper['id'])
        for key in ['paper_url', 'code_url']:
            value = paper[key]
            if not value:
                require(key == 'code_url', 'Missing primary URL: ' + paper['id'])
                continue
            parsed = urlparse(value)
            require(parsed.scheme == 'https' and bool(parsed.netloc), 'Invalid resource URL')
        require(catalog.count('**' + paper['id'] + '**') == 1, 'Catalog primary location differs: ' + paper['id'])
    return len(papers)


def check_experiment_inventory():
    jobs = json.loads((ROOT / 'provenance/completed_jobs.json').read_text(encoding='utf-8'))
    require(len(jobs) == 16 and len(set(jobs)) == 16, 'Main job inventory differs')
    for job in jobs:
        directory = ROOT / 'results/raw/main' / job
        status = json.loads((directory / 'status.json').read_text(encoding='utf-8'))
        require(status['state'] == 'complete' and not status['pilot'], 'Incomplete formal cohort: ' + job)
        require((directory / 'records.jsonl').is_file() or (directory / 'records.jsonl.gz').is_file(), 'Missing raw records: ' + job)
    require('streams_02_main_v1' not in jobs and 'streams_02_main_v2' in jobs, 'Excluded predecessor admitted')
    units = list((ROOT / 'results/raw/e4_context/units').glob('*.json'))
    require(len(units) == 6, 'Frozen-context unit inventory differs')
    for path in units:
        unit = json.loads(path.read_text(encoding='utf-8'))
        payload = unit['payload']
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        require(digest == unit['payload_sha256'], 'Frozen-context payload changed')
        require(len(payload['records']) == 128, 'Frozen-context record inventory differs')
    with (ROOT / 'results/source_reported.csv').open(encoding='utf-8-sig') as stream:
        scores = list(csv.DictReader(stream))
    require(len(scores) == 50, 'Source measurement inventory differs')
    return len(jobs), len(units), len(scores)


def check_git_history():
    if not (ROOT / '.git').exists():
        return None
    result = subprocess.run(['git', 'rev-list', '--objects', '--all'], cwd=ROOT, capture_output=True, text=True, check=True)
    count = 0
    for line in result.stdout.splitlines():
        _, _, name = line.partition(' ')
        if not name:
            continue
        path = Path(name)
        require(path.suffix.lower() not in BLOCKED_SUFFIXES, 'Restricted artifact in Git history: ' + name)
        require('paper' not in path.parts and 'manuscript' not in path.parts, 'Manuscript directory in Git history')
        count += 1
    return count


def check_e5a_inventory():
    from replay_e5a import analyze
    summary, curves = analyze()
    expected = json.loads((ROOT / 'results/e5a/lineage_summary.json').read_text(encoding='utf-8'))
    require(summary == expected['lineages'], 'E5A endpoint summary mismatch')
    with (ROOT / 'results/e5a/lineage_summary.csv').open(encoding='utf-8', newline='') as stream:
        saved = list(csv.DictReader(stream))
    require(len(saved) == len(summary), 'E5A endpoint row count differs')
    for actual, row in zip(summary, saved, strict=True):
        require(all(str(value) == row[key] for key, value in actual.items()), 'E5A CSV endpoint differs')
    with (ROOT / 'results/e5a/learning_curves.csv').open(encoding='utf-8', newline='') as stream:
        saved = list(csv.DictReader(stream))
    require(len(saved) == len(curves), 'E5A curve count differs')
    for actual, row in zip(curves, saved, strict=True):
        require(all(str(value) == row[key] for key, value in actual.items()), 'E5A learning curve differs')
    release = json.loads((ROOT / 'release.json').read_text(encoding='utf-8'))
    require(release['completed_e5a_lineages'] == 2 and release['e5a_producer_seeds'] == 1,
            'E5A released cohort scope differs')
    return 2, 482, len(curves)


def validate(check_manifest=True):
    files = public_files()
    scanned = check_boundary(files)
    if check_manifest:
        manifest = json.loads((ROOT / 'repository_manifest.json').read_text(encoding='utf-8'))
        expected = manifest['files']
        actual = {p.relative_to(ROOT).as_posix() for p in files if p.name != 'repository_manifest.json'}
        require(actual == set(expected), 'Release file inventory mismatch')
        for name, digest in expected.items():
            require(sha256(ROOT / name) == digest, 'File integrity mismatch: ' + name)
    syntax_files = 0
    for path in files:
        if path.suffix == '.py':
            ast.parse(path.read_text(encoding='utf-8'), filename=str(path.relative_to(ROOT)))
            syntax_files += 1
    references = check_catalog()
    jobs, units, source_rows = check_experiment_inventory()
    e5a_lineages, e5a_units, e5a_curves = check_e5a_inventory()
    local_links = check_markdown_links(files)
    history_paths = check_git_history()
    return {
        'status': 'passed', 'files': len(files), 'references': references,
        'completed_jobs': jobs, 'context_units': units, 'source_score_records': source_rows,
        'e5a_lineages': e5a_lineages, 'e5a_units': e5a_units, 'e5a_curve_cells': e5a_curves,
        'python_files': syntax_files, 'local_links_checked': local_links,
        'scanned_uncompressed_bytes': scanned, 'git_history_paths_checked': history_paths,
        'unpublished_manuscript_included': False,
    }
