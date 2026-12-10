"""Verify released E5A lineages and recompute per-lineage accuracy curves."""
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fingerprint(value):
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def accuracy(rows):
    episodes = defaultdict(list)
    for row in rows:
        probabilities = row['probabilities']
        assert probabilities and all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities)
        assert abs(sum(probabilities) - 1) < 1e-6
        assert row['prediction'] == max(range(len(probabilities)), key=probabilities.__getitem__)
        assert bool(row['correct']) == (row['prediction'] == row['target'])
        episodes[row['family'], row['episode']].append(float(row['correct']))
    families = defaultdict(list)
    for (family, _), values in episodes.items():
        families[family].append(sum(values) / len(values))
    return sum(sum(values) / len(values) for values in families.values()) / len(families)


def rows_for(units, group, producer_step=None, student_step=None, history=False, context=False):
    rows = []
    for episode in range(8):
        if producer_step is None:
            key = dict(stage='no_update', group=group, episode=episode)
            current = units[fingerprint(key)]['records']
        else:
            key = dict(stage='transfer', group=group, episode=episode,
                       producer_step=producer_step, history=history, reference='argmax')
            unit = units[fingerprint(key)]
            if context:
                current = unit['frozen_context_records']
            else:
                current = next(x['records'] for x in unit['fit']['curve'] if x['step'] == student_step)
        rows.extend(dict(row, episode=episode) for row in current)
    return rows


def analyze():
    root = ROOT / 'results/raw/e5a_vision'
    config = read(root / 'protocol/followup_protocol.json')
    ph = hashlib.sha256((root / 'protocol/followup_protocol.json').read_bytes()).hexdigest()
    inventory = read(ROOT / 'provenance/e5a_cohort7201_lineages.json')
    summary, curves = [], []
    seen_bindings = set()
    for entry in inventory:
        job = root / 'runs' / entry['job']
        status, complete, binding = (read(job / name) for name in ['status.json', 'completion.json', 'binding.json'])
        assert status['state'] == 'complete'
        assert binding['protocol_sha256'] == ph
        assert binding['source_sha256'] == fingerprint(binding['source_files']) == entry['source_sha256']
        assert binding['protocol_sha256'] == entry['protocol_sha256']
        tag = fingerprint(binding)
        seen_bindings.add((binding['protocol_sha256'], binding['source_sha256']))
        assert status['binding'] == tag
        units = {}
        for path in sorted((job / 'units').glob('*.json')):
            row = read(path)
            assert row['job_binding'] == tag
            assert row['payload_sha256'] == fingerprint(row['payload'])
            key = fingerprint(row['key'])
            assert path.stem == key and key not in units
            units[key] = row['payload']
        expected = {fingerprint(k) for k in complete['unit_keys']}
        expected.add(fingerprint(dict(stage='evolution', seed=complete['seed'], feedback=complete['feedback'])))
        assert set(units) == expected and len(units) == complete['expected_units'] == 241
        assert sum(k['stage'] == 'transfer' for k in complete['unit_keys']) == 224
        assert entry['seed'] == complete['seed'] and entry['feedback'] == complete['feedback']
        assert complete['student_steps'] == config['transfer']['steps']
        for group in ['same_family', 'new_family']:
            base = rows_for(units, group)
            for history in [False, True]:
                initial = rows_for(units, group, 0, complete['student_steps'], history)
                evolved = rows_for(units, group, 128, complete['student_steps'], history)
                context = rows_for(units, group, 128, history=history, context=True)
                identities = lambda rows: {(r['episode'], r['identity']) for r in rows}
                assert identities(base) == identities(initial) == identities(evolved) == identities(context)
                a0, at = accuracy(initial), accuracy(evolved)
                summary.append(dict(job=entry['job'], seed=entry['seed'], feedback=entry['feedback'],
                                    group=group, history=history, episodes=8, queries=len(base),
                                    frozen_accuracy=accuracy(base), initial_accuracy=a0,
                                    evolved_accuracy=at, context_accuracy=accuracy(context),
                                    producer_effect_pp=100 * (at - a0)))
                for producer_step in [0, 32, 64, 96, 128]:
                    for student_step in config['transfer']['checkpoints']:
                        current = rows_for(units, group, producer_step, student_step, history)
                        curves.append(dict(job=entry['job'], seed=entry['seed'], feedback=entry['feedback'],
                                           group=group, history=history, producer_step=producer_step,
                                           student_step=student_step, queries=len(current), accuracy=accuracy(current)))
    assert len(seen_bindings) == 1
    return summary, curves


def export():
    summary, curves = analyze()
    folder = ROOT / 'results/e5a/cohort7201'
    expected = read(folder / 'lineage_summary.json')
    assert summary == expected['lineages']
    with (folder / 'learning_curves.csv').open(encoding='utf-8', newline='') as stream:
        existing = list(csv.DictReader(stream))
    assert len(existing) == len(curves)
    for actual, saved in zip(curves, existing, strict=True):
        assert all(str(value) == saved[key] for key, value in actual.items())
    out = ROOT / 'replay_output/e5a'
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [('lineage_summary.csv', summary), ('learning_curves.csv', curves)]:
        with (out / name).open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({'status': 'passed', 'complete_lineages': 2, 'producer_seeds': 1,
                      'result_units': 482, 'transfer_fits': 448, 'learning_curve_cells': len(curves)}))


if __name__ == '__main__':
    export()
