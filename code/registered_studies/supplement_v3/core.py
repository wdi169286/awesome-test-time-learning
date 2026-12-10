"""Deterministic evidence transformations and replicate-aware summaries."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import math
import random
import numpy as np


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + str(__import__("os").getpid()) + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def ordered(items, seed, tag):
    return sorted(items, key=lambda item: digest([seed, tag, item.identity]))


def evidence_labels(labels, identities, quality, seed, classes):
    """Balanced interventions on a fixed support set, with no query access."""
    if len(labels) != len(identities) or len(set(identities)) != len(identities):
        raise ValueError("Support identity cardinality")
    groups = defaultdict(list)
    for i, y in enumerate(labels):
        if not 0 <= y < classes:
            raise ValueError("Invalid support label")
        groups[y].append(i)
    if set(groups) != set(range(classes)) or len({len(v) for v in groups.values()}) != 1:
        raise ValueError("Support labels must be class balanced")
    result = list(labels)
    for y, indices in groups.items():
        indices.sort(key=lambda i: digest([seed, identities[i], "evidence-quality"]))
        n = len(indices)
        if n % 4 or n % classes:
            raise ValueError("Support stratum cannot support exact interventions")
        if quality == "clean":
            offsets = [0] * n
        elif quality == "partial":
            offsets = [1] * (n // 4) + [0] * (3 * n // 4)
        elif quality == "uninformative":
            offsets = [i % classes for i in range(n)]
        elif quality == "misleading":
            offsets = [1] * n
        else:
            raise ValueError("Unknown evidence quality")
        for i, offset in zip(indices, offsets, strict=True):
            result[i] = (y + offset) % classes
    confusion = np.zeros((classes, classes), dtype=int)
    for y, z in zip(labels, result, strict=True):
        confusion[y, z] += 1
    assert np.all(confusion.sum(0) == len(labels) // classes)
    return result, dict(confusion=confusion.tolist(), correctness=float(np.trace(confusion) / len(labels)),
                        labels_sha256=digest(result), identities_sha256=digest(identities))


def feedback_targets(labels, identities, seed, classes, corrupted):
    if len(labels) != len(identities) or len(set(identities)) != len(identities) or len(labels) % 4:
        raise ValueError("Source feedback cardinality")
    if any(not 0 <= y < classes for y in labels):
        raise ValueError("Source feedback label space")
    targets = list(labels)
    changed = set()
    if corrupted:
        indices = sorted(range(len(labels)), key=lambda i: digest([identities[i], "fixed-source-corruption"]))[:len(labels) // 4]
        for i in indices:
            targets[i] = (targets[i] + 1) % classes
            changed.add(identities[i])
    return targets, sorted(changed)


def select_evidence(probabilities, feedback_label, seed, identity, round_index, candidates=4):
    """Candidate verifier observes only sampled answers, never supplies an answer."""
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any(p < 0) or abs(p.sum() - 1) > 1e-6:
        raise ValueError("Invalid producer probabilities")
    if candidates < 1 or int(candidates) != candidates or not 0 <= feedback_label < len(p):
        raise ValueError("Invalid verifier label or candidate budget")
    rng = np.random.default_rng(int(digest([seed, identity, round_index, "proposal"])[0:16], 16))
    draws = np.minimum(np.searchsorted(np.cumsum(p), rng.random(candidates), side="right"), len(p) - 1).tolist()
    accepted = [int(x == feedback_label) for x in draws]
    if any(accepted):
        selected = draws[accepted.index(1)]
    else:
        count = Counter(draws)
        selected = min(count, key=lambda y: (-count[y], y))
    assert selected in draws
    return int(selected), dict(candidates=draws, feedback=accepted, accepted=bool(any(accepted)),
                               verifier_calls=candidates, fallback="plurality" if not any(accepted) else None)


def records(predictions, tasks, labels, **metadata):
    if len(predictions) != len(tasks) or len(tasks) != len(labels):
        raise ValueError("Scoring cardinality")
    rows = []
    for pred, task, y in zip(predictions, tasks, labels, strict=True):
        p = np.asarray(pred["probabilities"], dtype=float)
        if p.ndim != 1 or len(p) != len(task.choices) or np.any(p < 0) or not 0 <= y < len(p):
            raise ValueError("Scoring label/probability space")
        if pred["identity"] != task.identity or not np.isfinite(p).all() or abs(p.sum() - 1) > 1e-6:
            raise ValueError("Prediction identity/probabilities")
        if pred["prediction"] != int(np.argmax(p)):
            raise ValueError("Prediction differs from the declared constrained readout")
        rows.append(dict(identity=task.identity, family=task.family, target=int(y), prediction=pred["prediction"],
                         correct=int(pred["prediction"] == y), nll=-math.log(max(float(p[y]), 1e-30)),
                         probabilities=p.tolist(), **metadata))
    return rows


def summarize_seed_episode(rows, value="correct"):
    """First average identities, then episodes, then independent seeds."""
    cells = defaultdict(list)
    seen = set()
    for row in rows:
        key = (row["seed"], row["episode"], row["identity"])
        if key in seen:
            raise ValueError("Duplicate observation in an estimand")
        seen.add(key)
        cells[key[:2]].append(float(row[value]))
    by_seed = defaultdict(list)
    for (seed, episode), values in cells.items():
        by_seed[seed].append(float(np.mean(values)))
    if len({len(v) for v in by_seed.values()}) != 1 or len(by_seed) < 2:
        raise ValueError("Incomplete independent seed/episode cohort")
    means = {str(seed): float(np.mean(values)) for seed, values in sorted(by_seed.items())}
    return dict(mean=float(np.mean(list(means.values()))), sd=float(np.std(list(means.values()), ddof=1)),
                seed_means=means, seeds=len(means), episodes_per_seed=len(next(iter(by_seed.values()))))


def paired_rows(positive, negative):
    key = lambda row: (row["seed"], row["episode"], row["identity"])
    left, right = {key(r): r for r in positive}, {key(r): r for r in negative}
    if len(left) != len(positive) or len(right) != len(negative) or left.keys() != right.keys():
        raise ValueError("Contrast must preserve exact paired seed/episode/query identities")
    return [dict(seed=a["seed"], episode=a["episode"], identity=a["identity"],
                 correct=a["correct"] - right[k]["correct"], nll=a["nll"] - right[k]["nll"])
            for k, a in sorted(left.items())]
