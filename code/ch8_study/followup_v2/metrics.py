"""Task, calibration, error-transition and paired clustered uncertainty metrics."""

import collections

import numpy as np

from .runtime import ProtocolError


def metrics(records):
    if not records:
        raise ProtocolError("Empty endpoint")
    y = np.asarray([r["target"] for r in records])
    p = np.asarray([r["probabilities"] for r in records], dtype=np.float64)
    if (
        p.ndim != 2
        or len(p) != len(y)
        or not np.isfinite(p).all()
        or np.any(p < 0)
        or not np.allclose(p.sum(1), 1, atol=1e-6)
    ):
        raise ProtocolError("Invalid predictive probabilities")
    k = p.shape[1]
    prediction = p.argmax(1)
    confidence = p.max(1)
    correct = prediction == y
    ece = 0.0
    for b in range(10):
        mask = (confidence >= b / 10) & (
            (confidence < (b + 1) / 10) if b < 9 else (confidence <= 1)
        )
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return dict(
        n=len(y),
        accuracy=float(correct.mean()),
        nll=float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-300, 1)).mean()),
        brier=float(((p - np.eye(k)[y]) ** 2).sum(1).mean()),
        ece10=float(ece),
    )


def transitions(before, after):
    a = {r["identity"]: r for r in before}
    b = {r["identity"]: r for r in after}
    if set(a) != set(b):
        raise ProtocolError("Transition pairing differs")
    wrong = right = repaired = regressed = 0
    for key in sorted(a):
        if a[key]["target"] != b[key]["target"]:
            raise ProtocolError("Paired labels differ")
        x = a[key]["prediction"] == a[key]["target"]
        y = b[key]["prediction"] == b[key]["target"]
        right += x
        wrong += not x
        repaired += not x and y
        regressed += x and not y
    return dict(
        initially_wrong=wrong,
        initially_correct=right,
        corrected=repaired,
        regressed=regressed,
        correction_rate=repaired / wrong if wrong else None,
        regression_rate=regressed / right if right else None,
        net_accuracy_change=(repaired - regressed) / len(a),
    )


def paired_hierarchy(cells, replicates=3000, seed=9271):
    """cells: seed -> family -> episode -> paired identity-level differences.

    Query/episode draws are crossed with seeds, preserving common identities across
    repeated lineages. Families receive equal weight, irrespective of sample count.
    """
    seeds = sorted(cells)
    families = sorted(cells[seeds[0]])
    if not seeds or not families:
        raise ProtocolError("No independent units")
    structure = {f: sorted(cells[seeds[0]][f]) for f in families}
    arrays = {}
    for s in seeds:
        if sorted(cells[s]) != families:
            raise ProtocolError("Family coverage differs")
        for f in families:
            if sorted(cells[s][f]) != structure[f]:
                raise ProtocolError("Episode coverage differs")
            for ep in structure[f]:
                a = np.asarray(cells[s][f][ep], dtype=float)
                if a.ndim != 1 or not len(a) or not np.isfinite(a).all():
                    raise ProtocolError("Invalid paired identity effects")
                arrays[s, f, ep] = a
    for f in families:
        for ep in structure[f]:
            if len({len(arrays[s, f, ep]) for s in seeds}) != 1:
                raise ProtocolError("Query coverage differs across seeds")
    per_seed = {
        s: float(
            np.mean(
                [
                    np.mean([arrays[s, f, ep].mean() for ep in structure[f]])
                    for f in families
                ]
            )
        )
        for s in seeds
    }
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(replicates):
        chosen = rng.choice(seeds, len(seeds), replace=True)
        family_effect = []
        for f in families:
            episodes = rng.choice(structure[f], len(structure[f]), replace=True)
            effects = []
            for ep in episodes:
                n = len(arrays[seeds[0], f, ep])
                q = rng.integers(0, n, n)
                effects.append(np.mean([arrays[s, f, ep][q].mean() for s in chosen]))
            family_effect.append(np.mean(effects))
        samples.append(np.mean(family_effect))
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return dict(
        mean=float(np.mean(list(per_seed.values()))),
        seed_sd=(
            float(np.std(list(per_seed.values()), ddof=1)) if len(seeds) > 1 else 0.0
        ),
        ci95=[float(lo), float(hi)],
        per_seed=per_seed,
        seeds=len(seeds),
        families=len(families),
        episodes_per_seed=sum(map(len, structure.values())),
        replicates=replicates,
        interval_scope="paired descriptive seed/episode/query bootstrap; three evolution seeds conditional on one backbone",
    )


def paired_effect(left, right, field="correct"):
    """Return cells after strict full-key pairing; no missing-cell deletion."""

    def index(rows):
        out = {}
        for row in rows:
            key = (row["seed"], row["family"], row["episode"], row["identity"])
            if key in out:
                raise ProtocolError("Duplicate effect key")
            out[key] = row
        return out

    a, b = index(left), index(right)
    if set(a) != set(b):
        raise ProtocolError("Incomplete paired effect")
    cells = collections.defaultdict(
        lambda: collections.defaultdict(lambda: collections.defaultdict(list))
    )
    for key in sorted(a):
        if a[key]["target"] != b[key]["target"]:
            raise ProtocolError("Pair has differing gold")
        s, f, ep, _ = key
        cells[s][f][ep].append(float(a[key][field]) - float(b[key][field]))
    return {s: {f: dict(v) for f, v in fs.items()} for s, fs in cells.items()}
