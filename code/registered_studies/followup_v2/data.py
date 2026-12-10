"""Public-only task interfaces and purpose-checked gold access."""

import collections
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .runtime import ProtocolError, file_hash, jsonlines, read, write


@dataclass(frozen=True)
class Task:
    identity: str
    family: str
    phase: str
    episode: int | None
    level: int | None
    prompt: str
    image: str | None = None
    choices: tuple = ()

    def public(self):
        return asdict(self)


class Gold:
    def __init__(self, tasks, rows):
        self.tasks = {x.identity: x for x in tasks}
        if len(self.tasks) != len(tasks) or len({r['identity'] for r in rows}) != len(rows):
            raise ProtocolError("Duplicate task/gold identity")
        self._labels = {x["identity"]: int(x["target"]) for x in rows}
        if set(self.tasks) != set(self._labels):
            raise ProtocolError("Task/gold identity sets differ")
        for identity, target in self._labels.items():
            choices=self.tasks[identity].choices
            if target < 0 or (choices and target >= len(choices)):
                raise ProtocolError("Gold answer outside task choices")

    def get(self, items, purpose):
        allowed = {
            "source": {"producer_evolution"},
            "development": {"development"},
            "evaluation": {"same_family_query", "new_family_query", "development"},
            "oracle_support": {
                "same_family_support",
                "new_family_support",
                "development",
            },
        }
        if purpose not in allowed:
            raise ProtocolError("Unregistered gold access purpose")
        for x in items:
            registered=self.tasks.get(x.identity)
            if registered is None or registered != x:
                raise ProtocolError("Gold request does not match the registered public task")
            if registered.phase not in allowed[purpose]:
                raise ProtocolError(
                    "Gold purpose/phase violation: " + purpose + "/" + x.phase
                )
        return [self._labels[x.identity] for x in items]


class Dataset:
    def __init__(self, root, modality):
        self.root = Path(root)
        self.modality = modality
        p = self.root / "prepared" / modality
        manifest = read(p / "manifest.json")
        for name, sha in manifest["files"].items():
            if file_hash(p / name) != sha:
                raise ProtocolError("Prepared data hash mismatch: " + name)
        rows = jsonlines(p / "public_inputs.jsonl")
        self.tasks = [
            Task(**dict(x, choices=tuple(x.get("choices", ())))) for x in rows
        ]
        if len({x.identity for x in self.tasks}) != len(self.tasks):
            raise ProtocolError("Duplicate task identity")
        self.gold = Gold(self.tasks, jsonlines(p / "evaluator_gold.jsonl"))
        self.manifest = manifest
        self.sha = file_hash(p / "manifest.json")

    def select(self, phase, level=None, episode=None):
        return [
            x
            for x in self.tasks
            if x.phase == phase
            and (level is None or x.level == level)
            and (episode is None or x.episode == episode)
        ]

    def development(self, level=None):
        rows = self.select("development", level)
        labels = self.gold.get(rows, "development")
        groups = collections.defaultdict(list)
        for x, y in zip(rows, labels, strict=True):
            groups[(x.family, y)].append(x)
        support = []
        query = []
        for key, items in sorted(groups.items()):
            items = sorted(
                items,
                key=lambda x: hashlib.sha256(
                    ("development-split-v1:" + x.identity).encode()
                ).hexdigest(),
            )
            if len(items) % 2:
                raise ProtocolError("Unbalanced development stratum")
            support += items[: len(items) // 2]
            query += items[len(items) // 2 :]
        if len(support) != 64 or len(query) != 64:
            raise ProtocolError("Development split must be 64/64")
        return sorted(support, key=lambda x: x.identity), sorted(
            query, key=lambda x: x.identity
        )

    def episode(self, group, episode, level):
        support = self.select(
            group + "_support", level if group == "same_family" else None, episode
        )
        query = self.select(
            group + "_query", level if group == "same_family" else None, episode
        )
        expected = (32, 64) if self.modality == "language" else (16, 32)
        if (len(support), len(query)) != expected:
            raise ProtocolError("Episode cardinality mismatch")
        if {x.identity for x in support} & {x.identity for x in query}:
            raise ProtocolError("Support/query overlap")
        if len({x.family for x in support + query}) != 1:
            raise ProtocolError("Mixed episode families")
        return support, query


def write_dataset(path, public, gold, extra):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, rows in [("public_inputs.jsonl", public), ("evaluator_gold.jsonl", gold)]:
        payload = "".join(json.dumps(x, sort_keys=True) + "\n" for x in rows).encode()
        dest = path / name
        if dest.exists() and dest.read_bytes() != payload:
            raise ProtocolError("Immutable prepared data changed")
        if not dest.exists():
            dest.write_bytes(payload)
        files[name] = file_hash(dest)
    value = dict(rows=len(public), files=files, **extra)
    dest = path / "manifest.json"
    if dest.exists() and read(dest) != value:
        raise ProtocolError("Prepared manifest changed")
    write(dest, value)


def prepare_language(root):
    root = Path(root)
    source = root / "source_assets/language"
    manifest = read(source / "manifest.json")
    for name, sha in manifest["files"].items():
        if file_hash(source / name) != sha:
            raise ProtocolError("Frozen language roster changed")
    public = jsonlines(source / "public_inputs.jsonl")
    gold = jsonlines(source / "evaluator_gold.jsonl")
    if len(public) != 4992:
        raise ProtocolError("Expected all three frozen difficulty pools")
    for row in public:
        if {"target", "answer", "executable_problem"} & row.keys():
            raise ProtocolError("Gold in public input")
    write_dataset(
        root / "prepared/language",
        public,
        [dict(identity=x["identity"], target=x["target"]) for x in gold],
        dict(
            source_manifest_sha256=file_hash(source / "manifest.json"),
            modality="language",
        ),
    )


def corruption_ids(tasks):
    if len(tasks) != 512:
        raise ProtocolError("Source evolution must contain exactly 512 identities")
    return set(sorted(x.identity for x in tasks)[:128])


def training_order(tasks, seed):
    import numpy as np

    return [tasks[i] for i in np.random.default_rng(seed).permutation(len(tasks))]
