"""Frozen label-independent features, deterministic top-k, and explicit bank labels."""

from pathlib import Path

import numpy as np

from .runtime import ProtocolError, fingerprint, read, write


class Retriever:
    def __init__(self, engine, root, tasks):
        self.engine = engine
        self.root = Path(root) / "feature_cache"
        self.tasks = list(tasks)
        if not self.tasks:
            raise ProtocolError("Empty retrieval bank")
        self.features = self.encode(self.tasks)

    def encode(self, tasks):
        vectors = []
        for task in tasks:
            key = fingerprint(
                dict(
                    cache_schema="frozen-features-v2-hash-checked",
                    task=task.public(),
                    model=self.engine.model_manifest["files"],
                    vision=self.engine.vision,
                    legacy=self.engine.legacy,
                    processor=(
                        self.engine.cfg["vision"]["processor"]
                        if self.engine.vision and not self.engine.legacy
                        else None
                    ),
                )
            )
            path = self.root / (key + ".json")
            if path.exists():
                entry = read(path)
                row = entry["payload"]
                if (
                    entry["input_binding"] != key
                    or fingerprint(row) != entry["payload_sha256"]
                ):
                    raise ProtocolError("Frozen feature cache corrupted")
            else:
                mark = self.engine.ledger.mark()
                with self.engine.frozen():
                    row = self.engine.predict([task], features=True)[0]
                write(
                    path,
                    {
                        "input_binding": key,
                        "payload": row,
                        "payload_sha256": fingerprint(row),
                        "creation_cost": self.engine.ledger.summary(mark),
                    },
                )
            vectors.append(row["feature"])
        x = np.asarray(vectors, dtype=np.float32)
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        if not np.isfinite(x).all() or np.any(norm == 0):
            raise ProtocolError("Invalid frozen feature")
        return x / norm

    def contexts(self, queries, labels, k=4):
        if len(labels) != len(self.tasks):
            raise ProtocolError("Retrieval label cardinality")
        with self.engine.ledger.measure("retrieval_features_and_search"):
            features = self.encode(queries)
            similarity = features @ self.features.T
            out = []
            for i, query in enumerate(queries):
                ranked = sorted(
                    range(len(self.tasks)),
                    key=lambda j: (-float(similarity[i, j]), self.tasks[j].identity),
                )
                ranked = [j for j in ranked if self.tasks[j].identity != query.identity]
                if len(ranked) < k:
                    raise ProtocolError("Too few disjoint examples")
                out.append([(self.tasks[j], int(labels[j])) for j in ranked[:k]])
        return out
