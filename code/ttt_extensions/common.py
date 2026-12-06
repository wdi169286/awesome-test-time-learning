"""Provenance and isolated-run helpers for the new mechanism interventions."""

import ast
import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def now():
    return datetime.now(timezone.utc).isoformat()


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def official_functions(path, names, namespace):
    """Execute only selected, unmodified function/class ASTs, avoiding optional runners."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    nodes = [
        n
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names
    ]
    assert {n.name for n in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


class Jsonl:
    def __init__(self, path):
        self.file = Path(path).open("x", encoding="utf-8")
        self.count = 0

    def add(self, **row):
        self.file.write(
            json.dumps(dict(status="measured", **row), allow_nan=False) + "\n"
        )
        self.file.flush()
        self.count += 1

    def close(self):
        self.file.close()


def timed(fn):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.perf_counter()
    value = fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return value, (time.perf_counter() - t) * 1000


def source_root():
    return Path(json.loads((HERE / "runtime.json").read_text())["source_root"])


def original_root():
    return Path(json.loads((HERE / "runtime.json").read_text())["original_root"])


def env():
    return dict(
        python=sys.version,
        torch=torch.__version__,
        numpy=np.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    )
