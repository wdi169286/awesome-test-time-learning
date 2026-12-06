"""Shared provenance, timing, and result output."""

import hashlib
import json
import platform
import random
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def utc():
    return datetime.now(UTC).isoformat()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def environment():
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "host": platform.node(),
        "utc": utc(),
        "gpu": [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ],
    }


class Records:
    def __init__(self, path):
        self.path = Path(path)
        if self.path.exists():
            raise FileExistsError(f"Refusing to overwrite prediction records {path}")
        self.stream = self.path.open("x", encoding="utf-8")

    def add(self, **record):
        self.stream.write(json.dumps(record, allow_nan=False) + "\n")
        self.stream.flush()

    def close(self):
        self.stream.close()


def elapsed(function, device="cpu"):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    result = function()
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    return result, (time.perf_counter() - start) * 1000
