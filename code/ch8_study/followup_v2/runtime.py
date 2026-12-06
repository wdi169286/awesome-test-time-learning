"""Immutable bindings, atomic units, resource ledger and resumable job state."""

import contextlib
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np


class ProtocolError(RuntimeError):
    pass


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + str(os.getpid()) + ".partial")
    with temp.open("w", encoding="utf-8") as f:
        f.write(json.dumps(value, indent=2, allow_nan=False))
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def jsonlines(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def seed(value):
    import torch

    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def environment():
    result = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {},
    }
    for name in [
        "torch",
        "transformers",
        "peft",
        "accelerate",
        "huggingface-hub",
        "safetensors",
        "numpy",
        "Pillow",
        "scipy",
        "requests",
        "matplotlib",
    ]:
        try:
            result["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result["packages"][name] = None
    return result


def protocol(root):
    p = Path(root) / "protocol/followup_protocol.json"
    v = read(p)
    if v["version"] != "followup-freeze-v2-20261205":
        raise ProtocolError("Unsupported protocol version")
    return v, file_hash(p)


class Ledger:
    """Work counts are additive; allocator and process memory peaks are separate."""

    def __init__(self, device=None):
        self.device = device
        self.events = []
        self._stack = []

    @contextlib.contextmanager
    def measure(self, kind, **counts):
        import torch

        cuda = (
            self.device is not None
            and str(self.device).startswith("cuda")
            and torch.cuda.is_available()
        )
        if cuda:
            torch.cuda.synchronize(self.device)
            if not self._stack:
                torch.cuda.reset_peak_memory_stats(self.device)
        start = time.perf_counter()
        event = dict(kind=kind, **counts)
        frame = {"children": 0.0}
        self._stack.append(frame)
        try:
            yield event
        except BaseException:
            event["failed"] = True
            raise
        finally:
            if cuda:
                torch.cuda.synchronize(self.device)
                event["peak_allocated_mib"] = (
                    torch.cuda.max_memory_allocated(self.device) / 2**20
                )
                event["peak_reserved_mib"] = (
                    torch.cuda.max_memory_reserved(self.device) / 2**20
                )
                try:
                    result = subprocess.run(
                        [
                            "nvidia-smi",
                            "--query-compute-apps=pid,used_memory",
                            "--format=csv,noheader,nounits",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=5,
                    )
                    event["process_gpu_mib"] = max(
                        [
                            float(x.split(",")[1])
                            for x in result.stdout.splitlines()
                            if x.split(",")[0].strip() == str(os.getpid())
                        ]
                        or [0.0]
                    )
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    event["process_gpu_mib"] = None
            elapsed = time.perf_counter() - start
            self._stack.pop()
            event["inclusive_wall_seconds"] = elapsed
            event["wall_seconds"] = max(0.0, elapsed - frame["children"])
            if self._stack:
                self._stack[-1]["children"] += elapsed
            self.events.append(event)

    def mark(self):
        return len(self.events)

    def since(self, mark):
        return self.events[mark:]

    def summary(self, mark=0):
        events = self.events[mark:]
        fields = [
            "text_input_tokens",
            "image_tokens",
            "output_tokens",
            "samples",
            "verifier_calls",
            "forward_calls",
            "backward_calls",
            "optimizer_steps",
            "wall_seconds",
        ]
        out = {k: sum(e.get(k, 0) for e in events) for k in fields}
        for key in ["peak_allocated_mib", "peak_reserved_mib", "process_gpu_mib"]:
            values = [e[key] for e in events if e.get(key) is not None]
            out[key] = max(values) if values else None
        out["events"] = len(events)
        return out


class Job:
    def __init__(self, root, name, binding):
        if "/" in name or "\\" in name or name in [".", ".."]:
            raise ProtocolError("Invalid job name")
        self.path = Path(root) / "runs" / name
        self.path.mkdir(parents=True, exist_ok=True)
        self.binding = binding
        self.tag = fingerprint(binding)
        self.lock = self.path / "ACTIVE.lock"
        self.started = None
        self.ledgers = []

    def __enter__(self):
        try:
            fd = os.open(self.lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            raise ProtocolError(
                "Job locked; inspect owner and use recover-lock after confirming it exited"
            )
        with os.fdopen(fd, "w") as f:
            f.write(
                canonical(dict(pid=os.getpid(), host=platform.node(), binding=self.tag))
            )
        bound = self.path / "binding.json"
        if bound.exists() and read(bound) != self.binding:
            self.lock.unlink()
            raise ProtocolError(
                "Job/source/protocol binding changed; use a new job name"
            )
        write(bound, self.binding)
        self.started = time.time()
        write(
            self.path / "status.json",
            dict(
                state="running", binding=self.tag, pid=os.getpid(), started=self.started
            ),
        )
        return self

    def __exit__(self, kind, error, tb):
        value = dict(
            state="complete" if kind is None else "failed",
            binding=self.tag,
            started=self.started,
            finished=time.time(),
        )
        if kind:
            value.update(
                error_type=kind.__name__,
                error=str(error),
                traceback="".join(traceback.format_exception(kind, error, tb))[-16000:],
            )
        for ledger in self.ledgers:
            write(
                self.path / "attempt_costs" / (str(time.time_ns()) + ".json"),
                dict(
                    job_binding=self.tag,
                    state=value["state"],
                    summary=ledger.summary(),
                    events=ledger.events,
                ),
            )
        write(self.path / "status.json", value)
        self.lock.unlink(missing_ok=True)

    def unit_path(self, key):
        return self.path / "units" / (fingerprint(key) + ".json")

    def cached(self, key):
        p = self.unit_path(key)
        if not p.exists():
            return None
        row = read(p)
        if row["job_binding"] != self.tag or row["key"] != key:
            raise ProtocolError("Unit binding mismatch")
        if fingerprint(row["payload"]) != row["payload_sha256"]:
            raise ProtocolError("Unit payload corrupted")
        return row["payload"]

    def save(self, key, payload):
        if self.cached(key) is not None:
            raise ProtocolError("Completed unit cannot be overwritten")
        write(
            self.unit_path(key),
            dict(
                job_binding=self.tag,
                key=key,
                payload=payload,
                payload_sha256=fingerprint(payload),
            ),
        )

    def event(self, event):
        path = self.path / "events.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(canonical(dict(time=time.time(), **event)) + "\n")
            f.flush()


@contextlib.contextmanager
def gpu_lease(root, device):
    """One of our jobs per host/device; never terminates unrelated processes."""
    import fcntl
    # Provider instances can share both storage and hostname. The physical GPU
    # UUID, rather than hostname or a local cuda:0 alias, identifies the resource.
    index=int(str(device).split(':')[1]) if ':' in str(device) else 0
    visible=os.environ.get('CUDA_VISIBLE_DEVICES')
    identifier=visible.split(',')[index].strip() if visible else str(index)
    result=subprocess.run(['nvidia-smi','-i',identifier,'--query-gpu=uuid','--format=csv,noheader'],
                          capture_output=True,text=True,timeout=10,check=True)
    uuid=result.stdout.strip()
    if not uuid.startswith(('GPU-','MIG-')) or '\n' in uuid:
        raise ProtocolError('Cannot identify the exclusive physical GPU resource')
    path = (
        Path(root).parent
        / "followup_gpu_leases"
        / (uuid + ".lock")
    )
    path.parent.mkdir(exist_ok=True)
    with path.open("a+") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        f.seek(0)
        f.truncate()
        f.write(canonical(dict(pid=os.getpid(), host=platform.node(), device=device)))
        f.flush()
        try:
            yield
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def binding(root, operation, **kwargs):
    _, ph = protocol(root)
    directory = Path(__file__).resolve().parent
    source = {p.name: file_hash(p) for p in sorted(directory.glob("*.py"))}
    return dict(
        operation=operation,
        protocol_sha256=ph,
        source_sha256=fingerprint(source),
        source_files=source,
        **kwargs,
    )
