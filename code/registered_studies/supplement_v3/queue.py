"""Persistent one-GPU queue with resource waits and exact release binding."""
from pathlib import Path
import os
import platform
import shutil
import subprocess
import sys
import time

from .core import digest, read, write
from .data import file_hash


def schedule(cfg):
    jobs = []
    for modality in ["language", "vision"]:
        jobs.append(dict(command="smoke", modality=modality))
    for modality in ["language", "vision"]:
        jobs.append(dict(command="calibrate", modality=modality))
    for seed in cfg["seeds"]:
        for modality in ["language", "vision"]:
            jobs.append(dict(command="A", modality=modality, seed=seed))
    for seed in cfg["seeds"]:
        for feedback in ["verified", "corrupted"]:
            for reference in ["current", "initial"]:
                for modality in ["language", "vision"]:
                    jobs.append(dict(command="B", modality=modality, seed=seed, reference=reference, feedback=feedback))
    return jobs


def recover_locks(root):
    for path in (Path(root) / "runs").glob("*/ACTIVE.lock"):
        owner = read(path)
        if owner["host"] != platform.node():
            raise ValueError("Stale lock needs its original host")
        try:
            os.kill(owner["pid"], 0)
        except ProcessLookupError:
            path.unlink()
        else:
            raise ValueError("Live experiment owns the job")


def run_queue(root, cfg, device):
    import fcntl
    from followup_v2.runtime import gpu_lease
    root = Path(root)
    release = Path(__file__).resolve().parent.parent
    manifest = read(release / "release.json")
    for name, sha in manifest["files"].items():
        if file_hash(release / name) != sha:
            raise ValueError("Immutable release changed")
    tests = read(root / "validation" / "tests.json")
    if tests["status"] != "passed" or tests["release_sha256"] != manifest["sha256"]:
        raise ValueError("This exact release has not passed validation")
    queue = root / "queue"
    queue.mkdir(exist_ok=True)
    with (queue / "WORKER.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = dict(state="running", pid=os.getpid(), host=platform.node(), release_sha256=manifest["sha256"],
                     protocol_sha256=digest(cfg), started=time.time(), total_jobs=len(schedule(cfg)), completed=[])
        for index, spec in enumerate(schedule(cfg)):
            state.update(current=spec, job_index=index, updated=time.time())
            write(queue / "status.json", state)
            while True:
                free = shutil.disk_usage(root).free / 2**30
                result = subprocess.run(["nvidia-smi", "-i", device.split(":")[-1], "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                        capture_output=True, text=True, check=True, timeout=20)
                gpu_free = int(result.stdout.strip())
                if free >= cfg["resources"]["minimum_free_gib"] and gpu_free >= cfg["resources"]["minimum_gpu_free_mib"]:
                    break
                state.update(state="waiting_for_resources", disk_free_gib=free, gpu_free_mib=gpu_free, updated=time.time())
                write(queue / "status.json", state)
                time.sleep(20)
            with gpu_lease(root / "lease_anchor", device):
                result = subprocess.run(["nvidia-smi", "-i", device.split(":")[-1], "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                        capture_output=True, text=True, check=True, timeout=20)
                if int(result.stdout.strip()) < cfg["resources"]["minimum_gpu_free_mib"]:
                    raise RuntimeError("GPU memory changed after acquiring its lease; safe restart required")
                recover_locks(root)
                command = [sys.executable, "-m", "supplement_v3", "--root", str(root), "--device", device]
                for key, value in spec.items():
                    if key != "command":
                        command += ["--" + key, str(value)]
                command.append(spec["command"])
                log = queue / (f"{index:02d}_{spec['command']}_{spec['modality']}.log")
                state.update(state="running", log=str(log), updated=time.time())
                write(queue / "status.json", state)
                with log.open("a") as stream:
                    child = subprocess.Popen(command, cwd=release, stdout=stream, stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL, env=dict(os.environ, PYTHONPATH=str(release), PYTHONUNBUFFERED="1"))
                    state["child_pid"] = child.pid
                    write(queue / "status.json", state)
                    while child.poll() is None:
                        state.update(updated=time.time())
                        write(queue / "status.json", state)
                        time.sleep(15)
                if child.returncode:
                    state.update(state="failed", returncode=child.returncode, updated=time.time())
                    write(queue / "status.json", state)
                    raise RuntimeError("Stage failed, preserved log " + str(log))
            state["completed"].append(spec)
            write(queue / "status.json", state)
        from .analysis import analyze
        analyze(root, cfg)
        state.update(state="complete", finished=time.time())
        write(queue / "status.json", state)
        return state
