"""Run one immutable experiment configuration with an exclusive result lock."""

import argparse
import fcntl
import json
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path

import controlled
import streams
import torch
import verify
from common import digest, environment, utc, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config_path = Path(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = Path("results") / config["run_id"]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "status.json").exists():
            raise FileExistsError(
                "Run identifier already exists. Use a new identifier for a retry."
            )
        torch.set_num_threads(config.get("cpu_threads", 2))
        for device in config.get("gpu_devices", []):
            torch.cuda.set_per_process_memory_fraction(0.5, device)
            torch.cuda.reset_peak_memory_stats(device)
        source_hashes = {
            path.name: digest(path)
            for path in sorted(Path(__file__).parent.glob("*.py"))
        }
        with tarfile.open(output / "source.tgz", "w:gz") as archive:
            for path in sorted(Path(__file__).parent.glob("*.py")):
                archive.add(path, arcname=path.name)
            archive.add(config_path, arcname="config.json")
        write_json(
            output / "manifest.json",
            {
                "status": "measured",
                "task_families": config["families"],
                "task_distribution": "specified by each family configuration and data provenance",
                "config": config,
                "config_sha256": digest(config_path),
                "source_sha256": source_hashes,
                "environment": environment(),
            },
        )
        with (output / "requirements.lock.txt").open("w") as lockfile:
            subprocess.run(
                [sys.executable, "-m", "pip", "freeze"], stdout=lockfile, check=True
            )
        status = {
            "state": "running",
            "started_utc": utc(),
            "run_id": config["run_id"],
            "stages": {},
        }
        write_json(output / "status.json", status)
        try:
            verify.run(output / "verification.json")
            status["stages"]["verification"] = "passed"
            write_json(output / "status.json", status)
            functions = {
                "regression": controlled.regression,
                "cotraining": controlled.cotraining,
                "streams": streams.run,
            }
            for family in config["families"]:
                if family == "backbones":
                    import backbones

                    function = backbones.run
                elif family == "natural":
                    import natural

                    function = natural.run
                elif family == "prior":
                    import prior_control

                    function = prior_control.run
                elif family == "uncertainty":
                    import uncertainty

                    function = uncertainty.run
                elif family == "retention_language":
                    import retention_language

                    function = retention_language.run
                elif family == "protocol_control":
                    import protocol_control

                    function = protocol_control.run
                elif family == "generation_control":
                    import generation_control

                    function = generation_control.run
                elif family == "oracle":
                    import oracle_control

                    function = oracle_control.run
                elif family == "feature_control":
                    import feature_control

                    function = feature_control.run
                else:
                    function = functions[family]
                status["active_family"] = family
                write_json(output / "status.json", status)
                start = time.perf_counter()
                result = function(config[family], output)
                status["stages"][family] = {
                    "state": "complete",
                    "seconds": time.perf_counter() - start,
                    "result": result,
                }
                write_json(output / "status.json", status)
                print(
                    json.dumps({"family": family, **status["stages"][family]}),
                    flush=True,
                )
            status["state"] = "complete"
            status["completed_utc"] = utc()
            status["peak_allocated_mib"] = {
                str(device): torch.cuda.max_memory_allocated(device) / 1024**2
                for device in config.get("gpu_devices", [])
            }
            status.pop("active_family", None)
        except Exception:
            status["state"] = "failed"
            status["failure_utc"] = utc()
            status["exception"] = traceback.format_exc()
            raise
        finally:
            write_json(output / "status.json", status)


if __name__ == "__main__":
    main()
