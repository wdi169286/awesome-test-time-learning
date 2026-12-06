"""Immutable run directories and fail-closed execution for new extension cases."""

import argparse
import json
import shutil
import traceback

import torch

from common import HERE, env, now, save, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--cases", default="bias,vlm,language")
    args = parser.parse_args()
    assert args.run_id.replace("_", "").isalnum()
    config = json.loads((HERE / "PROTOCOL.json").read_text())
    torch.set_num_threads(config["cpu_threads"])
    torch.cuda.set_device(config["gpu"])
    out = HERE / "results" / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    files = [p for p in HERE.glob("*") if p.suffix in [".py", ".json"]]
    code = out / "source"
    code.mkdir()
    for path in files:
        shutil.copy2(path, code / path.name)
    manifest = dict(
        run_id=args.run_id,
        started_utc=now(),
        protocol=config,
        environment=env(),
        source_sha256={p.name: sha(p) for p in files},
    )
    save(out / "manifest.json", manifest)
    state = dict(state="running", started_utc=now(), stages={})
    save(out / "status.json", state)
    try:
        for case in args.cases.split(","):
            module = __import__(case)
            target = out / case
            target.mkdir()
            state["active_case"] = case
            save(out / "status.json", state)
            result = module.run(config, target)
            state["stages"][case] = dict(
                state="complete", result=result, completed_utc=now()
            )
            save(out / "status.json", state)
        state.update(state="complete", completed_utc=now())
    except BaseException:
        state.update(
            state="failed", failure_utc=now(), exception=traceback.format_exc()
        )
        raise
    finally:
        save(out / "status.json", state)


if __name__ == "__main__":
    main()
