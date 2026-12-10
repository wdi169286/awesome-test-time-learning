"""Single entry point. All experiment counts come from the frozen protocol."""

import argparse
import json
import os
import platform
from pathlib import Path

from .runtime import ProtocolError, protocol, read, write


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("prepare")
    s.add_argument("--modality", choices=["language", "vision", "both"], default="both")
    s.add_argument("--models-only", action="store_true")
    s.add_argument("--data-only", action="store_true")
    s.add_argument("--download-workers", type=int, default=8)
    for name in ["calibrate", "qualify", "e5a", "smoke", "validate-components"]:
        s = sub.add_parser(name)
        s.add_argument("--modality", choices=["language", "vision"], required=True)
        s.add_argument("--device", default="cuda:0")
        if name == "e5a":
            s.add_argument("--seed", type=int, required=True)
            s.add_argument(
                "--feedback", choices=["verified", "corrupted"], required=True
            )
    s = sub.add_parser("e4-context")
    s.add_argument("--device", default="cuda:0")
    s = sub.add_parser("all")
    s.add_argument("--modality", choices=["language", "vision", "both"], default="both")
    s.add_argument("--device", default="cuda:0")
    s.add_argument("--skip-e4", action="store_true")
    s = sub.add_parser("analyze")
    s.add_argument("--allow-incomplete", action="store_true")
    sub.add_parser("audit")
    s=sub.add_parser('audit-data')
    s.add_argument('--modality',choices=['language','vision'],required=True)
    sub.add_parser("plan")
    sub.add_parser("tests")
    s = sub.add_parser("recover-lock")
    s.add_argument("--job", required=True)
    return p


def prepare(root, modality, models_only=False, data_only=False, workers=8):
    from .assets import prepare_vision, stage_model
    from .data import prepare_language

    for mode in ["language", "vision"] if modality == "both" else [modality]:
        if not data_only:
            stage_model(root, mode)
        if not models_only:
            if mode == "language":
                prepare_language(root)
            else:
                prepare_vision(root, workers=workers)


def execute(args):
    root = args.root
    cfg, _ = protocol(root)
    if hasattr(args,'modality') and args.modality != 'both' and args.modality not in cfg['required_modalities']:
        raise ProtocolError('Modality outside this immutable candidate scope')
    if args.command == "prepare":
        prepare(
            root, args.modality, args.models_only, args.data_only, args.download_workers
        )
        result = {"status": "prepared"}
    elif args.command == "calibrate":
        from .study import calibrate

        row = calibrate(root, args.modality, args.device)
        result = {
            k: row[k]
            for k in [
                "status",
                "modality",
                "level",
                "selected_reference",
                "protected_predictions",
            ]
        }
    elif args.command == "qualify":
        from .qualification import qualify
        result=qualify(root,args.modality,args.device)
    elif args.command == "e5a":
        from .study import run_e5

        result = run_e5(root, args.modality, args.seed, args.feedback, args.device)
    elif args.command == "e4-context":
        raise ProtocolError('E4 context is already complete and reused from immutable v1')
    elif args.command == "smoke":
        from .validation import smoke

        result = smoke(root, args.modality, args.device)
    elif args.command == "validate-components":
        from .components import validate_components

        result = validate_components(root, args.modality, args.device)
    elif args.command == "tests":
        import unittest

        from . import tests

        suite = unittest.defaultTestLoader.loadTestsFromModule(tests)
        run = unittest.TextTestRunner(verbosity=2).run(suite)
        result = dict(
            status="passed" if run.wasSuccessful() else "failed", tests=run.testsRun
        )
        if not run.wasSuccessful():
            raise SystemExit(1)
    elif args.command == "plan":
        result = dict(
            required={
                "e4_context_predictions": 768 if cfg.get('require_e4_here') else 0,
                "e5a_lineages": len(cfg['required_modalities'])*len(cfg['evolution_seeds'])*len(cfg['evolution']['feedback']),
                "e5a_units_per_lineage": 241,
                "e5a_transfer_fits_per_lineage": 224,
                "producer_steps_per_lineage": 128,
                "student_steps_per_fit": cfg['transfer']['steps'],
                "producer_checkpoints": cfg["evolution"]["checkpoints"],
                "student_checkpoints": cfg["transfer"]["checkpoints"],
            },
            admission_gated=True,
            e5b="excluded",
            models=cfg["models"],
        )
    elif args.command == "all":
        raise ProtocolError('Use the audited persistent queue; it enforces every pre-inference validation stage')
    elif args.command == "analyze":
        from .analysis import analyze

        result = analyze(root, args.allow_incomplete)
    elif args.command == 'audit-data':
        from .dataaudit import audit_data
        result=audit_data(root,args.modality)
    elif args.command == "audit":
        from .validation import audit

        result = audit(root)
    else:
        job = root / "runs" / args.job
        if not job.resolve().is_relative_to((root / "runs").resolve()):
            raise ProtocolError("Unsafe job path")
        owner = read(job / "ACTIVE.lock")
        if owner["host"] != platform.node():
            raise ProtocolError("Recover on the owner host")
        try:
            os.kill(owner["pid"], 0)
        except ProcessLookupError:
            pass
        else:
            raise ProtocolError("Owner PID is alive; cannot release its lock")
        (job / "ACTIVE.lock").unlink()
        result = {"status": "stale_lock_released", "owner": owner}
    print(json.dumps(result, allow_nan=False), flush=True)


def main():
    args = parser().parse_args()
    if args.command in [
        "calibrate",
        "qualify",
        "e5a",
        "smoke",
        "validate-components",
        "e4-context",
        "all",
    ]:
        from .runtime import gpu_lease

        with gpu_lease(args.root, args.device):
            execute(args)
    else:
        execute(args)


if __name__ == "__main__":
    main()
