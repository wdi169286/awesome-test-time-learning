"""Run the frozen evidence/recursion study from an immutable release."""
import argparse
from pathlib import Path
import json

from .core import read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--modality", choices=["language", "vision"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--reference", choices=["initial", "current"])
    parser.add_argument("--feedback", choices=["verified", "corrupted"])
    parser.add_argument("--legacy", type=Path)
    parser.add_argument("--test-group", type=int)
    parser.add_argument("command", choices=["prepare", "verify-models", "tests", "smoke", "calibrate", "A", "B", "analyze", "queue"])
    args = parser.parse_args()
    cfg = read(args.root / "protocol.json")
    from .validation import validate_protocol
    validate_protocol(cfg)
    if args.command in ["prepare", "smoke", "calibrate", "A", "B"] and args.modality is None:
        parser.error("This command requires a declared model interface")
    if args.command == "prepare" and args.legacy is None:
        parser.error("Preparation requires the legacy cohort exclusion root")
    if args.command in ["A", "B"] and args.seed not in cfg["seeds"]:
        parser.error("Seed is not in the frozen protocol")
    if args.command == "prepare":
        from .data import prepare
        result = prepare(args.root, cfg, args.modality, args.legacy)
    elif args.command == "verify-models":
        from .backend import verify_models
        result = verify_models(args.root, cfg)
    elif args.command == "tests":
        from .tests import run_tests
        result = run_tests(args.test_group)
    elif args.command == "calibrate":
        from .study import calibrate
        result = calibrate(args.root, cfg, args.modality, args.device)
    elif args.command == "smoke":
        from .smoke import smoke
        result = smoke(args.root, cfg, args.modality, args.device)
    elif args.command == "A":
        from .study import run_a
        result = run_a(args.root, cfg, args.modality, args.seed, args.device)
    elif args.command == "B":
        from .study import run_b
        if args.reference is None or args.feedback is None:
            parser.error("B requires reference and feedback")
        result = run_b(args.root, cfg, args.modality, args.seed, args.reference, args.feedback, args.device)
    elif args.command == "analyze":
        from .analysis import analyze
        result = analyze(args.root, cfg)
    else:
        from .queue import run_queue
        result = run_queue(args.root, cfg, args.device)
    print(json.dumps(result, default=str))


if __name__ == "__main__":
    main()
