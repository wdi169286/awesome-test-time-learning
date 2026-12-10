"""Complete-cohort mean/SD estimates and paired mechanism contrasts."""
from collections import defaultdict
from pathlib import Path
import csv
import json

from .core import digest, paired_rows, read, summarize_seed_episode, write
from .validation import complete_units


def load_units(folder):
    binding = read(folder / "binding.json")
    tag = digest(binding)
    units = []
    for p in sorted((folder / "units").glob("*.json")):
        d = read(p)
        if d["job_binding"] != tag or digest(d["payload"]) != d["payload_sha256"] or p.stem != digest(d["key"]):
            raise ValueError("Job unit integrity")
        units.append(d)
    return binding, units


def analyze(root, cfg, require_complete=True):
    root = Path(root)
    a, b = defaultdict(list), defaultdict(list)
    jobs, incomplete = [], []
    for folder in sorted((root / "runs").glob("[AB]_*")):
        bound, units = load_units(folder)
        study, mode, seed = bound["operation"], bound["modality"], bound["seed"]
        expected = cfg["A"]["episodes"] * 5 if study == "A" else 5 + 4 + 8 * len(cfg["B"]["probe_conditions"])
        if read(folder / "status.json")["state"] != "complete" or not complete_units(study, cfg, units):
            incomplete.append(folder.name)
            continue
        jobs.append(folder.name)
        for unit in units:
            key, payload = unit["key"], unit["payload"]
            if study == "A":
                if key["stage"] == "frozen":
                    for quality in cfg["A"]["qualities"]:
                        a[mode, quality, "frozen", 0] += payload["records"]
                else:
                    quality = key["quality"]
                    for arm, rows in payload["frozen_arms"].items():
                        a[mode, quality, arm, 0] += rows
                    for point in payload["curve"]:
                        a[mode, quality, point["arm"], point["step"]] += point["records"]
            elif key["stage"] == "transfer":
                tag = (mode, bound["reference"], bound["feedback"], key["group"], key["producer_step"], key["history"])
                for point in payload["curve"]:
                    b[tag + ("updated", point["step"])] += point["records"]
                b[tag + ("frozen", 0)] += payload["frozen"]
                b[tag + ("context", 0)] += payload["context"]
    expected_jobs = 2 * len(cfg["seeds"]) * (1 + 2 * 2)
    if require_complete and (len(jobs) != expected_jobs or incomplete):
        raise ValueError("Formal analysis requires all thirty complete A/B jobs")
    if len(jobs) != expected_jobs or incomplete:
        coverage = dict(status="partial_excluded_from_formal_reporting", complete_jobs=jobs,
                        incomplete_jobs=incomplete, expected_jobs=expected_jobs, estimates=[])
        write(root / "analysis" / "coverage.json", coverage)
        return coverage
    estimates = []
    def add(study, contrast, key, rows):
        for metric in ["correct", "nll"]:
            stat = summarize_seed_episode(rows, metric)
            if set(map(int, stat["seed_means"])) != set(cfg["seeds"]):
                raise ValueError("Formal independent seed count")
            estimates.append(dict(study=study, contrast=contrast, key=list(key), metric=metric, **stat))
    for key, rows in a.items():
        add("A", "absolute", key, rows)
    for mode in ["language", "vision"]:
        for quality in cfg["A"]["qualities"]:
            contrasts = [
                ("evidence_gain", (mode, quality, "context_all", 0), (mode, quality, "frozen", 0)),
                ("incremental_update", (mode, quality, "update_context", 32), (mode, quality, "context_all", 0)),
                ("internalized_gain", (mode, quality, "update_only", 32), (mode, quality, "frozen", 0)),
                ("context_vs_retrieval", (mode, quality, "context_all", 0), (mode, quality, "retrieval4", 0)),
            ]
            for name, pos, neg in contrasts:
                if pos in a and neg in a:
                    add("A", name, (mode, quality), paired_rows(a[pos], a[neg]))
            if quality != "uninformative" and (mode, quality, "update_context", 32) in a:
                delta = paired_rows(a[mode, quality, "update_context", 32], a[mode, quality, "context_all", 0])
                reference = paired_rows(a[mode, "uninformative", "update_context", 32], a[mode, "uninformative", "context_all", 0])
                add("A", "quality_update_interaction", (mode, quality), paired_rows(delta, reference))
    for key, rows in b.items():
        add("B", "absolute", key, rows)
        mode, reference, feedback, group, step, history, arm, budget = key
        if arm != "updated":
            continue
        common = (mode, reference, feedback, group)
        initial = common + (0, history, arm, budget)
        frozen = common + (step, history, "frozen", 0)
        context = common + (step, history, "context", 0)
        add("B", "learning_gain", key, paired_rows(rows, b[frozen]))
        add("B", "update_vs_context", key, paired_rows(rows, b[context]))
        add("B", "producer_transfer", key, paired_rows(rows, b[initial]))
        if reference == "current":
            fixed = (mode, "initial", feedback, group, step, history, arm, budget)
            if fixed in b:
                fixed_initial = (mode, "initial", feedback, group, 0, history, arm, budget)
                current_gain = paired_rows(rows, b[initial])
                fixed_gain = paired_rows(b[fixed], b[fixed_initial])
                add("B", "endogenous_path", key, paired_rows(current_gain, fixed_gain))
        if history:
            cleared = common + (step, False, arm, budget)
            add("B", "history_access", key, paired_rows(rows, b[cleared]))
    result = dict(status="complete" if len(jobs) == expected_jobs and not incomplete else "partial_excluded_from_formal_reporting",
                  protocol_sha256=digest(cfg), complete_jobs=jobs, incomplete_jobs=incomplete, expected_jobs=expected_jobs,
                  statistics="sample SD of independent seed means, ddof=1", estimates=estimates)
    write(root / "analysis" / "summary.json", result)
    path = root / "analysis" / "summary.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["study", "contrast", "key", "metric", "mean", "sd", "seeds", "episodes_per_seed"])
        writer.writeheader()
        for row in estimates:
            writer.writerow({name: json.dumps(row[name]) if name == "key" else row[name] for name in writer.fieldnames})
    return result
