"""Replay the complete, independent Study A cohort without opening Study B data."""
from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import json
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code/registered_studies"))
from supplement_v3.analysis import load_units
from supplement_v3.core import digest, paired_rows, summarize_seed_episode
from supplement_v3.validation import complete_units, validate_protocol

OUT = ROOT / "results/reliability"
DATA = ROOT / "results/raw/registered"
cfg = json.loads((DATA / "protocol.json").read_text())
validate_protocol(cfg)
assert cfg == json.loads((ROOT / "code/registered_studies/supplement_v3/protocol.json").read_text())
required = {f"A_{mode}_{seed}" for mode in ["language", "vision"] for seed in cfg["seeds"]}
assert {p.name for p in (DATA / "runs").glob("A_*")} == required
source = ROOT / "code/registered_studies/supplement_v3"
inherited = ROOT / "code/registered_studies/followup_v2"
source_hash = digest({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.glob("*.py")})
inherited_hash = digest({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inherited.glob("*.py")})
cells = defaultdict(list)
support_cells = defaultdict(list)
audited = []
rosters = {}
for name in sorted(required):
    folder = DATA / "runs" / name
    bound, units = load_units(folder)
    assert json.loads((folder / "status.json").read_text())["state"] == "complete"
    assert complete_units("A", cfg, units) and len(units) == 40
    assert bound["protocol_sha256"] == digest(cfg)
    assert bound["source_sha256"] == source_hash
    assert bound["inherited_source_sha256"] == inherited_hash
    mode, seed = bound["modality"], bound["seed"]
    manifest = json.loads((DATA / "prepared" / mode / "manifest.json").read_text())
    gate = json.loads((DATA / "admission" / (mode + ".json")).read_text())
    assert digest(gate) == bound["admission_sha256"] and gate["status"] == "passed"
    assert gate["protected_query_predictions"] == 0 and not gate["positive_gain_selection"]
    for unit in units:
        key, payload = unit["key"], unit["payload"]
        episode = key["episode"]
        if key["stage"] == "frozen":
            for quality in cfg["A"]["qualities"]:
                cells[mode, quality, "frozen", 0] += payload["records"]
            continue
        quality = key["quality"]
        assert len(payload["support_ids"]) == len(set(payload["support_ids"])) == 16
        roster = set(payload["support_ids"])
        roster_key = mode, episode
        if roster_key in rosters:
            assert rosters[roster_key] == roster
        rosters[roster_key] = roster
        assert len(payload["update_path"]["updates"]) == 32
        assert payload["update_path"]["initial_state_sha256"] != payload["update_path"]["final_state_sha256"]
        classes = 4 if mode == "language" else 2
        expected = {"clean": 1, "partial": .75, "uninformative": 1 / classes, "misleading": 0}
        assert payload["intervention"]["correctness"] == expected[quality]
        for arm, rows in payload["frozen_arms"].items():
            cells[mode, quality, arm, 0] += rows
        for point in payload["curve"]:
            assert len(point["records"]) == 32
            cells[mode, quality, point["arm"], point["step"]] += point["records"]
        for field in ["support_fit", "support_semantics"]:
            support_cells[mode, quality, field, 32] += [dict(r, seed=seed, episode=episode) for r in payload[field]]
    audited.append(dict(job=name, units=len(units), binding_sha256=digest(bound)))

estimates = []
def add(contrast, key, rows, expected_queries=32):
    counts = defaultdict(int)
    for row in rows:
        counts[row["seed"], row["episode"]] += 1
    assert len(counts) == 24 and set(counts.values()) == {expected_queries}
    assert {s for s, _ in counts} == set(cfg["seeds"])
    for metric in ["correct", "nll"]:
        result = summarize_seed_episode(rows, metric)
        # Independent replay using the standard library and the raw query records.
        independent = []
        for seed in cfg["seeds"]:
            episodes = []
            for episode in range(8):
                episodes.append(statistics.mean(r[metric] for r in rows if r["seed"] == seed and r["episode"] == episode))
            independent.append(statistics.mean(episodes))
        assert abs(result["mean"] - statistics.mean(independent)) < 1e-12
        assert abs(result["sd"] - statistics.stdev(independent)) < 1e-12
        estimates.append(dict(contrast=contrast, key=list(key), metric=metric, **result))

for key, rows in cells.items():
    add("absolute", key, rows)
for key, rows in support_cells.items():
    add("support", key, rows, expected_queries=16)
for mode in ["language", "vision"]:
    for quality in cfg["A"]["qualities"]:
        for step in [0, 8, 32]:
            for arm, reference in [("update_only", "frozen"), ("update_context", "context_all")]:
                pos, neg = cells[mode, quality, arm, step], cells[mode, quality, reference, 0]
                if step == 0:
                    assert all(abs(r["correct"]) < 1e-12 and abs(r["nll"]) < 1e-6 for r in paired_rows(pos, neg))
                add(arm + "_gain", (mode, quality, step), paired_rows(pos, neg))
        add("context_gain", (mode, quality), paired_rows(cells[mode, quality, "context_all", 0], cells[mode, quality, "frozen", 0]))
        add("context_vs_retrieval", (mode, quality), paired_rows(cells[mode, quality, "context_all", 0], cells[mode, quality, "retrieval4", 0]))
        if quality != "uninformative":
            left = paired_rows(cells[mode, quality, "update_context", 32], cells[mode, quality, "context_all", 0])
            right = paired_rows(cells[mode, "uninformative", "update_context", 32], cells[mode, "uninformative", "context_all", 0])
            add("quality_update_interaction", (mode, quality), paired_rows(left, right))
    for arm, step in [("context_all", 0), ("retrieval4", 0), ("update_only", 32), ("update_context", 32)]:
        add("clean_minus_misleading", (mode, arm, step), paired_rows(cells[mode, "clean", arm, step], cells[mode, "misleading", arm, step]))

result = dict(status="verified", protocol_sha256=digest(cfg),
              source_sha256=source_hash, inherited_source_sha256=inherited_hash,
              seeds=cfg["seeds"], episodes_per_model=8, queries_per_episode=32, primary_step=32,
              audited_jobs=audited, statistics="mean and sample SD of three seed means, paired differences before SD, ddof=1",
              estimates=estimates)
expected = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
assert result == expected, "Released reliability estimates differ from observation replay"
from diagnose_reliability import analyze as diagnose
diagnostic = diagnose()
assert diagnostic == json.loads((OUT / "nll_diagnostic.json").read_text(encoding="utf-8"))
folder = ROOT / "replay_output/reliability"
folder.mkdir(parents=True, exist_ok=True)
(folder / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps(dict(status="passed", jobs=len(audited), units=sum(r["units"] for r in audited),
                     aggregate_cells=len(estimates), query_records_checked=diagnostic["query_records_checked"])))
