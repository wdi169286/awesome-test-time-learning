"""Recompute E4 answer distributions and verify gold-label scoring and seed traces."""
from collections import Counter, defaultdict
from pathlib import Path
import gzip
import hashlib
import json
import math
import statistics

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def analyze():
    groups = defaultdict(list)
    sources, traces = {}, []
    checked = 0
    for mode, job in [("language", "feedback_00_main_v2"),
                      ("vision", "feedback_vision_00_main_v3")]:
        folder = ROOT / "results/raw/main" / job
        cohorts = read(folder / "cohorts.json")
        gold = {(split, row["identity"]): row["target"]
                for split, rows in cohorts.items() for row in rows}
        path = folder / "records.jsonl.gz"
        sources[job] = hashlib.sha256(path.read_bytes()).hexdigest()
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                assert row["target"] == gold[row["split"], row["unit"]]
                assert row["correct"] == (row["prediction"] == row["target"])
                if row["logits"] is not None:
                    logits = row["logits"]
                    assert len(logits) == 4 and all(map(math.isfinite, logits))
                    assert row["prediction"] == max(range(4), key=logits.__getitem__)
                    maximum = max(logits)
                    log_z = maximum + math.log(sum(math.exp(v - maximum) for v in logits))
                    assert math.isclose(row["nll"], log_z - logits[row["target"]],
                                        rel_tol=1e-6, abs_tol=2e-5)
                    groups[(mode, row["feedback"], row["split"],
                            row["method"], row["seed"])].append(row)
                checked += 1
        updates = defaultdict(list)
        for line in (folder / "updates.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            updates[row["feedback"], row["seed"]].append(row)
        for (feedback, seed), rows in sorted(updates.items()):
            assert len(rows) == 32 and [r["step"] for r in rows] == list(range(32))
            check = read(folder / f"update_check_{seed}_{feedback}.json")
            assert check["effective_update"] and check["adapter_delta_l2"] > 0
            traces.append(dict(model=mode, feedback=feedback, seed=seed,
                               updates=len(rows), trace_sha256=fingerprint(rows),
                               adapter_delta_l2=check["adapter_delta_l2"]))
    cells = []
    for (mode, feedback, split, method, seed), rows in sorted(groups.items()):
        rows.sort(key=lambda row: row["unit"])
        assert len(rows) == 128 and len({r["unit"] for r in rows}) == 128
        cells.append(dict(model=mode, feedback=feedback, split=split, method=method,
                          seed=seed, queries=len(rows), correct=sum(r["correct"] for r in rows),
                          accuracy=100 * statistics.fmean(r["correct"] for r in rows),
                          predicted_counts=dict(sorted(Counter("ABCD"[r["prediction"]] for r in rows).items())),
                          gold_counts=dict(sorted(Counter("ABCD"[r["target"]] for r in rows).items())),
                          mean_nll=statistics.fmean(r["nll"] for r in rows),
                          prediction_sha256=fingerprint([r["prediction"] for r in rows]),
                          logits_sha256=fingerprint([r["logits"] for r in rows])))
    for mode in ("language", "vision"):
        for feedback in ("agreement", "verifier", "corrupted_verifier"):
            selected = [r for r in traces if r["model"] == mode and r["feedback"] == feedback]
            assert {r["seed"] for r in selected} == {6201, 6202, 6203}
            assert len({r["trace_sha256"] for r in selected}) == 3
    return dict(status="passed", query_records_checked=checked,
                source_sha256=sources, seed_traces=traces, per_seed_cells=cells)


if __name__ == "__main__":
    result = analyze()
    assert result == read(ROOT / "results/feedback/diagnostic.json")
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("source_sha256", "seed_traces", "per_seed_cells")}))
