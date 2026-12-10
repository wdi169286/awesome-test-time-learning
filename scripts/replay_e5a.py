"""Audit every registered B lineage and independently replay paired mean/SD cells."""
from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/e5a"
DATA = ROOT / "results/raw/registered"
sys.path.insert(0, str(ROOT / "code/registered_studies"))
from supplement_v3.analysis import load_units
from supplement_v3.core import digest, feedback_targets, select_evidence
from supplement_v3.validation import complete_units, validate_protocol


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def paired(left, right):
    key = lambda r: (r["seed"], r["episode"], r["identity"])
    a, b = {key(r): r for r in left}, {key(r): r for r in right}
    assert len(a) == len(left) and len(b) == len(right) and a.keys() == b.keys()
    return [dict(seed=k[0], episode=k[1], identity=k[2],
                 correct=r["correct"]-b[k]["correct"], nll=r["nll"]-b[k]["nll"])
            for k, r in sorted(a.items())]


def independent(rows, metric):
    buckets = defaultdict(list)
    seen = set()
    for r in rows:
        key = r["seed"], r["episode"], r["identity"]
        assert key not in seen
        seen.add(key)
        buckets[key[:2]].append(r[metric])
    assert len(buckets) == 12 and set(len(v) for v in buckets.values()) == {32}
    by_seed = defaultdict(list)
    for (seed, _), values in buckets.items():
        by_seed[str(seed)].append(statistics.fmean(values))
    means = {s: statistics.fmean(v) for s, v in sorted(by_seed.items())}
    assert set(means) == {"8201", "8202", "8203"}
    return dict(mean=statistics.fmean(means.values()), sd=statistics.stdev(means.values()),
                seed_means=means, seeds=3, episodes_per_seed=4)


def analyze():
    cfg = read(DATA / "protocol.json")
    validate_protocol(cfg)
    assert cfg == read(ROOT / "code/registered_studies/supplement_v3/protocol.json")
    server = read(DATA / "analysis/summary.json")
    secondary = read(DATA / "analysis/secondary.json")
    assert server["status"] == secondary["status"] == "complete"
    assert server["incomplete_jobs"] == [] and len(server["complete_jobs"]) == 30
    source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in (ROOT / "code/registered_studies/supplement_v3").glob("*.py")}
    inherited = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in (ROOT / "code/registered_studies/followup_v2").glob("*.py")}
    expected = {f"B_{mode}_{seed}_{ref}_{fb}" for mode in ["language", "vision"]
                for seed in cfg["seeds"] for ref in cfg["B"]["references"] for fb in cfg["B"]["feedback"]}
    assert {p.name for p in (DATA / "runs").glob("B_*")} == expected
    gold, roster = {}, {}
    for mode in ["language", "vision"]:
        folder = DATA / "prepared" / mode
        manifest = read(folder / "manifest.json")
        for name, sha in manifest["files"].items():
            assert hashlib.sha256((folder/name).read_bytes()).hexdigest() == sha
        roster[mode] = {r["identity"]: r for r in map(json.loads, (folder/"public_inputs.jsonl").read_text().splitlines())}
        gold[mode] = {r["identity"]: r["target"] for r in map(json.loads, (folder/"gold.jsonl").read_text().splitlines())}
        assert len(roster[mode]) == len(gold[mode]) == 1536
        assert len({r["identity"] for r in roster[mode].values()}) == 1536
        for phase in ["source", "support", "query", "development"]:
            ids = {i for i, r in roster[mode].items() if r["study"] == "B" and r["phase"] == phase}
            assert len(ids) == {"source":512,"support":128,"query":256,"development":128}[phase]
        if mode == "language":
            assert {r["family"] for r in roster[mode].values() if r["study"] == "B" and r["group"] == "new"} == {"trec"}
        else:
            assert {r["family"] for r in roster[mode].values() if r["study"] == "B" and r["group"] == "new"} == {"depth", "containment"}
    cells = defaultdict(list)
    reset_hashes, corruption_ids = {}, {}
    jobs, source_events, query_records, fits = [], 0, 0, 0
    learner_optimizer_steps, learner_curve_evaluations = 0, 0
    reliability = defaultdict(lambda: defaultdict(list))
    for name in sorted(expected):
        folder = DATA / "runs" / name
        bound, units = load_units(folder)
        mode, seed = bound["modality"], bound["seed"]
        ref, fb = bound["reference"], bound["feedback"]
        assert bound["source_sha256"] == digest(source_hashes)
        assert bound["inherited_source_sha256"] == digest(inherited)
        assert bound["protocol_sha256"] == digest(cfg)
        gate = read(DATA / "admission" / (mode+".json"))
        assert gate["status"] == "passed" and gate["protected_query_predictions"] == 0
        assert not gate["positive_gain_selection"] and gate["selected_lr"] == 1e-4
        assert digest(gate) == bound["admission_sha256"]
        assert read(folder/"status.json")["state"] == "complete" and complete_units("B", cfg, units)
        assert len(units) == 57
        checkpoints = {u["key"]["step"]: u["payload"] for u in units if u["key"]["stage"] == "producer_checkpoint"}
        assert set(checkpoints) == {0,32,64,96,128}
        assert checkpoints[0]["state_sha256"] != checkpoints[128]["state_sha256"]
        source_ids = sorted(i for i,r in roster[mode].items() if r["study"] == "B" and r["phase"] == "source")
        source_y = [gold[mode][i] for i in source_ids]
        target, corrupt = feedback_targets(source_y, source_ids, seed, 4 if mode == "language" else 2, fb == "corrupted")
        targets = dict(zip(source_ids,target))
        assert all(p["corrupted_ids"] == corrupt for p in checkpoints.values())
        assert len(corrupt) == (128 if fb == "corrupted" else 0)
        ck = mode, fb
        if ck in corruption_ids:
            assert corruption_ids[ck] == corrupt
        corruption_ids[ck] = corrupt
        used_source = []
        for unit in units:
            key, payload = unit["key"], unit["payload"]
            if key["stage"] == "round":
                assert len(payload["events"]) == 32
                for event in payload["events"]:
                    if ref == "initial":
                        assert event["proposer_state_sha256"] == checkpoints[0]["state_sha256"]
                    else:
                        assert event["proposer_state_sha256"] == event["learner_state_before"]
                    assert len(event["evidence"]) == 4
                    for e in event["evidence"]:
                        selected, audit = select_evidence(e["probabilities"], targets[e["identity"]], seed,
                                                        e["identity"], key["round"]-1, 4)
                        assert selected == e["selected"] and all(e[k] == v for k,v in audit.items())
                        used_source.append(e["identity"])
                        source_events += 1
            if key["stage"] != "transfer":
                continue
            ep, group, step, history = key["episode"],key["group"],key["producer_step"],key["history"]
            assert group == ("same" if ep < 4 else "new")
            assert payload["producer_state_sha256"] == checkpoints[step]["state_sha256"]
            initial = payload["initial_student_state_sha256"]
            rk = mode, seed, ep
            if rk in reset_hashes:
                assert reset_hashes[rk] == initial
            reset_hashes[rk] = initial
            assert initial != payload["final_student_state_sha256"]
            ids, labels = payload["support_ids"], payload["support_labels"]
            assert len(ids) == len(set(ids)) == 16 and len(labels) == 16
            assert {i for i,r in roster[mode].items() if r["study"] == "B" and r["phase"] == "support" and r["episode"] == ep} == set(ids)
            assert labels == [p["prediction"] for p in payload["producer_proposals"]]
            label_by_id = dict(zip(ids, labels))
            assert len(payload["updates"]) == 32
            for s,u in enumerate(payload["updates"],1):
                assert u["step"] == s and len(u["support_ids"]) == 4
                assert u["targets"] == [label_by_id[i] for i in u["support_ids"]]
                assert math.isfinite(u["loss"]) and math.isfinite(u["gradient_norm"])
            assert [p["step"] for p in payload["curve"]] == [0,8,32]
            tag = (mode,ref,fb,group,step,history)
            reliability[tag][seed].append(statistics.fmean(int(y==gold[mode][i]) for i,y in zip(ids,labels)))
            groups = [("frozen",0,payload["frozen"]),("context",0,payload["context"])]
            groups += [("updated",p["step"],p["records"]) for p in payload["curve"]]
            query_ids = {i for i,r in roster[mode].items() if r["study"] == "B" and r["phase"] == "query" and r["episode"] == ep}
            for arm,budget,rows in groups:
                assert len(rows) == 32 and {r["identity"] for r in rows} == query_ids
                assert not query_ids.intersection(ids)
                for r in rows:
                    probs=r["probabilities"]
                    assert r["seed"]==seed and r["episode"]==ep and r["target"]==gold[mode][r["identity"]]
                    assert abs(sum(probs)-1)<1e-6 and all(math.isfinite(p) and p>=0 for p in probs)
                    assert r["prediction"]==max(range(len(probs)),key=probs.__getitem__)
                    assert r["correct"]==int(r["prediction"]==r["target"])
                    assert abs(r["nll"]+math.log(max(probs[r["target"]],1e-30)))<1e-12
                    query_records+=1
                cells[tag+(arm,budget)] += rows
            assert all(r["correct"]==0 and abs(r["nll"])<1e-6
                       for r in paired(payload["curve"][0]["records"],payload["frozen"]))
            fits+=1
            learner_optimizer_steps += len(payload["updates"])
            learner_curve_evaluations += len(payload["curve"])
        assert len(used_source)==len(set(used_source))==512 and set(used_source)==set(source_ids)
        jobs.append(dict(name=name,units=len(units),binding_sha256=digest(bound)))
    estimates=[]
    def add(contrast,key,rows):
        for metric in ["correct","nll"]:
            estimates.append(dict(study="B",contrast=contrast,key=list(key),metric=metric,**independent(rows,metric)))
    for key,rows in cells.items():
        add("absolute",key,rows)
        mode,ref,fb,group,step,history,arm,budget=key
        if arm!="updated":continue
        zero=(mode,ref,fb,group,0,history,arm,budget)
        add("producer_transfer",key,paired(rows,cells[zero]))
        add("learning_gain",key,paired(rows,cells[key[:6]+("frozen",0)]))
        add("update_vs_context",key,paired(rows,cells[key[:6]+("context",0)]))
        if ref=="current":
            fixed=(mode,"initial",fb,group,step,history,arm,budget)
            fixed_zero=(mode,"initial",fb,group,0,history,arm,budget)
            add("endogenous_path",key,paired(paired(rows,cells[zero]),paired(cells[fixed],cells[fixed_zero])))
        if history:
            add("history_access",key,paired(rows,cells[(mode,ref,fb,group,step,False,arm,budget)]))
    lookup={(r["contrast"],tuple(r["key"]),r["metric"]):r for r in server["estimates"] if r["study"]=="B"}
    assert len(lookup)==len(estimates)
    for row in estimates:
        other=lookup[row["contrast"],tuple(row["key"]),row["metric"]]
        assert abs(row["mean"]-other["mean"])<1e-12 and abs(row["sd"]-other["sd"])<1e-12
        assert all(abs(v-other["seed_means"][s])<1e-12 for s,v in row["seed_means"].items())
    secondary_lookup={tuple(r["key"]):r for r in secondary["estimates"]}
    for key,by_seed in reliability.items():
        means={str(s):statistics.fmean(v) for s,v in by_seed.items()}
        other=secondary_lookup[("B",)+key+("support_label_reliability",)]
        assert abs(statistics.fmean(means.values())-other["mean"])<1e-12
        assert abs(statistics.stdev(means.values())-other["sd"])<1e-12
    result=dict(status="verified",protocol_sha256=digest(cfg),seeds=cfg["seeds"],jobs=jobs,
                transfer_fits=fits,query_records_checked=query_records,source_candidate_records_replayed=source_events,
                aggregate_cells_replayed=len(estimates),support_quality_cells_replayed=len(reliability),estimates=estimates)
    result.update(learner_optimizer_steps=learner_optimizer_steps,
                  learner_evaluation_checkpoints=cfg["B"]["student_steps"],
                  learner_curve_evaluations=learner_curve_evaluations)
    return result


def export():
    result = analyze()
    assert result == read(OUT / "summary.json"), "Released E5A estimates differ from observation replay"
    with (OUT / "estimates.csv").open(encoding="utf-8", newline="") as stream:
        saved = list(csv.DictReader(stream))
    assert len(saved) == len(result["estimates"])
    for actual, row in zip(result["estimates"], saved, strict=True):
        assert actual["contrast"] == row["contrast"] and actual["key"] == json.loads(row["key"])
        assert actual["metric"] == row["metric"]
        assert abs(actual["mean"] - float(row["mean"])) < 1e-12
        assert abs(actual["sd"] - float(row["sd"])) < 1e-12
    folder = ROOT / "replay_output/e5a"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ["jobs", "estimates"]}))


if __name__ == "__main__":
    export()
