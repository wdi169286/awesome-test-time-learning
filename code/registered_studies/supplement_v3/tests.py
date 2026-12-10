"""Ten independent validation groups with synthetic data confined to tempdirs."""
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
import copy
import inspect
import json
import sys
import tempfile
import unittest
import numpy as np

from .core import digest, evidence_labels, feedback_targets, paired_rows, read, records, select_evidence, summarize_seed_episode, write
from .data import Dataset, Task, canonical_text, file_hash, requests, take_unique
from .validation import complete_units, expected_keys, validate_protocol

CFG = read(Path(__file__).with_name("protocol.json"))


def fixture_dataset(root):
    write(root / "protocol.json", CFG)
    directory = root / "prepared/language"
    directory.mkdir(parents=True)
    public, gold = [], []
    for study, phase, episode, n, group in requests(CFG):
        for i in range(n):
            identity = f"fixture_{study}_{phase}_{episode}_{i}"
            public.append(dict(identity=identity, family="test-only", phase=phase, episode=episode, level=None,
                               prompt=identity, image=None, choices=["A", "B", "C", "D"], study=study, group=group))
            gold.append(dict(identity=identity, target=i % 4))
    for name, rows in [("public_inputs.jsonl", public), ("gold.jsonl", gold)]:
        (directory / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    write(directory / "manifest.json", dict(protocol_sha256=digest(CFG), modality="language", rows=len(public),
                                             files={p.name: file_hash(p) for p in directory.iterdir()}))
    return Dataset(root, "language")


class Group01Protocol(unittest.TestCase):
    def test_matrix_and_schema(self):
        self.assertTrue(validate_protocol(CFG))
        self.assertEqual(sum(r[3] for r in requests(CFG)), 1536)
        self.assertEqual(len(expected_keys("A", CFG)), 40)
        self.assertEqual(len(expected_keys("B", CFG)), 57)
        for study in ["A", "B"]:
            self.assertTrue(complete_units(study, CFG, [{"key": key} for key in expected_keys(study, CFG)]))
        broken = copy.deepcopy(CFG)
        broken["B"]["query_feedback"] = True
        with self.assertRaises(ValueError): validate_protocol(broken)
        split = CFG["vision_split"]
        self.assertFalse(set(split["source_families"]) & set(split["new_families"]))


class Group02Evidence(unittest.TestCase):
    def test_exact_confusion_and_reliability(self):
        for classes in [2, 4]:
            labels = [i % classes for i in range(16)]
            ids = list(map(str, range(16)))
            for seed in range(8):
                for quality, expected in [("clean", 1), ("partial", .75), ("uninformative", 1 / classes), ("misleading", 0)]:
                    out, audit = evidence_labels(labels, ids, quality, seed, classes)
                    self.assertEqual(audit["correctness"], expected)
                    self.assertEqual(sorted(out), sorted(labels))
                    if quality == "uninformative":
                        confusion = np.array(audit["confusion"])
                        self.assertTrue(np.all(confusion == 16 // classes**2))
        with self.assertRaises(ValueError): evidence_labels([0] * 16, ids, "clean", 1, 4)


class Group03Sampling(unittest.TestCase):
    def test_verifier_cannot_supply_unsampled_gold(self):
        for seed in range(100):
            y, audit = select_evidence([1., 0., 0., 0.], 3, seed, "x", 0)
            self.assertEqual(y, 0)
            self.assertFalse(audit["accepted"])
            self.assertEqual(audit["verifier_calls"], 4)
        y, audit = select_evidence([0, 1, 0, 0], 1, 1, "x", 0)
        self.assertEqual(y, 1)
        self.assertTrue(audit["accepted"])
        self.assertEqual(select_evidence([.2, .3, .1, .4], 1, 9, "x", 3), select_evidence([.2, .3, .1, .4], 1, 9, "x", 3))
        labels = [i % 4 for i in range(512)]
        ids = [str(i) for i in range(512)]
        a, changed = feedback_targets(labels, ids, 1, 4, True)
        self.assertEqual(len(changed), 128)
        self.assertEqual(sum(x != y for x, y in zip(a, labels)), 128)
        self.assertEqual(feedback_targets(labels, ids, 2, 4, True), (a, changed))
        with self.assertRaises(ValueError): select_evidence([.5, .5], 3, 1, "x", 0)


class Group04Gold(unittest.TestCase):
    def test_registered_access_and_disjointness(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = fixture_dataset(Path(tmp))
            self.assertEqual(len(data.tasks), 1536)
            support, query = data.development("A")
            self.assertEqual((len(support), len(query)), (64, 64))
            self.assertFalse(set(x.identity for x in support) & set(x.identity for x in query))
            protected = data.select("A", "query", 0)
            for purpose in ["source", "evidence", "development"]:
                with self.assertRaises(ValueError): data.labels(protected, purpose)
            with self.assertRaises(ValueError): data.labels([replace(protected[0], phase="support")], "evidence")
            self.assertEqual(len(data.labels(protected, "evaluation")), 32)


class FakeEngine:
    def __init__(self):
        from followup_v2.runtime import Ledger
        self.ledger = Ledger()
        self.w, self.seeds, self.optimizers = 0., [], []

    def reset(self, seed):
        self.seeds.append(seed)
        self.w = 0.
        return self.adapter_state()

    def adapter_state(self): return {"w": self.w}
    def load(self, state): self.w = state["w"]
    def optimizer(self):
        opt = SimpleNamespace(state={})
        self.optimizers.append(opt)
        return opt
    def predict(self, tasks, contexts=None):
        return [dict(identity=t.identity, prediction=0, probabilities=[.75, .25]) for t in tasks]
    def train_step(self, tasks, labels, optimizer):
        self.w += float(sum(labels)) / 4
        optimizer.state["updates"] = optimizer.state.get("updates", 0) + 1
        self.ledger.events.append(dict(kind="optimizer", optimizer_steps=1, wall_seconds=0.))
        return dict(loss=1., gradient_norm=1.)


class Group05Reset(unittest.TestCase):
    def test_one_training_path_two_readouts(self):
        from .backend import fit
        stub = ModuleType("followup_v2.model")
        stub.state_hash = digest
        tasks = [Task(str(i), "fixture", "support", 0, None, str(i), None, ("A", "B")) for i in range(4)]
        query = [replace(t, identity="q" + t.identity, phase="query") for t in tasks]
        engine = FakeEngine()
        with patch.dict(sys.modules, {"followup_v2.model": stub}):
            first = fit(engine, tasks, [1, 0, 1, 0], query, 99, [0, 8, 32], alternate_contexts=[[]] * 4)
            second = fit(engine, tasks, [1, 0, 1, 0], query, 99, [0, 8, 32])
        self.assertEqual(first["initial_state_sha256"], second["initial_state_sha256"])
        self.assertEqual(first["final_state_sha256"], second["final_state_sha256"])
        self.assertEqual(len(engine.optimizers), 2)
        self.assertIsNot(engine.optimizers[0], engine.optimizers[1])
        self.assertEqual([p["step"] for p in first["curve"]], [0, 8, 32])
        self.assertTrue(all("alternate_predictions" in point for point in first["curve"]))
        self.assertEqual(len(first["updates"]), 32)
        self.assertNotIn("gold", inspect.signature(fit).parameters)


class Group06Resume(unittest.TestCase):
    def test_completed_unit_hash_and_no_overwrite(self):
        from followup_v2.runtime import Job, ProtocolError
        with tempfile.TemporaryDirectory() as tmp:
            with Job(tmp, "fixture", {"test_only": True}) as job:
                job.save({"stage": 1}, {"value": 3})
            with Job(tmp, "fixture", {"test_only": True}) as job:
                self.assertEqual(job.cached({"stage": 1}), {"value": 3})
                with self.assertRaises(ProtocolError): job.save({"stage": 1}, {"value": 4})
                path = job.unit_path({"stage": 1})
                bad = read(path);bad["payload"]["value"] = 99;write(path, bad)
                with self.assertRaises(ProtocolError): job.cached({"stage": 1})


class Group07Statistics(unittest.TestCase):
    def test_equal_episode_weights_and_paired_sd(self):
        rows = []
        for seed, a, b in [(1, 0, 2), (2, 2, 4), (3, 4, 6)]:
            rows.append(dict(seed=seed, episode=0, identity="a", correct=a, nll=a))
            rows += [dict(seed=seed, episode=1, identity=str(i), correct=b, nll=b) for i in range(7)]
        stat = summarize_seed_episode(rows)
        self.assertEqual(stat["mean"], 3.)
        self.assertEqual(stat["sd"], 2.)
        other = [dict(r, correct=r["correct"] + 1, nll=r["nll"] + 1) for r in rows]
        effect = summarize_seed_episode(paired_rows(other, rows))
        self.assertEqual(effect["mean"], 1.)
        self.assertEqual(effect["sd"], 0.)
        with self.assertRaises(ValueError): paired_rows(other[:-1], rows)
        with self.assertRaises(ValueError): summarize_seed_episode(rows + rows[:1])


def fixture_analysis(root):
    from .queue import schedule
    for spec in schedule(CFG):
        if spec["command"] not in ["A", "B"]:
            continue
        study, mode, seed = spec["command"], spec["modality"], spec["seed"]
        bound = dict(operation=study, modality=mode, seed=seed)
        if study == "B": bound.update(reference=spec["reference"], feedback=spec["feedback"])
        folder = root / "runs" / ("_".join(map(str, spec.values())))
        write(folder / "binding.json", bound)
        write(folder / "status.json", {"state": "complete"})
        def rows(episode):
            return [dict(seed=seed, episode=episode, identity=f"e{episode}q{i}", correct=float(i % 2), nll=1.) for i in range(2)]
        for key in expected_keys(study, CFG):
            payload = {}
            if study == "A":
                e = key["episode"]
                if key["stage"] == "frozen": payload = dict(records=rows(e))
                else:
                    payload = dict(frozen_arms={a: rows(e) for a in ["context_all", "retrieval4"]},
                                   curve=[dict(step=s, arm=a, records=rows(e)) for s in [0, 8, 32] for a in ["update_only", "update_context"]])
            elif key["stage"] == "transfer":
                payload = dict(curve=[dict(step=s, records=rows(key["episode"])) for s in [0, 8, 32]], frozen=rows(key["episode"]), context=rows(key["episode"]))
            write(folder / "units" / (digest(key) + ".json"), dict(key=key, payload=payload, payload_sha256=digest(payload), job_binding=digest(bound)))


class Group08Analysis(unittest.TestCase):
    def test_full_matrix_and_no_partial_formal_estimate(self):
        from .analysis import analyze
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture_analysis(root)
            result = analyze(root, CFG)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(len(result["complete_jobs"]), 30)
            effects = [r for r in result["estimates"] if r["contrast"] != "absolute"]
            self.assertTrue(all(r["mean"] == 0 and r["sd"] == 0 for r in effects))
            self.assertTrue(all(r["seeds"] == 3 for r in result["estimates"]))
            path = next((root / "runs").glob("*/status.json"))
            write(path, {"state": "failed"})
            with self.assertRaises(ValueError): analyze(root, CFG)
            self.assertEqual(analyze(root, CFG, False)["estimates"], [])


class Group09Integrity(unittest.TestCase):
    def test_tampered_data_and_answer_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture_dataset(root)
            p = root / "prepared/language/public_inputs.jsonl"
            p.write_text(p.read_text() + "\n")
            with self.assertRaises(ValueError): Dataset(root, "language")
        task = Task("x", "f", "query", 0, None, "prompt", None, ("A", "B"))
        with self.assertRaises(ValueError): records([dict(identity="x", prediction=1, probabilities=[.8, .2])], [task], [1])
        self.assertEqual(canonical_text("Same. TEXT!"), canonical_text("same text"))
        used = {"old"}
        selected = take_unique([{"identity": x} for x in ["old", "x", "x", "y", "z"]], used, 3)
        self.assertEqual([r["identity"] for r in selected], ["x", "y", "z"])
        with self.assertRaises(ValueError): take_unique([{"identity": "x"}], used, 1)


class Group10Scheduling(unittest.TestCase):
    def test_registered_queue_and_coverage(self):
        from .queue import schedule
        jobs = schedule(CFG)
        self.assertEqual(len(jobs), 34)
        self.assertEqual(len({digest(j) for j in jobs}), 34)
        formal = [j for j in jobs if j["command"] in ["A", "B"]]
        self.assertEqual(len(formal), 30)
        self.assertEqual({j["seed"] for j in formal}, set(CFG["seeds"]))
        for study in ["A", "B"]:
            units = [{"key": key} for key in expected_keys(study, CFG)]
            self.assertFalse(complete_units(study, CFG, units[:-1]))
            self.assertFalse(complete_units(study, CFG, units + units[:1]))


def run_tests(group=None):
    names = [f"Group{i:02d}" for i in range(1, 11)]
    classes = [v for name, v in globals().items() if isinstance(v, type) and any(name.startswith(prefix) for prefix in names)
               and (group is None or name.startswith(f"Group{group:02d}"))]
    if not classes:
        raise ValueError("Unknown validation group")
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(c) for c in classes)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise RuntimeError("Validation suite failed")
    return dict(status="passed", validation_groups=len(classes), tests=result.testsRun, synthetic_fixtures="temporary directories only")
