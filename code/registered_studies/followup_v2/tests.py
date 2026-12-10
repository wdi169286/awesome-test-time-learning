"""Scientific and recovery invariants; no pretrained downloads in unit tests."""

import dataclasses
import json
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from .data import Gold, Task, corruption_ids, training_order, write_dataset
from .metrics import metrics, paired_effect, paired_hierarchy, transitions
from .runtime import Job, Ledger, ProtocolError, read, write
from .study import sampled_labels


def task(i, phase="development", family="arithmetic", ep=0):
    return Task(str(i), family, phase, ep, 2, "Question " + str(i))


def record(i, p=(0.8, 0.2), target=0, seed=1, family="f", episode=0):
    return dict(
        identity=str(i),
        probabilities=list(p),
        target=target,
        prediction=int(np.argmax(p)),
        correct=int(np.argmax(p)) == target,
        seed=seed,
        family=family,
        episode=episode,
    )


class GoldTests(unittest.TestCase):
    def setUp(self):
        self.items = [
            task(0, "producer_evolution"),
            task(1, "same_family_support"),
            task(2, "same_family_query"),
            task(3),
        ]
        self.gold = Gold(
            self.items, [dict(identity=x.identity, target=0) for x in self.items]
        )

    def test_public_has_no_target(self):
        self.assertNotIn("target", self.items[0].public())
        self.assertNotIn("answer", self.items[0].public())

    def test_task_immutable(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.items[0].prompt = "changed"

    def test_source_only(self):
        self.assertEqual(self.gold.get(self.items[:1], "source"), [0])

    def test_query_cannot_train(self):
        with self.assertRaises(ProtocolError):
            self.gold.get(self.items[2:3], "source")

    def test_support_gold_is_privileged(self):
        with self.assertRaises(ProtocolError):
            self.gold.get(self.items[1:2], "evaluation")
        self.assertEqual(self.gold.get(self.items[1:2], "oracle_support"), [0])

    def test_development_excludes_protected(self):
        with self.assertRaises(ProtocolError):
            self.gold.get(self.items[2:3], "development")

    def test_unknown_gold_purpose(self):
        with self.assertRaises(ProtocolError):
            self.gold.get(self.items, "training")

    def test_forged_phase_cannot_read_query_label(self):
        forged=dataclasses.replace(self.items[2],phase='producer_evolution')
        with self.assertRaises(ProtocolError):self.gold.get([forged],'source')

    def test_changed_public_input_cannot_read_label(self):
        forged=dataclasses.replace(self.items[0],prompt='Other problem')
        with self.assertRaises(ProtocolError):self.gold.get([forged],'source')

    def test_duplicate_gold_rejected(self):
        with self.assertRaises(ProtocolError):Gold(self.items,[dict(identity=x.identity,target=0)for x in self.items]*2)

    def test_missing_gold_rejected(self):
        with self.assertRaises(ProtocolError):Gold(self.items,[])

    def test_corruption_exact_same_identities(self):
        items = [task(i) for i in range(512)]
        a = corruption_ids(items)
        self.assertEqual(len(a), 128)
        self.assertEqual(a, corruption_ids(items[::-1]))

    def test_wrong_source_size(self):
        with self.assertRaises(ProtocolError):
            corruption_ids(self.items)

    def test_seed_order_repeated(self):
        items = [task(i) for i in range(32)]
        self.assertEqual(training_order(items, 7), training_order(items, 7))
        self.assertNotEqual(training_order(items, 7), training_order(items, 8))


class MetricTests(unittest.TestCase):
    def test_accuracy_nll_brier(self):
        r = metrics([record(0), record(1)])
        self.assertEqual(r["accuracy"], 1)
        self.assertAlmostEqual(r["nll"], -np.log(0.8))
        self.assertAlmostEqual(r["brier"], 0.08)

    def test_ece_bin_one(self):
        self.assertEqual(metrics([record(0, (1, 0))])["ece10"], 0)

    def test_zero_probability_nll_finite(self):
        self.assertTrue(np.isfinite(metrics([record(0, (1, 0), 1)])["nll"]))

    def test_invalid_probs(self):
        with self.assertRaises(ProtocolError):
            metrics([record(0, (0.8, 0.8))])

    def test_empty_metrics(self):
        with self.assertRaises(ProtocolError):
            metrics([])

    def test_transition_denominators(self):
        a = [record(0, target=1), record(1), record(2)]
        b = [record(0, (0.2, 0.8), 1), record(1, (0.2, 0.8)), record(2)]
        t = transitions(a, b)
        self.assertEqual(t["correction_rate"], 1)
        self.assertEqual(t["regression_rate"], 0.5)
        self.assertEqual(t["net_accuracy_change"], 0)

    def test_zero_denominator_explicit(self):
        self.assertIsNone(transitions([record(0)], [record(0)])["correction_rate"])

    def test_missing_pair_rejected(self):
        with self.assertRaises(ProtocolError):
            paired_effect([record(0)], [record(1)])

    def test_duplicate_pair_rejected(self):
        with self.assertRaises(ProtocolError):
            paired_effect([record(0), record(0)], [record(0)])

    def test_seed_is_not_query(self):
        left = [record(i, seed=s) for s in [1, 2, 3] for i in range(8)]
        right = [record(i, (0.2, 0.8), seed=s) for s in [1, 2, 3] for i in range(8)]
        r = paired_hierarchy(paired_effect(left, right), replicates=100)
        self.assertEqual(r["seeds"], 3)
        self.assertEqual(r["mean"], 1)
        self.assertEqual(r["ci95"], [1, 1])

    def test_equal_family_weight(self):
        cells = {s: {"f": {0: [1] * 100}, "g": {0: [-1] * 4}} for s in [1, 2, 3]}
        self.assertEqual(paired_hierarchy(cells, 100)["mean"], 0)

    def test_bootstrap_deterministic(self):
        cells = {s: {"f": {0: [0, 1, -1, 1]}} for s in [1, 2, 3]}
        self.assertEqual(paired_hierarchy(cells, 100), paired_hierarchy(cells, 100))

    def test_missing_seed_episode_rejected(self):
        with self.assertRaises(ProtocolError):
            paired_hierarchy({1: {"f": {0: [1]}}, 2: {"f": {1: [1]}}}, 10)

    def test_bootstrap_preserves_shared_query_dependence(self):
        cells = {s: {"f": {0: [0, 1]}} for s in [1, 2, 3]}
        a = paired_hierarchy(cells, 1000)
        self.assertEqual(a["ci95"], [0, 1])


class SamplingTests(unittest.TestCase):
    def test_undeclared_sampling_cap_rejected(self):
        with self.assertRaises(ProtocolError):sampled_labels([record(0)],3,42)
    def test_prefix_samples_match_caps(self):
        rows = [record(0, (0.3, 0.7))]
        one = sampled_labels(rows, 1, 42)
        four = sampled_labels(rows, 4, 42)
        self.assertEqual(one[1][0], four[1][0][:1])

    def test_sampling_reproducible(self):
        self.assertEqual(
            sampled_labels([record(0)], 4, 2), sampled_labels([record(0)], 4, 2)
        )

    def test_top_p_never_samples_excluded(self):
        self.assertEqual(
            sampled_labels([record(0, (0.999, 0.001))], 4, 1)[1], [[0, 0, 0, 0]]
        )


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_atomic_complete_unit(self):
        with Job(self.root, "a", {"source": 1}) as j:
            j.save({"step": 1}, {"n": 1})
            self.assertEqual(j.cached({"step": 1}), {"n": 1})
        self.assertEqual(read(self.root / "runs/a/status.json")["state"], "complete")

    def test_resume_same_binding(self):
        with Job(self.root, "a", {"source": 1}) as j:
            j.save({"step": 1}, {"n": 1})
        with Job(self.root, "a", {"source": 1}) as j:
            self.assertEqual(j.cached({"step": 1}), {"n": 1})

    def test_changed_binding_rejected(self):
        with Job(self.root, "a", {"source": 1}):
            pass
        with self.assertRaises(ProtocolError):
            with Job(self.root, "a", {"source": 2}):
                pass

    def test_double_writer_rejected(self):
        with Job(self.root, "a", {"s": 1}):
            with self.assertRaises(ProtocolError):
                with Job(self.root, "a", {"s": 1}):
                    pass

    def test_no_completed_overwrite(self):
        with Job(self.root, "a", {"s": 1}) as j:
            j.save({"x": 1}, {"a": 1})
            with self.assertRaises(ProtocolError):
                j.save({"x": 1}, {"a": 2})

    def test_interrupted_state_is_failed(self):
        with self.assertRaises(ValueError):
            with Job(self.root, "a", {"s": 1}):
                raise ValueError("test")
        self.assertEqual(read(self.root / "runs/a/status.json")["state"], "failed")
        self.assertFalse((self.root / "runs/a/ACTIVE.lock").exists())

    def test_unit_corruption_detected(self):
        with Job(self.root, "a", {"s": 1}) as j:
            j.save({"x": 1}, {"a": 1})
            p = j.unit_path({"x": 1})
            r = read(p)
            r["payload"]["a"] = 2
            write(p, r)
            with self.assertRaises(ProtocolError):
                j.cached({"x": 1})

    def test_invalid_job_path(self):
        with self.assertRaises(ProtocolError):
            Job(self.root, "../x", {})

    def test_gpu_aliases_share_one_physical_lease(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from .runtime import gpu_lease
        with patch('os.environ',{}), patch('subprocess.run',return_value=SimpleNamespace(stdout='GPU-unit-test-1\n')):
            for device in ['cuda','cuda:0']:
                with gpu_lease(self.root/'candidate',device):pass
        self.assertEqual(len(list((self.root/'followup_gpu_leases').glob('*.lock'))),1)

    def test_same_hostname_distinct_gpus_have_distinct_leases(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from .runtime import gpu_lease
        with patch('os.environ',{}), patch('subprocess.run',side_effect=[SimpleNamespace(stdout='GPU-unit-test-1\n'),SimpleNamespace(stdout='GPU-unit-test-2\n')]):
            with gpu_lease(self.root/'candidate', 'cuda:0'):
                with gpu_lease(self.root/'candidate', 'cuda:0'):pass
        self.assertEqual(len(list((self.root/'followup_gpu_leases').glob('*.lock'))),2)

    def test_nested_cost_no_double_count(self):
        ledger = Ledger()
        with ledger.measure("outer"):
            with ledger.measure("inner"):
                time.sleep(0.005)
        total = ledger.summary()["wall_seconds"]
        outer = next(x for x in ledger.events if x["kind"] == "outer")
        self.assertAlmostEqual(total, outer["inclusive_wall_seconds"], places=5)

    def test_immutable_prepared_data(self):
        write_dataset(self.root / "data", [{"i": 1}], [{"y": 1}], {})
        with self.assertRaises(ProtocolError):
            write_dataset(self.root / "data", [{"i": 2}], [{"y": 1}], {})


class FrozenRosterTests(unittest.TestCase):
    def test_executable_roster(self):
        from .tasks import make_roster

        public, gold = make_roster()
        self.assertEqual(len(public), 4992)
        self.assertEqual(len({r["identity"] for r in public}), 4992)
        answers = {x["identity"]: x for x in gold}
        for row in public:
            self.assertEqual(
                row["choices"][answers[row["identity"]]["target"]],
                answers[row["identity"]]["answer"],
            )
            self.assertNotIn("target", row)

    def test_revised_roster_excludes_previous_identities(self):
        from .tasks import make_roster
        first, _ = make_roster()
        second, _ = make_roster(x['identity'] for x in first)
        self.assertFalse({x['identity'] for x in first} & {x['identity'] for x in second})


class CompleteAnalysisTests(unittest.TestCase):
    def make_job(self, value, feedback, steps=16):
        from .metrics import metrics

        units = {}

        def store(key, payload):
            units[json.dumps(key, sort_keys=True)] = payload

        def records(group, ep, accuracy):
            family = (
                "arithmetic"
                if group == "same_family"
                else ("ordering" if ep < 4 else "tracking")
            )
            return [
                record(
                    group + str(ep) + ":" + str(i),
                    (
                        (0.8, 0.2)
                        if (accuracy == 1 or accuracy == 0.5 and i == 0)
                        else (0.2, 0.8)
                    ),
                    target=0,
                    seed=value,
                    family=family,
                    episode=ep,
                )
                for i in range(2)
            ]

        cps = [
            dict(
                step=step,
                metrics={"accuracy": 0.5},
                cost={"wall_seconds": 1.0},
                transitions=None,
            )
            for step in [0, 32, 64, 96, 128]
        ]
        store(
            dict(stage="evolution", seed=value, feedback=feedback),
            dict(checkpoints=cps),
        )
        for group in ["same_family", "new_family"]:
            for ep in range(8):
                store(
                    dict(stage="no_update", group=group, episode=ep),
                    dict(records=records(group, ep, 0.5)),
                )
                combinations = [
                    (p, h, "argmax")
                    for p in [0, 32, 64, 96, 128]
                    for h in [False, True]
                ] + [(0, False, r) for r in ["sample1", "sample2", "sample4", "oracle"]]
                for p, h, r in combinations:
                    key = dict(
                        stage="transfer",
                        group=group,
                        episode=ep,
                        producer_step=p,
                        history=h,
                        reference=r,
                    )
                    curve = []
                    for step in [x for x in [0, 4, 8, 16, 32, 64] if x <= steps]:
                        accuracy = (
                            1
                            if r == "oracle"
                            else (
                                0.5
                                if p < 128 or step == 0
                                else (1 if feedback == "verified" else 0)
                            )
                        )
                        rows = records(group, ep, accuracy)
                        curve.append(
                            dict(
                                step=step,
                                records=rows,
                                metrics=metrics(rows),
                                cost={"wall_seconds": 1.0},
                                transitions=None,
                                path_cost=None,
                            )
                        )
                    context = records(group, ep, 0.5)
                    store(
                        key,
                        dict(
                            key=key,
                            fit=dict(curve=curve, adapter_delta_l2=0.1),
                            frozen_context_records=context,
                            frozen_context_metrics=metrics(context),
                            context_cost={"wall_seconds": 1.0},
                            producer_cost={"wall_seconds": 1.0},
                        ),
                    )
        return dict(
            path=Path("/synthetic_test_only") / (str(value) + feedback),
            units=units,
            binding={"protocol_sha256": "synthetic", "source_sha256": "synthetic"},
            completion={
                "expected_units": 241,
                "seed": value,
                "selected_reference": "context_argmax",
                "student_steps": steps,
            },
        )

    def test_all_arms_statistics_and_exports(self):
        from unittest.mock import patch

        from . import analysis

        original = analysis.paired_hierarchy
        jobs = {
            (f, s): self.make_job(s, f)
            for f in ["verified", "corrupted"]
            for s in [7201, 7202, 7203]
        }

        def load(root, name):
            parts = name.split("_")
            return jobs[parts[-1], int(parts[-2])]

        with (
            patch.object(analysis, "protocol", return_value=({'evolution_seeds':[7201,7202,7203], 'transfer':{'steps':16,'checkpoints':[0,4,8,16]}}, 'synthetic')),
            patch.object(analysis, "load_job", side_effect=load),
            patch.object(
                analysis,
                "paired_hierarchy",
                side_effect=lambda x: original(x, replicates=40),
            ),
        ):
            result = analysis.e5_summary("unused", "language")
        self.assertEqual(len(result["rows"]), 4)
        self.assertEqual(len(result["curves"]), 80)
        self.assertEqual(len(result["reference_frontiers"]), 20)
        self.assertEqual(len(result["long_form"]), 6720)
        for row in result["rows"]:
            self.assertEqual(
                row["delta_E"]["mean"], 0.5 if row["feedback"] == "verified" else -0.5
            )
            self.assertEqual(row["feedback_interaction"]["mean"], 1)
        with tempfile.TemporaryDirectory() as directory:
            analysis.export(
                directory,
                {
                    "status": "synthetic_validation_only",
                    "e5a": {"language": result, "vision": None},
                    "e4_context": None,
                },
            )
            out = Path(read(Path(directory) / "analysis/latest.json")["directory"])
            for name in [
                "e5a_main.csv",
                "e5a_main.tex",
                "e5a_language.pdf",
                "e5a_language_all_conditions.csv",
            ]:
                self.assertTrue((out / name).exists())

    def test_longer_budget_uses_declared_endpoint(self):
        from unittest.mock import patch
        from . import analysis
        jobs={(f,s):self.make_job(s,f,64) for f in ['verified','corrupted'] for s in [7201,7202,7203]}
        def load(root,name):
            parts=name.split('_');return jobs[parts[-1],int(parts[-2])]
        original=analysis.paired_hierarchy
        with patch.object(analysis,'protocol',return_value=({'evolution_seeds':[7201,7202,7203],'transfer':{'steps':64,'checkpoints':[0,4,8,16,32,64]}},'synthetic')), patch.object(analysis,'load_job',side_effect=load), patch.object(analysis,'paired_hierarchy',side_effect=lambda x:original(x,replicates=20)):
            result=analysis.e5_summary('unused','language')
        self.assertEqual(result['student_steps'],64)
        self.assertEqual(len(result['long_form']),9408)
        self.assertEqual(len(result['curves']),120)

    def test_incomplete_result_does_not_make_result_tables(self):
        from . import analysis

        with tempfile.TemporaryDirectory() as directory:
            analysis.export(
                directory,
                {
                    "status": "incomplete",
                    "e5a": {"language": None, "vision": None},
                    "e4_context": None,
                },
            )
            self.assertFalse(list(Path(directory).rglob("*.csv")))
            self.assertFalse(list(Path(directory).rglob("*.pdf")))


if __name__ == "__main__":
    unittest.main()
