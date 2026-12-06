"""Independent reconstruction checks for complete experiment outputs."""

import argparse
import hashlib
import json
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np


def run(directory, selected_family=None):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    config = manifest["config"]
    status = json.loads((directory / "status.json").read_text())
    assert status["state"] == "complete" or (
        selected_family
        and status.get("stages", {}).get(selected_family, {}).get("state") == "complete"
    )
    families = [selected_family] if selected_family else config["families"]
    expected = {}
    if "regression" in config["families"]:
        c = config["regression"]
        expected["regression"] = (
            len(c["dimensions"])
            * len(c["support_counts"])
            * len(c["regimes"])
            * c["tasks_per_cell"]
            * len(c["solvers"])
        )
    if "cotraining" in config["families"]:
        c = config["cotraining"]
        expected["cotraining"] = (
            len(c["learned_features"])
            * len(c["source_seeds"])
            * len(c["train_solvers"])
            * len(c["test_solvers"])
            * c["evaluation_tasks"]
            * 2
        )
    if "streams" in config["families"]:
        c = config["streams"]
        expected["streams"] = c["tasks"] * 2 * 2 * 3 * c["blocks"] * 2
    if "prior" in config["families"]:
        c = config["prior"]
        expected["prior"] = (
            len(c["seed_offsets"])
            * len(c["dimensions"])
            * len(c["support_counts"])
            * c["tasks_per_cell"]
            * (3 * len(c["regimes"]) + int("replayed" in c["regimes"]))
        )
    if "uncertainty" in config["families"]:
        c = config["uncertainty"]
        expected["uncertainty"] = (
            len(c["dimensions"]) * len(c["support_counts"]) * 3 * c["tasks"] * 2 * 3 * 2
        )
    if "retention_language" in config["families"]:
        c = config["retention_language"]
        expected["retention_language"] = (
            c["rules"]
            * (c["new_queries"] + len(c["old_tasks"]) * c["old_queries_per_task"])
            * (6 + len(c["residual_scales"]) + len(c["lora"]["steps"]))
        )
    if "oracle" in config["families"]:
        source = directory.parent / config["oracle"]["source_run"] / "manifest.json"
        c = json.loads(source.read_text())["config"]["backbones"]
        expected["oracle"] = (
            c["rules"] * c["draws"] * len(c["shots"]) * c["queries"] * 2
        )
    if "feature_control" in config["families"]:
        source = (
            directory.parent / config["feature_control"]["source_run"] / "manifest.json"
        )
        c = json.loads(source.read_text())["config"]["backbones"]
        expected["feature_control"] = (
            len(c["modalities"])
            * c["rules"]
            * c["draws"]
            * len(c["shots"])
            * c["queries"]
            * 3
        )
    counts = {}
    if "generation_control" in config["families"]:
        source = directory.parent / config["generation_control"]["source_run"]
        partition = json.loads(
            (source / "protocol_control_provenance.json").read_text()
        )
        expected["generation_control"] = sum(
            len(task["query_ids"]) for task in partition["tasks"]
        )
    if "protocol_control" in config["families"]:
        c = config["protocol_control"]
        expected["protocol_control"] = len(c["tasks"]) * c["queries"] * 5
    for family in families:
        rows = [
            json.loads(line)
            for line in (directory / f"{family}.jsonl").read_text().splitlines()
        ]
        counts[family] = len(rows)
        assert all(row["status"] == "measured" for row in rows)
        score_rows = [row for row in rows if "scores" in row]
        for row in score_rows:
            scores = np.asarray(row["scores"], dtype=np.float64)
            assert np.isfinite(scores).all()
            assert row["prediction"] == int(scores.argmax())
            loss = np.logaddexp.reduce(scores) - scores[row["target"]]
            legacy_loss = min(15 * np.log(10), loss)
            assert min(abs(loss - row["nll"]), abs(legacy_loss - row["nll"])) < 1e-9
        if family == "protocol_control":
            assert len(
                {(row["task_id"], row["method"], row["query_id"]) for row in rows}
            ) == len(rows)
            assert {row["method"] for row in rows} == {
                "ab_reference",
                "ab_reversed",
                "ab_permutation_mean",
                "native_0",
                f"native_{config[family]['shots']}",
            }
        if family == "retention_language":
            assert len(
                {(row["rule_index"], row["method"], row["query_id"]) for row in rows}
            ) == len(rows)
            assert all(row["query_id"] not in row["support_ids"] for row in rows)
        if family == "generation_control":
            assert len({(row["task_name"], row["query_id"]) for row in rows}) == len(
                rows
            )
            assert all(row["query_id"] not in row["support_ids"] for row in rows)
            from generation_control import parse_answer, parse_answer_prefix

            assert parse_answer_prefix("Answer: True", ["False", "True"])[0] == 1
            assert parse_answer_prefix("Answer (B)", ["(A)", "(B)"])[0] == 1
            assert parse_answer_prefix("Answer: invalid", ["invalid", "valid"])[0] == 0
            assert (
                parse_answer_prefix("Answer: validity", ["invalid", "valid"])[0] == -1
            )
            assert (
                parse_answer_prefix("Both valid and invalid", ["invalid", "valid"])[0]
                == -1
            )

            partition_path = (
                directory.parent
                / config[family]["source_run"]
                / "protocol_control_provenance.json"
            )
            partition = json.loads(partition_path.read_text())
            classes = {task["task"]: task["candidates"] for task in partition["tasks"]}
            for row in rows:
                prediction, parse_status = parse_answer(
                    row["response"], classes[row["task_name"]]
                )
                assert (
                    prediction == row["prediction"]
                    and parse_status == row["parse_status"]
                )
        if family in expected:
            assert len(rows) == expected[family], (family, len(rows), expected[family])
        if family == "prior":
            parent = directory.parent / "controlled_main_v2" / "regression.jsonl"
            if parent.exists():
                originals = {
                    (row["task_id"], row["method"]): row["query_mse"]
                    for row in (
                        json.loads(line) for line in parent.read_text().splitlines()
                    )
                }
                for row in rows:
                    if row["seed_offset"] == 5100000 and row["method"] == "fixed_ridge":
                        original_id = f"d{row['dimension']}_n{row['support_count']}_{row['regime']}_s{row['seed']}"
                        assert (
                            abs(row["query_mse"] - originals[(original_id, "ridge")])
                            < 1e-12
                        )
        if family in ("backbones", "natural"):
            c = config[family]
            groups = defaultdict(list)
            query_groups = defaultdict(set)
            for row in rows:
                scores = np.asarray(row["scores"])
                assert np.isfinite(scores).all()
                assert row["prediction"] == int(scores.argmax())
                log_normalizer = np.logaddexp.reduce(scores)
                loss = log_normalizer - scores[row["target"]]
                legacy_loss = min(15 * np.log(10), loss)
                assert min(abs(loss - row["nll"]), abs(legacy_loss - row["nll"])) < 1e-9
                assert row["query_id"] not in row["support_ids"]
                groups[
                    (
                        row["modality"],
                        row["rule_index"],
                        row["draw"],
                        row["shots"],
                        row["method"],
                    )
                ].append(row["query_id"])
                query_groups[
                    (row["modality"], row["rule_index"], row["draw"], row["shots"])
                ].add(tuple(row["support_ids"]))
            assert all(
                len(values) == c["queries"] and len(set(values)) == c["queries"]
                for values in groups.values()
            )
            assert all(len(values) == 1 for values in query_groups.values())
            expected_conditions = (
                (
                    len(c["modalities"]) * c["rules"]
                    if family == "backbones"
                    else len(c["tasks"])
                )
                * c["draws"]
                * len(c["shots"])
            )
            assert len(query_groups) == expected_conditions
            per_condition = defaultdict(set)
            for condition in groups:
                per_condition[condition[:-1]].add(condition[-1])
            # Expected method list follows the recorded implementation version.
            for condition, methods in per_condition.items():
                modality = condition[0]
                required = {"base", "direct_ridge", "head_ce"} | {
                    f"residual_ridge_{scale}" for scale in c["residual_scales"]
                }
                if "centered_scale" in c:
                    required |= {
                        "support_centered_base",
                        "centered_residual_ridge",
                        "nearest_neighbor",
                    }
                if modality == "language" and c["icl"]:
                    required.add("icl")
                eligible = condition[1] < c.get(
                    "lora_rule_limit", c.get("rules", len(c.get("tasks", [])))
                ) and condition[2] < c.get("lora_draw_limit", c["draws"])
                if modality == "language" and c["lora"]["enabled"] and eligible:
                    required |= {f"lora_{step}" for step in c["lora"]["steps"]}
                assert methods == required, (condition, methods ^ required)
    source_checked = False
    archive = directory / "source.tgz"
    if archive.exists():
        with tarfile.open(archive) as source:
            for name, expected_hash in manifest["source_sha256"].items():
                stream = source.extractfile(name)
                assert stream is not None
                assert hashlib.sha256(stream.read()).hexdigest() == expected_hash, name
        source_checked = True
    report = {
        "status": "passed",
        "source_run_state": status["state"],
        "selected_completed_family": selected_family,
        "record_counts": counts,
        "source_archive_checked": source_checked,
    }
    (directory / "record_verification.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    parser.add_argument("--family")
    args = parser.parse_args()
    run(args.directory, args.family)
