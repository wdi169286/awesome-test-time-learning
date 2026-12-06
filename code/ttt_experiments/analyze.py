"""Reconstruct paired effects from completed measured experiment records."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read(path):
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if any(row.get("status") != "measured" for row in rows):
        raise ValueError("Empirical summaries require measured records")
    for row in rows:
        if "scores" in row and "target" in row:
            scores = np.asarray(row["scores"], dtype=np.float64)
            row["nll"] = float(np.logaddexp.reduce(scores) - scores[row["target"]])
    return rows


def paired_interval(values, draws=10000):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(918273)
    means = values[rng.integers(len(values), size=(draws, len(values)))].mean(axis=1)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def crossed_interval(values, draws=10000):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(918273)
    seed_ids = rng.integers(values.shape[0], size=(draws, values.shape[0]))
    task_ids = rng.integers(values.shape[1], size=(draws, values.shape[1]))
    means = values[seed_ids[:, :, None], task_ids[:, None, :]].mean(axis=(1, 2))
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def summarize_predictions(rows):
    summary = []
    for modality in sorted({row["modality"] for row in rows}):
        for shots in sorted({row["shots"] for row in rows}):
            for method in sorted(
                {row["method"] for row in rows if row["modality"] == modality}
            ):
                selected = [
                    row
                    for row in rows
                    if row["modality"] == modality
                    and row["shots"] == shots
                    and row["method"] == method
                ]
                if not selected:
                    continue
                base_correct = np.array(
                    [row["baseline_prediction"] == row["target"] for row in selected]
                )
                adapted_correct = np.array(
                    [row["prediction"] == row["target"] for row in selected]
                )
                per_rule = defaultdict(list)
                for row in selected:
                    per_rule[row["rule_index"]].append(
                        int(row["prediction"] == row["target"])
                        - int(row["baseline_prediction"] == row["target"])
                    )
                differences = [np.mean(values) for values in per_rule.values()]
                summary.append(
                    {
                        "modality": modality,
                        "shots": shots,
                        "method": method,
                        "accuracy": float(adapted_correct.mean()),
                        "paired_baseline_accuracy": float(base_correct.mean()),
                        "gain": float(np.mean(differences)),
                        "gain_ci95": paired_interval(differences),
                        "rules": len(per_rule),
                        "predictions": len(selected),
                        "error_introduction": float(
                            (base_correct & ~adapted_correct).sum() / base_correct.sum()
                        )
                        if base_correct.any()
                        else None,
                        "error_recovery": float(
                            (~base_correct & adapted_correct).sum()
                            / (~base_correct).sum()
                        )
                        if (~base_correct).any()
                        else None,
                        "nll": float(np.mean([row["nll"] for row in selected])),
                        "split": selected[0]["split"],
                    }
                )
    return summary


PARITY_TABLES = {
    tuple(
        (sum((value >> bit) & 1 for bit in range(4) if (mask >> bit) & 1) + flip) % 2
        for value in range(16)
    )
    for mask in range(1, 16)
    for flip in (0, 1)
}


def analyze(directory, family=None):
    directory = Path(directory)
    status = json.loads((directory / "status.json").read_text(encoding="utf-8"))
    if status["state"] != "complete" and not (
        family and status.get("stages", {}).get(family, {}).get("state") == "complete"
    ):
        raise ValueError("Only completed runs can enter the measured summary")
    result = {
        "status": "measured",
        "run_id": status["run_id"],
        "source_run_state": status["state"],
        "completed_family": family,
        "bootstrap_draws": 10000,
        "analysis_source_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "classification_nll": "reconstructed from stored scores using float64 logaddexp",
    }
    path = directory / "regression.jsonl"
    if path.exists() and family in (None, "regression"):
        rows = read(path)
        keys = [(row["task_id"], row["method"]) for row in rows]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate regression records")
        result["regression"] = {}
        for regime in sorted({row["regime"] for row in rows}):
            result["regression"][regime] = {}
            for method in sorted({row["method"] for row in rows}):
                selected = [
                    row
                    for row in rows
                    if row["regime"] == regime and row["method"] == method
                ]
                result["regression"][regime][method] = {
                    "query_mse": float(np.mean([row["query_mse"] for row in selected])),
                    "objective_gap": float(
                        np.mean([row["objective_gap"] for row in selected])
                    ),
                    "median_update_ms": float(
                        np.median([row["update_ms"] for row in selected])
                    ),
                    "tasks": len(selected),
                }
    path = directory / "cotraining.jsonl"
    if path.exists() and family in (None, "cotraining"):
        rows = read(path)
        keyed = {
            (
                row["learned_features"],
                row["shifted"],
                row["source_seed"],
                row["task_id"],
                row["train_solver"],
                row["method"],
            ): row["query_mse"]
            for row in rows
        }
        calibrated = {
            (
                row["learned_features"],
                row["shifted"],
                row["source_seed"],
                row["task_id"],
                row["train_solver"],
                row["method"],
            ): row["source_calibrated_query_mse"]
            for row in rows
            if "source_calibrated_query_mse" in row
        }
        if len(keyed) != len(rows):
            raise ValueError("Duplicate co-training records")
        result["cotraining"] = []
        for learned in sorted({row["learned_features"] for row in rows}):
            for shift in (False, True):
                group = [
                    row
                    for row in rows
                    if row["learned_features"] == learned and row["shifted"] == shift
                ]
                seeds = sorted({row["source_seed"] for row in group})
                tasks = sorted({row["task_id"] for row in group})
                cells = {}
                for training in ("gd4", "ridge"):
                    for inference in sorted({row["method"] for row in group}):
                        array = np.array(
                            [
                                [
                                    keyed[
                                        (
                                            learned,
                                            shift,
                                            seed,
                                            task,
                                            training,
                                            inference,
                                        )
                                    ]
                                    for task in tasks
                                ]
                                for seed in seeds
                            ]
                        )
                        cells[training + "/" + inference] = {
                            "query_mse": float(array.mean()),
                            "seed_means": array.mean(axis=1).tolist(),
                        }
                        if calibrated:
                            calibrated_array = np.array(
                                [
                                    [
                                        calibrated[
                                            (
                                                learned,
                                                shift,
                                                seed,
                                                task,
                                                training,
                                                inference,
                                            )
                                        ]
                                        for task in tasks
                                    ]
                                    for seed in seeds
                                ]
                            )
                            cells[training + "/" + inference][
                                "calibrated_query_mse"
                            ] = float(calibrated_array.mean())
                interaction = np.array(
                    [
                        [
                            keyed[(learned, shift, seed, task, "gd4", "ridge")]
                            - keyed[(learned, shift, seed, task, "gd4", "gd4")]
                            - keyed[(learned, shift, seed, task, "ridge", "ridge")]
                            + keyed[(learned, shift, seed, task, "ridge", "gd4")]
                            for task in tasks
                        ]
                        for seed in seeds
                    ]
                )
                result["cotraining"].append(
                    {
                        "learned_features": learned,
                        "shifted": shift,
                        "source_seeds": seeds,
                        "tasks": len(tasks),
                        "cells": cells,
                        "interaction": float(interaction.mean()),
                        "interaction_ci95": crossed_interval(interaction),
                        "interval_unit": "crossed source-seed and task resampling",
                    }
                )
                if calibrated:
                    interaction_calibrated = np.array(
                        [
                            [
                                calibrated[(learned, shift, seed, task, "gd4", "ridge")]
                                - calibrated[(learned, shift, seed, task, "gd4", "gd4")]
                                - calibrated[
                                    (learned, shift, seed, task, "ridge", "ridge")
                                ]
                                + calibrated[
                                    (learned, shift, seed, task, "ridge", "gd4")
                                ]
                                for task in tasks
                            ]
                            for seed in seeds
                        ]
                    )
                    result["cotraining"][-1].update(
                        {
                            "calibrated_interaction": float(
                                interaction_calibrated.mean()
                            ),
                            "calibrated_interaction_ci95": crossed_interval(
                                interaction_calibrated
                            ),
                        }
                    )
    path = directory / "streams.jsonl"
    if path.exists() and family in (None, "streams"):
        rows = read(path)
        result["streams"] = []
        last_block = max(row["block"] for row in rows)
        for conflict in (False, True):
            for descriptor in (False, True):
                for strategy in ("reset", "accumulate", "decay"):
                    group = [
                        row
                        for row in rows
                        if row["block"] == last_block
                        and row["conflict"] == conflict
                        and row["descriptor"] == descriptor
                        and row["method"] == strategy
                    ]
                    current = [
                        row["query_mse"]
                        for row in group
                        if row["query_task"] == row["active_task"]
                    ]
                    old = [
                        row["query_mse"]
                        for row in group
                        if row["query_task"] != row["active_task"]
                    ]
                    result["streams"].append(
                        {
                            "conflict": conflict,
                            "descriptor": descriptor,
                            "method": strategy,
                            "current_mse": float(np.mean(current)),
                            "previous_mse": float(np.mean(old)),
                            "streams": len(current),
                            "current_ci95": paired_interval(current),
                            "previous_ci95": paired_interval(old),
                        }
                    )
    path = directory / "prior.jsonl"
    if path.exists() and family in (None, "prior"):
        rows = read(path)
        result["prior"] = []
        for offset in sorted({row["seed_offset"] for row in rows}):
            for regime in sorted({row["regime"] for row in rows}):
                group = [
                    row
                    for row in rows
                    if row["seed_offset"] == offset and row["regime"] == regime
                ]
                means = {
                    method: float(
                        np.mean(
                            [
                                row["query_mse"]
                                for row in group
                                if row["method"] == method
                            ]
                        )
                    )
                    for method in sorted({row["method"] for row in group})
                }
                lookup = {
                    (row["task_id"], row["method"]): row["query_mse"] for row in group
                }
                by_seed = defaultdict(list)
                for row in group:
                    if row["method"] == "matched_prior_ridge":
                        by_seed[row["seed"]].append(
                            row["query_mse"] - lookup[(row["task_id"], "fixed_gd16")]
                        )
                paired = [float(np.mean(values)) for values in by_seed.values()]
                result["prior"].append(
                    {
                        "seed_offset": offset,
                        "regime": regime,
                        "means": means,
                        "matched_prior_minus_gd16": float(np.mean(paired)),
                        "difference_ci95": paired_interval(paired),
                        "seed_groups": len(paired),
                    }
                )
    path = directory / "uncertainty.jsonl"
    if path.exists() and family in (None, "uncertainty"):
        rows = read(path)
        result["uncertainty"] = []
        groups = defaultdict(list)
        fields = [
            "dimension",
            "support_count",
            "regime",
            "shifted",
            "method",
            "query_group",
        ]
        for row in rows:
            groups[tuple(row[field] for field in fields)].append(row)
        for key, group in groups.items():
            variance = np.concatenate([row["variance"] for row in group])
            errors = np.concatenate([row["squared_error"] for row in group])
            ordered = errors[np.argsort(variance, kind="stable")]
            aurc = float(np.mean(np.cumsum(ordered) / np.arange(1, len(ordered) + 1)))
            coverage = [row["latent_interval_coverage"] for row in group]
            result["uncertainty"].append(
                {
                    **dict(zip(fields, key)),
                    "coverage": float(np.mean(coverage)),
                    "coverage_ci95": paired_interval(coverage),
                    "interval_width": float(
                        np.mean([row["interval_width"] for row in group])
                    ),
                    "mse": float(np.mean(errors)),
                    "risk_coverage_area": aurc,
                    "tasks": len(group),
                }
            )
    path = directory / "retention_language.jsonl"
    generation_path = directory / "generation_control.jsonl"
    if generation_path.exists() and family in (None, "generation_control"):
        rows = read(generation_path)
        if len({(row["task_name"], row["query_id"]) for row in rows}) != len(rows):
            raise ValueError("Duplicate generated answers")
        configuration = json.loads((directory / "manifest.json").read_text())["config"][
            "generation_control"
        ]
        source_rows = read(
            directory.parent / configuration["source_run"] / "protocol_control.jsonl"
        )
        references = {
            (row["task_name"], row["query_id"], row["method"]): row
            for row in source_rows
        }
        result["generation_control"] = {"tasks": [], "paired_comparisons": []}
        for task in sorted({row["task_name"] for row in rows}):
            group = [row for row in rows if row["task_name"] == task]
            parsed = [row for row in group if row["parse_status"] != "unparsed"]
            result["generation_control"]["tasks"].append(
                {
                    "task": task,
                    "queries": len(group),
                    "accuracy": float(
                        np.mean([row["prediction"] == row["target"] for row in group])
                    ),
                    "parse_coverage": len(parsed) / len(group),
                    "conditional_parsed_accuracy": float(
                        np.mean([row["prediction"] == row["target"] for row in parsed])
                    )
                    if parsed
                    else None,
                    "token_limit_rate": float(
                        np.mean([row["reached_token_limit"] for row in group])
                    ),
                }
            )
        for method in ["ab_reference", "native_8"]:
            differences = defaultdict(list)
            for row in rows:
                reference = references[(row["task_name"], row["query_id"], method)]
                differences[row["task_name"]].append(
                    int(row["prediction"] == row["target"])
                    - int(reference["prediction"] == reference["target"])
                )
            effects = [np.mean(values) for values in differences.values()]
            result["generation_control"]["paired_comparisons"].append(
                {
                    "reference": method,
                    "gain": float(np.mean(effects)),
                    "gain_ci95": paired_interval(effects),
                }
            )
        result["generation_control"]["accuracy"] = float(
            np.mean([row["prediction"] == row["target"] for row in rows])
        )
        result["generation_control"]["parse_coverage"] = float(
            np.mean([row["parse_status"] != "unparsed" for row in rows])
        )
        result["generation_control"]["token_limit_rate"] = float(
            np.mean([row["reached_token_limit"] for row in rows])
        )
        from generation_control import parse_answer_prefix

        source_partition = json.loads(
            (
                directory.parent
                / configuration["source_run"]
                / "protocol_control_provenance.json"
            ).read_text()
        )
        classes = {
            task["task"]: task["candidates"] for task in source_partition["tasks"]
        }
        secondary = []
        for row in rows:
            prediction, _ = parse_answer_prefix(
                row["response"], classes[row["task_name"]]
            )
            secondary.append({**row, "prediction": prediction})
        normalized = {
            "designation": "post-hoc answer-prefix normalization of unchanged generated responses",
            "parser_source_sha256": hashlib.sha256(
                (Path(__file__).parent / "generation_control.py").read_bytes()
            ).hexdigest(),
            "accuracy": float(
                np.mean([row["prediction"] == row["target"] for row in secondary])
            ),
            "parse_coverage": float(
                np.mean([row["prediction"] >= 0 for row in secondary])
            ),
            "paired_comparisons": [],
        }
        for method in ["ab_reference", "native_8"]:
            differences = defaultdict(list)
            for row in secondary:
                reference = references[(row["task_name"], row["query_id"], method)]
                differences[row["task_name"]].append(
                    int(row["prediction"] == row["target"])
                    - int(reference["prediction"] == reference["target"])
                )
            effects = [np.mean(values) for values in differences.values()]
            normalized["paired_comparisons"].append(
                {
                    "reference": method,
                    "gain": float(np.mean(effects)),
                    "gain_ci95": paired_interval(effects),
                }
            )
        result["generation_control"]["answer_prefix_normalization"] = normalized
    if path.exists() and family in (None, "retention_language"):
        rows = read(path)
        result["retention_language"] = []
        for method in sorted({row["method"] for row in rows}):
            summary = {"method": method}
            for cohort in ("new", "old"):
                selected = [
                    row
                    for row in rows
                    if row["method"] == method and row["cohort"] == cohort
                ]
                base_correct = np.array(
                    [row["baseline_prediction"] == row["target"] for row in selected]
                )
                adapted_correct = np.array(
                    [row["prediction"] == row["target"] for row in selected]
                )
                effects = defaultdict(list)
                for row in selected:
                    effects[(row["rule_index"], row["old_task"])].append(
                        int(row["prediction"] == row["target"])
                        - int(row["baseline_prediction"] == row["target"])
                    )
                rule_ids = sorted({key[0] for key in effects})
                if cohort == "old":
                    task_names = sorted({key[1] for key in effects})
                    matrix = np.array(
                        [
                            [np.mean(effects[(rule, task)]) for task in task_names]
                            for rule in rule_ids
                        ]
                    )
                    interval = crossed_interval(matrix)
                else:
                    interval = paired_interval(
                        [np.mean(values) for values in effects.values()]
                    )
                summary[cohort] = {
                    "accuracy": float(adapted_correct.mean()),
                    "baseline_accuracy": float(base_correct.mean()),
                    "gain": float(
                        (adapted_correct.astype(float) - base_correct).mean()
                    ),
                    "gain_ci95": interval,
                    "error_introduction": float(
                        (base_correct & ~adapted_correct).sum() / base_correct.sum()
                    )
                    if base_correct.any()
                    else None,
                    "error_recovery": float(
                        (~base_correct & adapted_correct).sum() / (~base_correct).sum()
                    )
                    if (~base_correct).any()
                    else None,
                    "new_states": len(rule_ids),
                    "unique_queries": len({row["query_id"] for row in selected}),
                }
            result["retention_language"].append(summary)
    path = directory / "backbones.jsonl"
    if not path.exists():
        path = directory / "natural.jsonl"
    if not path.exists():
        path = directory / "oracle.jsonl"
    if not path.exists():
        path = directory / "feature_control.jsonl"
    if not path.exists():
        path = directory / "protocol_control.jsonl"
    if family in (
        "backbones",
        "natural",
        "oracle",
        "feature_control",
        "protocol_control",
    ):
        path = directory / (family + ".jsonl")
    if path.exists() and family in (
        None,
        "backbones",
        "natural",
        "oracle",
        "feature_control",
        "protocol_control",
    ):
        rows = read(path)
        unique = [
            (row["modality"], row["task_id"], row["method"], row["query_id"])
            for row in rows
        ]
        if len(unique) != len(set(unique)):
            raise ValueError("Duplicate backbone predictions")
        result[path.stem] = summarize_predictions(rows)
        if rows and "rule_table" in rows[0]:
            strata = {}
            for name, predicate in [
                ("parity", lambda row: tuple(row["rule_table"]) in PARITY_TABLES),
                (
                    "arbitrary_balanced",
                    lambda row: tuple(row["rule_table"]) not in PARITY_TABLES,
                ),
                (
                    "lora_matched_subset",
                    lambda row: row["rule_index"] < 8 and row["draw"] == 0,
                ),
            ]:
                subset = [row for row in rows if predicate(row)]
                if subset:
                    strata[name] = summarize_predictions(subset)
            result["rule_family_strata"] = strata
    destination = "analysis_" + family + ".json" if family else "analysis.json"
    (directory / destination).write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    parser.add_argument("--family")
    args = parser.parse_args()
    result = analyze(args.directory, args.family)
    print(json.dumps(result, indent=2))
