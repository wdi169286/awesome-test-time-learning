"""Symbolic attribute controls on exactly the completed independent scene tasks."""

import json
from pathlib import Path

import torch
from common import Records, digest, write_json
from scenes import SCENES, label
from solvers import ridge


def pattern(scene):
    bits = [scene[0] in (0, 1), scene[1] == 0, scene[2] == 0, scene[3] == 0]
    return sum(int(value) << bit for bit, value in enumerate(bits))


def run(config, output):
    source = Path("results") / config["source_run"]
    status = json.loads((source / "status.json").read_text())
    if status.get("stages", {}).get("backbones", {}).get("state") != "complete":
        raise ValueError("The source scene stage must be complete")
    path = source / "backbones.jsonl"
    conditions = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["modality"] != "language" or row["method"] != "base":
                continue
            key = (row["rule_index"], row["draw"], row["shots"])
            conditions.setdefault(key, []).append(row)
    features = torch.nn.functional.one_hot(
        torch.tensor([pattern(scene) for scene in SCENES]), 16
    ).double()
    features = torch.cat(
        [features, torch.ones(len(SCENES), 1, dtype=torch.float64)], dim=-1
    )
    records = Records(Path(output) / "oracle.jsonl")
    try:
        for (rule_index, draw, shots), rows in conditions.items():
            table = tuple(rows[0]["rule_table"])
            support_ids = rows[0]["support_ids"]
            support_targets = [label(SCENES[index], table) for index in support_ids]
            onehot = torch.nn.functional.one_hot(
                torch.tensor(support_targets), 2
            ).double()
            estimate = ridge(features[support_ids], onehot, config["regularization"])
            associations = {
                pattern(SCENES[index]): target
                for index, target in zip(support_ids, support_targets)
            }
            for row in rows:
                query_id = row["query_id"]
                known = associations.get(pattern(SCENES[query_id]))
                lookup = (
                    [0.0, 0.0]
                    if known is None
                    else ([1.0, 0.0] if known == 0 else [0.0, 1.0])
                )
                predictions = {
                    "latent_lookup": torch.tensor(lookup),
                    "latent_table_ridge": features[query_id] @ estimate,
                }
                for method, scores in predictions.items():
                    records.add(
                        status="measured",
                        family="oracle",
                        modality="oracle_attributes",
                        split="evaluation",
                        task_id=row["task_id"],
                        rule_index=rule_index,
                        rule_table=list(table),
                        draw=draw,
                        shots=shots,
                        method=method,
                        query_id=query_id,
                        target=row["target"],
                        prediction=int(scores.argmax()),
                        baseline_prediction=row["baseline_prediction"],
                        scores=scores.tolist(),
                        nll=-torch.log_softmax(scores.double(), dim=-1)[
                            row["target"]
                        ].item(),
                        support_ids=support_ids,
                        pattern_seen_in_support=known is not None,
                    )
    finally:
        records.close()
    write_json(
        Path(output) / "source_records.json",
        {
            "source_run": config["source_run"],
            "stage": "backbones",
            "source_run_state": status["state"],
            "source_prediction_sha256": digest(path),
            "extra_information": "true binary scene attributes",
            "conditions": len(conditions),
        },
    )
    return {
        "conditions": len(conditions),
        "control": "known latent attributes with support-only fitting",
    }
