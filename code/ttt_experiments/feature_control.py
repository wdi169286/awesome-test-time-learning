"""Native-dimensional feature controls using the saved backbone computation."""

import json
from pathlib import Path

import torch
from common import Records, digest, write_json
from scenes import SCENES, label


def dual_ridge(x, targets, regularization):
    gram = x @ x.T + regularization * torch.eye(x.shape[0], dtype=x.dtype)
    return x.T @ torch.linalg.solve(gram, targets)


def run(config, output):
    source = Path("results") / config["source_run"]
    status = json.loads((source / "status.json").read_text())
    if status.get("stages", {}).get("backbones", {}).get("state") != "complete":
        raise ValueError("Source backbone stage is incomplete")
    conditions = {}
    with (source / "backbones.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["method"] == "base":
                key = (row["modality"], row["rule_index"], row["draw"], row["shots"])
                conditions.setdefault(key, []).append(row)
    caches = {}
    for modality in ("language", "visual"):
        path = source / (modality + "_features.pt")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        features = torch.nn.functional.normalize(saved["features"].double(), dim=-1)
        features = torch.cat(
            [features, torch.ones(len(features), 1, dtype=torch.float64)], dim=-1
        )
        caches[modality] = (features, saved["base_scores"].double(), digest(path))
    records = Records(Path(output) / "feature_control.jsonl")
    try:
        for (modality, rule_index, draw, shots), rows in conditions.items():
            features, base, _ = caches[modality]
            table = tuple(rows[0]["rule_table"])
            ids = rows[0]["support_ids"]
            targets = torch.nn.functional.one_hot(
                torch.tensor([label(SCENES[index], table) for index in ids]), 2
            ).double()
            x = features[ids]
            direct = dual_ridge(x, targets, config["regularization"])
            residual = dual_ridge(
                x, targets - torch.softmax(base[ids], dim=-1), config["regularization"]
            )
            for row in rows:
                index = row["query_id"]
                nearest = int((features[index, :-1] @ x[:, :-1].T).argmax())
                predictions = {
                    "full_feature_direct_ridge": features[index] @ direct,
                    "full_feature_residual_ridge": base[index]
                    + config["residual_scale"] * (features[index] @ residual),
                    "full_feature_nearest_neighbor": targets[nearest],
                }
                for method, scores in predictions.items():
                    records.add(
                        status="measured",
                        family="feature_control",
                        modality=modality,
                        split="posthoc_representation_control",
                        task_id=row["task_id"],
                        rule_index=rule_index,
                        rule_table=list(table),
                        draw=draw,
                        shots=shots,
                        method=method,
                        query_id=index,
                        target=row["target"],
                        prediction=int(scores.argmax()),
                        baseline_prediction=row["baseline_prediction"],
                        scores=scores.tolist(),
                        nll=-torch.log_softmax(scores, dim=-1)[row["target"]].item(),
                        support_ids=ids,
                        feature_dimension=features.shape[1] - 1,
                    )
    finally:
        records.close()
    write_json(
        Path(output) / "source_records.json",
        {
            "source_run": config["source_run"],
            "stage": "backbones",
            "cache_sha256": {
                modality: values[2] for modality, values in caches.items()
            },
            "state_budget": "native feature dimension, larger than projected head",
        },
    )
    return {
        "conditions": len(conditions),
        "feature_dimensions": {
            modality: values[0].shape[1] - 1 for modality, values in caches.items()
        },
    }
