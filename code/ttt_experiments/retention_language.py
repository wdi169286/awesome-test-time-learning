"""Measure earlier-task interference while a newly learned state is retained."""

import json
from pathlib import Path

import numpy as np
import torch
from backbones import LanguageBackbone, head_predictions, lora_condition, prompt
from common import Records, digest, write_json
from natural import format_prompt
from scenes import SCENES, episode


def run(config, output):
    records = Records(Path(output) / "retention_language.jsonl")
    backbone = LanguageBackbone(config["language"], output)
    prompts = [prompt(scene) for scene in SCENES]
    targets = [0] * len(SCENES)
    old_tasks = [None] * len(SCENES)
    source_records = []
    for task_index, task in enumerate(config["old_tasks"]):
        path = Path("data/bbh") / (task + ".json")
        data = json.loads(path.read_text())["examples"]
        classes = sorted({row["target"] for row in data})
        rng = np.random.default_rng(7100000 + task_index)
        ids = rng.permutation(len(data))[: config["old_queries_per_task"]].tolist()
        for index in ids:
            prompts.append(format_prompt(data[index]["input"], classes))
            targets.append(classes.index(data[index]["target"]))
            old_tasks.append(task)
        source_records.append({"task": task, "query_ids": ids, "sha256": digest(path)})
    features, base = backbone.scores(prompts, config["batch_size"])
    write_json(Path(output) / "old_query_partition.json", source_records)
    old_ids = list(range(len(SCENES), len(prompts)))
    try:
        for index in range(config["rules"]):
            rule_index = config["rule_offset"] + index
            rule, support_ids, new_ids, scene_labels = episode(
                rule_index,
                0,
                config["shots"],
                config["new_queries"],
                "evaluation",
                "fixed_balanced",
            )
            labels = np.array(scene_labels.tolist() + targets[len(SCENES) :])
            query_ids = new_ids + old_ids
            predictions, metadata = head_predictions(
                features, base, support_ids, labels, query_ids, config
            )
            adapted = lora_condition(
                backbone,
                support_ids,
                labels,
                query_ids,
                config["lora"],
                9400000 + rule_index,
                prompts,
                config["batch_size"],
            )
            torch.testing.assert_close(
                adapted[0]["logits"], base[query_ids], atol=0.1, rtol=0.02
            )
            for step, value in adapted.items():
                if step:
                    method = f"lora_{step}"
                    predictions[method] = value["logits"]
                    metadata[method] = {
                        key: item for key, item in value.items() if key != "logits"
                    }
            for method, scores in predictions.items():
                log_probs = torch.log_softmax(scores.double(), dim=-1)
                for position, query_id in enumerate(query_ids):
                    target = int(labels[query_id])
                    records.add(
                        status="measured",
                        family="retention_language",
                        task_id=f"new_rule{rule_index}",
                        rule_index=rule_index,
                        rule_table=list(rule),
                        method=method,
                        shots=config["shots"],
                        query_id=query_id,
                        cohort="old" if query_id >= len(SCENES) else "new",
                        old_task=old_tasks[query_id],
                        support_ids=support_ids,
                        target=target,
                        prediction=int(scores[position].argmax()),
                        baseline_prediction=int(base[query_id].argmax()),
                        nll=-log_probs[position, target].item(),
                        scores=scores[position].double().tolist(),
                        adaptation=metadata.get(method, {}),
                    )
    finally:
        records.close()
    return {
        "new_rules": config["rules"],
        "old_tasks": config["old_tasks"],
        "state": "retained for both novel and earlier queries",
    }
