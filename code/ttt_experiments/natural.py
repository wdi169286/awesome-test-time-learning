"""A fixed BBH binary subset with support/query separation and real LM adaptation."""

import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
from backbones import LanguageBackbone, head_predictions, lora_condition
from common import Records, digest, elapsed, write_json


def format_prompt(question, classes, examples=None):
    instruction = f"Solve the problem. Reply with exactly A for '{classes[0]}' or B for '{classes[1]}'."
    parts = [instruction]
    if examples:
        for source, answer in examples:
            parts.extend([source, "Answer " + "AB"[answer]])
    parts.extend([question, "Answer"])
    return "\n".join(parts)


def run(config, output):
    records = Records(Path(output) / "natural.jsonl")
    backbone = LanguageBackbone(config["language"], output)
    try:
        for task_index, task in enumerate(config["tasks"]):
            path = Path("data/bbh") / (task + ".json")
            data = json.loads(path.read_text())["examples"]
            classes = sorted({row["target"] for row in data})
            if len(classes) != 2:
                raise ValueError("The binary protocol needs two candidate classes")
            labels = np.array([classes.index(row["target"]) for row in data])
            prompts = [format_prompt(row["input"], classes) for row in data]
            features, base = backbone.scores(prompts, config["batch_size"])
            torch.save(
                {
                    "features": features,
                    "base_scores": base,
                    "classes": classes,
                    "data_sha256": digest(path),
                },
                Path(output) / (task + "_features.pt"),
            )
            query_rng = np.random.default_rng(7100000 + task_index)
            query_ids = query_rng.permutation(len(data))[: config["queries"]].tolist()
            support_pool = np.setdiff1d(np.arange(len(data)), query_ids)
            partitions = []
            for draw in range(config["draws"]):
                generator = np.random.default_rng(7200000 + task_index * 100 + draw)
                by_class = [
                    generator.permutation(support_pool[labels[support_pool] == label])
                    for label in (0, 1)
                ]
                maximum = max(config["shots"])
                if min(len(group) for group in by_class) < maximum // 2:
                    raise ValueError(
                        "Insufficient balanced support after query reservation"
                    )
                order = (
                    np.column_stack(
                        (by_class[0][: maximum // 2], by_class[1][: maximum // 2])
                    )
                    .reshape(-1)
                    .tolist()
                )
                for shots in config["shots"]:
                    support_ids = order[:shots]
                    assert not set(support_ids) & set(query_ids)
                    predictions, metadata = head_predictions(
                        features, base, support_ids, labels, query_ids, config
                    )
                    if config["icl"]:
                        examples = [
                            (data[index]["input"], int(labels[index]))
                            for index in support_ids
                        ]
                        icl_prompts = [
                            format_prompt(data[index]["input"], classes, examples)
                            for index in query_ids
                        ]
                        (_, predictions["icl"]), inference_ms = elapsed(
                            partial(backbone.scores, icl_prompts, config["batch_size"]),
                            backbone.device,
                        )
                        metadata["icl"] = {
                            "update_ms": 0.0,
                            "query_batch_ms": inference_ms,
                            "queries": len(query_ids),
                        }
                    if config["lora"]["enabled"] and draw < config.get(
                        "lora_draw_limit", config["draws"]
                    ):
                        adapted = lora_condition(
                            backbone,
                            support_ids,
                            labels,
                            query_ids,
                            config["lora"],
                            7300000 + 100 * task_index + draw,
                            prompts,
                            config["batch_size"],
                        )
                        torch.testing.assert_close(
                            adapted[0]["logits"], base[query_ids], atol=0.1, rtol=0.02
                        )
                        for step, value in adapted.items():
                            if step:
                                predictions[f"lora_{step}"] = value["logits"]
                                metadata[f"lora_{step}"] = {
                                    key: item
                                    for key, item in value.items()
                                    if key != "logits"
                                }
                    for method, scores in predictions.items():
                        log_probs = torch.log_softmax(scores.double(), dim=-1)
                        for position, query_id in enumerate(query_ids):
                            answer = int(labels[query_id])
                            records.add(
                                status="measured",
                                family="natural",
                                modality="language",
                                split="independent_public_benchmark",
                                task_id=f"{task}_draw{draw}_k{shots}",
                                rule_index=task_index,
                                task_name=task,
                                draw=draw,
                                shots=shots,
                                method=method,
                                support_ids=support_ids,
                                query_id=query_id,
                                target=answer,
                                prediction=int(scores[position].argmax()),
                                baseline_prediction=int(base[query_id].argmax()),
                                nll=-log_probs[position, answer].item(),
                                scores=scores[position].double().tolist(),
                                adaptation=metadata.get(method, {}),
                            )
                    partitions.append(
                        {"draw": draw, "shots": shots, "support_ids": support_ids}
                    )
            write_json(
                Path(output) / (task + "_partition.json"),
                {
                    "query_ids": query_ids,
                    "supports": partitions,
                    "classes": classes,
                    "source_sha256": digest(path),
                },
            )
    finally:
        records.close()
    return {
        "tasks": config["tasks"],
        "queries_per_task": config["queries"],
        "draws": config["draws"],
    }
