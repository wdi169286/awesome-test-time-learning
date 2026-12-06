"""Post-hoc candidate-label controls on the fixed BBH query cohort."""

import json
from pathlib import Path

import torch
from backbones import LanguageBackbone
from common import Records, digest, write_json
from natural import format_prompt


def sequence_scores(backbone, prompts, candidates, batch_size):
    """Score complete candidate continuations with a causal, summed log likelihood."""
    scores = []
    token_ids = [
        backbone.tokenizer.encode(candidate, add_special_tokens=False)
        for candidate in candidates
    ]
    if any(not ids for ids in token_ids):
        raise ValueError("Candidates must contain at least one token")
    for offset in range(0, len(prompts), batch_size):
        tokens = backbone.encode(prompts[offset : offset + batch_size])
        prefixes = [
            row[mask.bool()].tolist()
            for row, mask in zip(tokens.input_ids, tokens.attention_mask)
        ]
        sequences = [prefix + answer for prefix in prefixes for answer in token_ids]
        width = max(map(len, sequences))
        if width > backbone.max_context:
            raise ValueError("Candidate continuation exceeds the context budget")
        inputs = torch.full(
            (len(sequences), width),
            backbone.tokenizer.pad_token_id,
            dtype=torch.long,
            device=backbone.device,
        )
        mask = torch.zeros_like(inputs)
        for row, sequence in enumerate(sequences):
            inputs[row, -len(sequence) :] = torch.tensor(
                sequence, device=backbone.device
            )
            mask[row, -len(sequence) :] = 1
        with torch.no_grad():
            hidden = backbone.model.model(
                input_ids=inputs, attention_mask=mask
            ).last_hidden_state
            values = []
            for row in range(len(sequences)):
                answer = token_ids[row % len(token_ids)]
                positions = hidden[row, width - len(answer) - 1 : width - 1]
                log_probs = torch.log_softmax(
                    backbone.model.lm_head(positions).double(), dim=-1
                )
                value = log_probs[
                    torch.arange(len(answer), device=backbone.device), answer
                ].sum()
                values.append(value.cpu())
        scores.append(torch.stack(values).reshape(len(prefixes), len(candidates)))
    return torch.cat(scores)


def run(config, output):
    source = Path("results") / config["source_run"]
    source_rows = [
        json.loads(line) for line in (source / "natural.jsonl").read_text().splitlines()
    ]
    if json.loads((source / "status.json").read_text())["state"] != "complete":
        raise ValueError("Protocol controls require a complete source run")
    backbone = LanguageBackbone(config["language"], output)
    records = Records(Path(output) / "protocol_control.jsonl")
    provenance = {
        "source_run": config["source_run"],
        "source_sha256": digest(source / "natural.jsonl"),
        "designation": "post-hoc diagnostic on reused fixed queries",
        "candidate_length": "summed full-continuation log likelihood",
        "tasks": [],
    }
    check_prompts = [format_prompt("A short scoring check.", ["False", "True"])]
    _, direct = backbone.scores(check_prompts, 1)
    likelihood = sequence_scores(backbone, check_prompts, ["A", "B"], 1)
    # Subtracting a row-wise normalization leaves the candidate log odds equal.
    torch.testing.assert_close(
        likelihood[:, 1] - likelihood[:, 0],
        (direct[:, 1] - direct[:, 0]).double(),
        atol=0.15,
        rtol=0.02,
    )
    provenance["sequence_score_check_log_odds_error"] = float(
        ((likelihood[:, 1] - likelihood[:, 0]) - (direct[:, 1] - direct[:, 0]))
        .abs()
        .max()
    )
    try:
        for task_index, task in enumerate(config["tasks"]):
            data = json.loads((Path("data/bbh") / (task + ".json")).read_text())[
                "examples"
            ]
            classes = sorted({row["target"] for row in data})
            reference = [
                row
                for row in source_rows
                if row["task_name"] == task
                and row["draw"] == 0
                and row["shots"] == config["shots"]
                and row["method"] == "base"
            ]
            query_ids = [row["query_id"] for row in reference]
            if len(query_ids) != config["queries"]:
                raise ValueError("Incomplete source query cohort")
            support_ids = reference[0]["support_ids"]
            predictions = {
                "ab_reference": torch.tensor([row["scores"] for row in reference]),
            }
            swapped = [
                format_prompt(data[index]["input"], classes[::-1])
                for index in query_ids
            ]
            _, reversed_scores = backbone.scores(swapped, config["batch_size"])
            predictions["ab_reversed"] = reversed_scores.flip(-1)
            predictions["ab_permutation_mean"] = (
                predictions["ab_reference"].double()
                + predictions["ab_reversed"].double()
            ) / 2
            for shots in (0, config["shots"]):
                prompts = []
                for index in query_ids:
                    parts = [
                        f"Solve the problem. Reply with exactly '{classes[0]}' or '{classes[1]}'."
                    ]
                    for support_id in support_ids[:shots]:
                        parts.extend(
                            [
                                data[support_id]["input"],
                                "Answer " + data[support_id]["target"],
                            ]
                        )
                    parts.extend([data[index]["input"], "Answer"])
                    prompts.append("\n".join(parts))
                predictions[f"native_{shots}"] = sequence_scores(
                    backbone, prompts, classes, config["batch_size"]
                )
            provenance["tasks"].append(
                {
                    "task": task,
                    "candidates": classes,
                    "query_ids": query_ids,
                    "support_ids": support_ids,
                }
            )
            for method, scores in predictions.items():
                log_probs = torch.log_softmax(scores.double(), dim=-1)
                for position, query_id in enumerate(query_ids):
                    target = classes.index(data[query_id]["target"])
                    records.add(
                        status="measured",
                        family="protocol_control",
                        modality="language",
                        split="post_hoc_reused_public_benchmark",
                        task_id=task,
                        rule_index=task_index,
                        task_name=task,
                        shots=config["shots"],
                        method=method,
                        query_id=query_id,
                        target=target,
                        prediction=int(scores[position].argmax()),
                        baseline_prediction=reference[position]["baseline_prediction"],
                        scores=scores[position].tolist(),
                        nll=-log_probs[position, target].item(),
                    )
    finally:
        records.close()
    write_json(Path(output) / "protocol_control_provenance.json", provenance)
    return {
        "tasks": len(config["tasks"]),
        "queries": config["queries"],
        "designation": provenance["designation"],
    }
