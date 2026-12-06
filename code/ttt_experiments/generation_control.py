"""Fixed-parser native-answer generation on the existing BBH diagnostic cohort."""

import json
import re
import time
from pathlib import Path


def parse_answer(response, classes):
    """Accept an exact first-line answer or an explicitly marked final answer."""
    first = next((line.strip() for line in response.splitlines() if line.strip()), "")
    first = first.strip(" \t\"'`*.")
    for index, candidate in enumerate(classes):
        if first.casefold() == candidate.casefold():
            return index, "exact_first_line"
    candidates = "|".join(re.escape(value) for value in classes)
    pattern = rf"(?:final\s+answer|the\s+answer)\s*(?:is)?\s*[:=]?\s*[\"'`*]*({candidates})(?!\w)"
    matches = list(re.finditer(pattern, response, flags=re.IGNORECASE))
    if matches:
        answer = matches[-1].group(1).casefold()
        return next(
            index
            for index, candidate in enumerate(classes)
            if candidate.casefold() == answer
        ), "explicit_answer"
    return -1, "unparsed"


def parse_answer_prefix(response, classes):
    """Secondary response normalization, added after inspecting answer prefixes."""
    prediction, status = parse_answer(response, classes)
    if prediction >= 0:
        return prediction, status
    candidates = "|".join(re.escape(value) for value in classes)
    pattern = rf"(?:^|\n)\s*Answer\s*:?\s*[\"'`*]*({candidates})(?!\w)"
    matches = list(re.finditer(pattern, response, flags=re.IGNORECASE))
    if matches:
        answer = matches[-1].group(1).casefold()
        return next(
            index
            for index, candidate in enumerate(classes)
            if candidate.casefold() == answer
        ), "answer_prefix"
    return -1, "unparsed"


def run(config, output):
    import torch
    from backbones import LanguageBackbone
    from common import Records, digest, write_json

    # Parser cases are fixed before any generated response is examined.
    assert parse_answer("Yes.\nExplanation", ["No", "Yes"]) == (1, "exact_first_line")
    assert parse_answer("The answer is invalid.", ["invalid", "valid"]) == (
        0,
        "explicit_answer",
    )
    assert parse_answer("Both valid and invalid occur here", ["invalid", "valid"]) == (
        -1,
        "unparsed",
    )
    assert parse_answer("The final answer is (B).", ["(A)", "(B)"]) == (
        1,
        "explicit_answer",
    )
    source = Path("results") / config["source_run"]
    if json.loads((source / "status.json").read_text())["state"] != "complete":
        raise ValueError("Generation requires a complete diagnostic source run")
    partition = json.loads((source / "protocol_control_provenance.json").read_text())
    backbone = LanguageBackbone(config["language"], output)
    records = Records(Path(output) / "generation_control.jsonl")
    try:
        for task_index, task in enumerate(partition["tasks"]):
            data = json.loads(
                (Path("data/bbh") / (task["task"] + ".json")).read_text()
            )["examples"]
            classes = task["candidates"]
            prompts = []
            for query_id in task["query_ids"]:
                parts = [
                    f"Solve the problem. Reply with exactly '{classes[0]}' or '{classes[1]}'."
                ]
                for support_id in task["support_ids"]:
                    parts.extend(
                        [
                            data[support_id]["input"],
                            "Answer " + data[support_id]["target"],
                        ]
                    )
                parts.extend([data[query_id]["input"], "Answer"])
                prompts.append("\n".join(parts))
            for offset in range(0, len(prompts), config["batch_size"]):
                batch = prompts[offset : offset + config["batch_size"]]
                tokens = backbone.encode(batch)
                torch.cuda.synchronize(backbone.device)
                start = time.perf_counter()
                with torch.no_grad():
                    generated = backbone.model.generate(
                        **tokens,
                        do_sample=False,
                        max_new_tokens=config["max_new_tokens"],
                        pad_token_id=backbone.tokenizer.pad_token_id,
                        eos_token_id=backbone.tokenizer.eos_token_id,
                        use_cache=True,
                    )
                torch.cuda.synchronize(backbone.device)
                elapsed_ms = (time.perf_counter() - start) * 1000
                completions = generated[:, tokens.input_ids.shape[1] :]
                for position, completion in enumerate(completions):
                    response = backbone.tokenizer.decode(
                        completion, skip_special_tokens=True
                    )
                    prediction, parse_status = parse_answer(response, classes)
                    query_id = task["query_ids"][offset + position]
                    ids = completion.tolist()
                    length = (
                        ids.index(backbone.tokenizer.eos_token_id) + 1
                        if backbone.tokenizer.eos_token_id in ids
                        else len(ids)
                    )
                    records.add(
                        status="measured",
                        family="generation_control",
                        task_name=task["task"],
                        rule_index=task_index,
                        query_id=query_id,
                        support_ids=task["support_ids"],
                        target=classes.index(data[query_id]["target"]),
                        prediction=prediction,
                        parse_status=parse_status,
                        response=response,
                        generated_tokens=ids[:length],
                        reached_token_limit=length == config["max_new_tokens"]
                        and ids[length - 1] != backbone.tokenizer.eos_token_id,
                        batch_generation_ms=elapsed_ms,
                    )
    finally:
        records.close()
    write_json(
        Path(output) / "generation_provenance.json",
        {
            "source_run": config["source_run"],
            "source_sha256": digest(source / "protocol_control_provenance.json"),
            "designation": "post-hoc generation diagnostic on reused queries and supports",
            "parser": "exact first nonempty line or explicitly marked final answer, unparsed is incorrect",
            "thinking": False,
            "shots": 8,
        },
    )
    return {
        "tasks": len(partition["tasks"]),
        "max_new_tokens": config["max_new_tokens"],
    }
