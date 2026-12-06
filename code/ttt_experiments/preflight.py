"""Check actual BBH prompt lengths before its independent evaluation stage."""

import argparse
import json
from pathlib import Path

import numpy as np
from natural import format_prompt
from transformers import AutoTokenizer


def run(configuration):
    c = json.loads(Path(configuration).read_text())["natural"]
    tokenizer = AutoTokenizer.from_pretrained(
        c["language"]["checkpoint"], local_files_only=True
    )
    result = {}
    for task_index, task in enumerate(c["tasks"]):
        data = json.loads((Path("data/bbh") / (task + ".json")).read_text())["examples"]
        classes = sorted({row["target"] for row in data})
        labels = np.array([classes.index(row["target"]) for row in data])
        query_rng = np.random.default_rng(7100000 + task_index)
        queries = query_rng.permutation(len(data))[: c["queries"]].tolist()
        pool = np.setdiff1d(np.arange(len(data)), queries)
        maximum = 0
        for draw in range(c["draws"]):
            rng = np.random.default_rng(7200000 + task_index * 100 + draw)
            groups = [
                rng.permutation(pool[labels[pool] == answer]) for answer in (0, 1)
            ]
            k = max(c["shots"])
            supports = (
                np.column_stack((groups[0][: k // 2], groups[1][: k // 2]))
                .reshape(-1)
                .tolist()
            )
            examples = [
                (data[index]["input"], int(labels[index])) for index in supports
            ]
            for query in queries:
                prompt = format_prompt(data[query]["input"], classes, examples)
                chat = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                maximum = max(maximum, len(chat))
        result[task] = maximum
    destination = Path("results") / "bbh_preflight.json"
    destination.write_text(
        json.dumps(
            {
                "maximum_prompt_tokens": result,
                "tested_limit": c["language"]["max_context"],
            },
            indent=2,
        )
    )
    print(json.dumps(result))
    if max(result.values()) > c["language"]["max_context"]:
        raise ValueError("An actual prompt exceeds the configured context budget")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    run(parser.parse_args().config)
