"""Support-only constant log-odds control on saved A/B records; no model execution."""

import json

import numpy as np
import torch

from common import Jsonl, original_root, save, sha


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    return np.exp(-np.logaddexp(0, -x))


def fit_bias(log_odds, labels):
    assert len(log_odds) == len(labels) and len(log_odds) > 0
    left, right = -30.0, 30.0
    for _ in range(100):
        middle = (left + right) / 2
        if (sigmoid(log_odds + middle) - labels).sum() > 0:
            right = middle
        else:
            left = middle
    return (left + right) / 2


def run(config, out):
    root = original_root()
    records = Jsonl(out / "bias.jsonl")
    provenance = []
    for task in config["language"]["tasks"]:
        data_path = root / "data/bbh" / (task + ".json")
        data = json.loads(data_path.read_text())["examples"]
        directory = root / "results" / config["bias"]["source_run"]
        fp = directory / (task + "_features.pt")
        pp = directory / (task + "_partition.json")
        cached = torch.load(fp, map_location="cpu", weights_only=False)
        split = json.loads(pp.read_text())
        classes = cached["classes"]
        assert sha(data_path) == cached["data_sha256"]
        scores = cached["base_scores"].double().numpy()
        labels = np.array([classes.index(row["target"]) for row in data])
        odds = scores[:, 1] - scores[:, 0]
        queries = split["query_ids"]
        for draw in config["bias"]["draws"]:
            support = next(
                x["support_ids"]
                for x in split["supports"]
                if x["draw"] == draw and x["shots"] == config["bias"]["shots"]
            )
            assert not set(support) & set(queries)
            intercept = fit_bias(odds[support], labels[support])
            for q in queries:
                for method, delta in [("base", 0.0), ("constant_bias", intercept)]:
                    d = float(odds[q] + delta)
                    y = int(labels[q])
                    records.add(
                        task=task,
                        draw=draw,
                        query_id=q,
                        target=y,
                        method=method,
                        prediction=int(d > 0),
                        log_odds=d,
                        nll=float(np.logaddexp(0, d) - y * d),
                        intercept=delta,
                        support_ids=support,
                        cohort="explicitly_reused_evaluation",
                    )
        provenance.append(
            dict(
                task=task,
                features_sha256=sha(fp),
                partition_sha256=sha(pp),
                data_sha256=sha(data_path),
            )
        )
    records.close()
    save(out / "bias_provenance.json", provenance)
    return dict(
        records=records.count,
        designation="post_hoc_existing_cohort",
        new_backbone_executions=0,
    )
