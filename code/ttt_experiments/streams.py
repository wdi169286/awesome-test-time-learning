"""Persistent linear states with controlled task conflicts and addressing."""

import math
from pathlib import Path

import torch
from common import Records
from solvers import ridge


def run(config, output):
    records = Records(Path(output) / "streams.jsonl")
    try:
        for seed in range(config["tasks"]):
            for conflict in (False, True):
                for descriptor in (False, True):
                    generator = torch.Generator().manual_seed(2000000 + seed)
                    coefficient = torch.randn(
                        8, 2, generator=generator, dtype=torch.float64
                    ) / math.sqrt(8)
                    other = -coefficient if conflict else coefficient.clone()
                    query = torch.randn(32, 8, generator=generator, dtype=torch.float64)
                    support = [
                        torch.randn(
                            config["support_count"],
                            8,
                            generator=generator,
                            dtype=torch.float64,
                        )
                        for _ in range(config["blocks"])
                    ]
                    noise = [
                        0.1
                        * torch.randn(
                            config["support_count"],
                            2,
                            generator=generator,
                            dtype=torch.float64,
                        )
                        for _ in range(config["blocks"])
                    ]
                    for strategy in ("reset", "accumulate", "decay"):
                        history_x = []
                        history_y = []
                        ages = []
                        for block in range(config["blocks"]):
                            task = block % 2
                            feature = torch.zeros(
                                config["support_count"], 16, dtype=torch.float64
                            )
                            offset = 8 * task if descriptor else 0
                            feature[:, offset : offset + 8] = support[block]
                            values = (
                                support[block] @ (coefficient if task == 0 else other)
                                + noise[block]
                            )
                            if strategy == "reset":
                                history_x, history_y, ages = [], [], []
                            history_x.append(feature)
                            history_y.append(values)
                            ages.append(block)
                            x = torch.cat(history_x)
                            y = torch.cat(history_y)
                            weights = torch.cat(
                                [
                                    torch.full(
                                        (item.shape[0],),
                                        config["decay"] ** (block - age)
                                        if strategy == "decay"
                                        else 1.0,
                                        dtype=torch.float64,
                                    )
                                    for item, age in zip(history_x, ages)
                                ]
                            )
                            estimate = ridge(
                                x, y, config["regularization"], weights=weights
                            )
                            for query_task in (0, 1):
                                query_features = torch.zeros(
                                    32, 16, dtype=torch.float64
                                )
                                query_offset = 8 * query_task if descriptor else 0
                                query_features[:, query_offset : query_offset + 8] = (
                                    query
                                )
                                target = query @ (
                                    coefficient if query_task == 0 else other
                                )
                                prediction = query_features @ estimate
                                records.add(
                                    status="measured",
                                    family="streams",
                                    task_id=f"stream{seed}_c{int(conflict)}_d{int(descriptor)}",
                                    method=strategy,
                                    seed=seed,
                                    conflict=conflict,
                                    descriptor=descriptor,
                                    block=block,
                                    active_task=task,
                                    query_task=query_task,
                                    query_mse=(prediction - target)
                                    .square()
                                    .mean()
                                    .item(),
                                    state_dimension=16,
                                    support_observations=sum(
                                        item.shape[0] for item in history_x
                                    ),
                                    prior_convention="fixed ridge prior plus discounted observation weights",
                                )
    finally:
        records.close()
    return {"streams": config["tasks"] * 4}
