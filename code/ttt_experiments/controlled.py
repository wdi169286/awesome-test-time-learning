"""Measured synthetic-task experiments for estimation and co-trained computation."""

import math
from functools import partial
from pathlib import Path

import torch
from common import Records, elapsed, seed_all, write_json
from solvers import normal_system, objective, ridge, solve


def regression_problem(
    dimension, support_count, regime, seed, noise_scale, queries, seed_offset
):
    generator = torch.Generator().manual_seed(seed_offset + seed)
    coefficient = torch.randn(
        dimension, 2, generator=generator, dtype=torch.float64
    ) / math.sqrt(dimension)
    x = torch.randn(support_count, dimension, generator=generator, dtype=torch.float64)
    noise = (
        torch.randn(support_count, 2, generator=generator, dtype=torch.float64)
        * noise_scale
    )
    if regime == "anisotropic":
        x *= torch.logspace(0, -3, dimension, dtype=torch.float64)
    if regime in ("replayed", "resampled"):
        x = x[:1].expand(support_count, -1).clone()
    y = x @ coefficient + noise
    if regime == "replayed":
        y = y[:1].expand(support_count, -1).clone()
    query = torch.randn(queries, dimension, generator=generator, dtype=torch.float64)
    target = query @ coefficient
    return coefficient, x, y, query, target


def regression(config, output):
    records = Records(Path(output) / "regression.jsonl")
    count = 0
    try:
        for dimension in config["dimensions"]:
            for support_count in config["support_counts"]:
                for regime in config["regimes"]:
                    for seed in range(config["tasks_per_cell"]):
                        _coefficient, x, y, query, target = regression_problem(
                            dimension,
                            support_count,
                            regime,
                            seed,
                            config["noise"],
                            config["queries"],
                            config.get("task_seed_offset", 50000),
                        )
                        reference = ridge(x, y, config["regularization"])
                        hessian, _, _ = normal_system(x, y, config["regularization"])
                        eigenvalues = torch.linalg.eigvalsh(x.T @ x).clamp_min(0)
                        effective_dimension = (
                            (eigenvalues / (eigenvalues + config["regularization"]))
                            .sum()
                            .item()
                        )
                        epistemic = config["noise"] ** 2 * (
                            query * torch.linalg.solve(hessian, query.T).T
                        ).sum(-1)
                        reference_loss = objective(
                            x, y, reference, config["regularization"]
                        ).item()
                        task_id = f"d{dimension}_n{support_count}_{regime}_s{seed}"
                        for method in config["solvers"]:
                            # Untimed warmup removes one-time dispatch from the tiny solve.
                            solve(x, y, config["regularization"], method)
                            times = []
                            timed_solve = partial(
                                solve, x, y, config["regularization"], method
                            )
                            for _ in range(3):
                                estimate, duration = elapsed(timed_solve)
                                times.append(duration)
                            prediction = query @ estimate
                            gap = (
                                objective(
                                    x, y, estimate, config["regularization"]
                                ).item()
                                - reference_loss
                            )
                            records.add(
                                status="measured",
                                family="regression",
                                task_id=task_id,
                                method=method,
                                dimension=dimension,
                                support_count=support_count,
                                regime=regime,
                                seed=seed,
                                objective_gap=gap,
                                query_mse=(prediction - target).square().mean().item(),
                                effective_dimension=effective_dimension,
                                query_epistemic_variance=epistemic.tolist(),
                                squared_error=(prediction - target)
                                .square()
                                .mean(-1)
                                .tolist(),
                                update_ms=sorted(times)[1],
                                timing_scope="CPU complete estimator including validation and normal-system construction",
                                target_definition="noiseless held-out linear function",
                            )
                            count += 1
    finally:
        records.close()
    return {"records": count}


class AdaptiveModel(torch.nn.Module):
    def __init__(self, learned_features):
        super().__init__()
        self.projection = torch.nn.Linear(8, 16, bias=False)
        self.projection.weight.requires_grad_(learned_features)
        self.readout = torch.nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            self.readout.weight.copy_(torch.eye(4))

    def forward(self, support, values, query, method, regularization):
        support_features = self.projection(support)
        query_features = self.projection(query)
        estimate = solve(support_features, values, regularization, method)
        return self.readout(query_features @ estimate)


def episode(generator, batch, support_count, queries, noise, shift=False):
    coefficient = torch.randn(batch, 8, 4, generator=generator) / math.sqrt(8)
    support = torch.randn(batch, support_count, 8, generator=generator)
    query = torch.randn(batch, queries, 8, generator=generator)
    if shift:
        scale = torch.logspace(0, -2, 8)
        support = support * scale
    values = support @ coefficient + noise * torch.randn(
        batch, support_count, 4, generator=generator
    )
    return support, values, query, query @ coefficient


def cotraining(config, output):
    records = Records(Path(output) / "cotraining.jsonl")
    training = Records(Path(output) / "training.jsonl")
    try:
        for learned_features in config["learned_features"]:
            for seed in config["source_seeds"]:
                for train_solver in config["train_solvers"]:
                    seed_all(seed)
                    generator = torch.Generator().manual_seed(100 + seed)
                    model = AdaptiveModel(learned_features)
                    optimizer = torch.optim.Adam(
                        [p for p in model.parameters() if p.requires_grad],
                        lr=config["learning_rate"],
                    )
                    for step in range(config["steps"]):
                        support, values, query, target = episode(
                            generator,
                            config["batch_size"],
                            config["support_count"],
                            config["queries"],
                            config["noise"],
                        )
                        optimizer.zero_grad(set_to_none=True)
                        prediction = model(
                            support,
                            values,
                            query,
                            train_solver,
                            config["regularization"],
                        )
                        loss = (prediction - target).square().mean()
                        if not torch.isfinite(loss):
                            raise FloatingPointError("Nonfinite outer loss")
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), 5.0, error_if_nonfinite=True
                        )
                        optimizer.step()
                        if step % 50 == 0 or step + 1 == config["steps"]:
                            training.add(
                                status="measured",
                                step=step + 1,
                                source_seed=seed,
                                train_solver=train_solver,
                                learned_features=learned_features,
                                loss=loss.item(),
                            )
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "config": config,
                            "train_solver": train_solver,
                            "seed": seed,
                        },
                        Path(output)
                        / f"model_{int(learned_features)}_{seed}_{train_solver}.pt",
                    )
                    model.eval()
                    with torch.no_grad():
                        validation_generator = torch.Generator().manual_seed(
                            900000 + seed
                        )
                        validation = episode(
                            validation_generator,
                            64,
                            config["support_count"],
                            config["queries"],
                            config["noise"],
                        )
                        scales = {}
                        for test_solver in config["test_solvers"]:
                            raw = model(
                                *validation[:3], test_solver, config["regularization"]
                            )
                            scales[test_solver] = (
                                (
                                    (raw * validation[3]).sum()
                                    / raw.square().sum().clamp_min(1e-12)
                                )
                                .clamp(0, 10)
                                .item()
                            )
                        write_json(
                            Path(output)
                            / f"calibration_{int(learned_features)}_{seed}_{train_solver}.json",
                            scales,
                        )
                        for shifted in (False, True):
                            for task in range(config["evaluation_tasks"]):
                                # Identical evaluation tasks for every source model and solver.
                                test_generator = torch.Generator().manual_seed(
                                    config.get("evaluation_seed_offset", 1000000) + task
                                )
                                support, values, query, target = episode(
                                    test_generator,
                                    1,
                                    config["support_count"],
                                    config["queries"],
                                    config["noise"],
                                    shifted,
                                )
                                for test_solver in config["test_solvers"]:
                                    prediction = model(
                                        support,
                                        values,
                                        query,
                                        test_solver,
                                        config["regularization"],
                                    )
                                    records.add(
                                        status="measured",
                                        family="cotraining",
                                        task_id=f"task{task}_shift{int(shifted)}",
                                        source_seed=seed,
                                        learned_features=learned_features,
                                        train_solver=train_solver,
                                        method=test_solver,
                                        shifted=shifted,
                                        query_mse=(prediction - target)
                                        .square()
                                        .mean()
                                        .item(),
                                        source_calibrated_query_mse=(
                                            scales[test_solver] * prediction - target
                                        )
                                        .square()
                                        .mean()
                                        .item(),
                                        source_scale=scales[test_solver],
                                    )
    finally:
        records.close()
        training.close()
    return {
        "source_models": len(config["learned_features"])
        * len(config["source_seeds"])
        * len(config["train_solvers"])
    }
