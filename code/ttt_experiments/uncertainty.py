"""Latent-function coverage under independent noise, copied noise, and task drift."""

import math
from pathlib import Path

import torch
from common import Records
from solvers import ridge


def run(config, output):
    records = Records(Path(output) / "uncertainty.jsonl")
    try:
        for dimension in config["dimensions"]:
            for count in config["support_counts"]:
                for regime in (
                    "independent_inputs",
                    "independent_repeats",
                    "copied_repeats",
                ):
                    for seed in range(config["tasks"]):
                        generator = torch.Generator().manual_seed(9100000 + seed)
                        coefficient = torch.randn(
                            dimension, 1, generator=generator, dtype=torch.float64
                        ) / math.sqrt(dimension)
                        x = torch.randn(
                            count, dimension, generator=generator, dtype=torch.float64
                        )
                        noise = config["noise"] * torch.randn(
                            count, 1, generator=generator, dtype=torch.float64
                        )
                        if regime != "independent_inputs":
                            x = x[:1].expand(count, -1).clone()
                        values = x @ coefficient + noise
                        if regime == "copied_repeats":
                            values = values[:1].expand(count, -1).clone()
                        query = torch.cat(
                            [
                                x[:1],
                                torch.randn(
                                    31,
                                    dimension,
                                    generator=generator,
                                    dtype=torch.float64,
                                ),
                            ]
                        )
                        regularization = dimension * config["noise"] ** 2
                        estimate = ridge(x, values, regularization)
                        hessian = x.T @ x + regularization * torch.eye(
                            dimension, dtype=torch.float64
                        )
                        covariance = config["noise"] ** 2 * torch.linalg.inv(hessian)
                        unique_x = x[:1] if regime == "copied_repeats" else x
                        unique_y = values[:1] if regime == "copied_repeats" else values
                        corrected = ridge(unique_x, unique_y, regularization)
                        corrected_covariance = config["noise"] ** 2 * torch.linalg.inv(
                            unique_x.T @ unique_x
                            + regularization * torch.eye(dimension, dtype=torch.float64)
                        )
                        methods = [
                            ("independence_model", estimate, covariance),
                            (
                                "corrected_variance_shared_mean",
                                estimate,
                                corrected_covariance,
                            ),
                            ("correlation_model", corrected, corrected_covariance),
                        ]
                        for shifted in (False, True):
                            target = query @ (-coefficient if shifted else coefficient)
                            for method, mean, belief_covariance in methods:
                                prediction = query @ mean
                                variance = (
                                    (query * (query @ belief_covariance))
                                    .sum(-1)
                                    .clamp_min(1e-15)
                                )
                                errors = (prediction - target).squeeze(-1)
                                for label, indices in [
                                    ("at_written_input", slice(0, 1)),
                                    ("fresh_queries", slice(1, None)),
                                ]:
                                    error = errors[indices]
                                    v = variance[indices]
                                    records.add(
                                        status="measured",
                                        family="uncertainty",
                                        task_id=f"d{dimension}_n{count}_{regime}_s{seed}",
                                        dimension=dimension,
                                        support_count=count,
                                        regime=regime,
                                        seed=seed,
                                        shifted=shifted,
                                        method=method,
                                        query_group=label,
                                        latent_interval_coverage=(
                                            (
                                                error.abs()
                                                <= 1.959963984540054 * v.sqrt()
                                            )
                                            .double()
                                            .mean()
                                            .item()
                                        ),
                                        interval_width=(
                                            2 * 1.959963984540054 * v.sqrt()
                                        )
                                        .mean()
                                        .item(),
                                        query_mse=error.square().mean().item(),
                                        latent_gaussian_nll=(
                                            0.5
                                            * (
                                                torch.log(2 * math.pi * v)
                                                + error.square() / v
                                            )
                                        )
                                        .mean()
                                        .item(),
                                        variance=v.tolist(),
                                        squared_error=error.square().tolist(),
                                        mean_shared_with_independence_model=method
                                        != "correlation_model",
                                    )
    finally:
        records.close()
    return {
        "latent_function_interval": 0.95,
        "observation_noise_added_to_query_variance": False,
    }
