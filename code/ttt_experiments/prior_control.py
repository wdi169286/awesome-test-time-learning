"""Separate early stopping from prior and observation-correlation assumptions."""

from pathlib import Path

from common import Records
from controlled import regression_problem
from solvers import gradient, ridge


def run(config, output):
    records = Records(Path(output) / "prior.jsonl")
    try:
        for seed_offset in config["seed_offsets"]:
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
                                seed_offset,
                            )
                            matched_lambda = dimension * config["noise"] ** 2
                            estimates = {
                                "fixed_ridge": ridge(
                                    x, y, config["fixed_regularization"]
                                ),
                                "fixed_gd16": gradient(
                                    x, y, config["fixed_regularization"], 16
                                ),
                                "matched_prior_ridge": ridge(x, y, matched_lambda),
                            }
                            if regime == "replayed":
                                estimates["correlation_matched_ridge"] = ridge(
                                    x[:1], y[:1], matched_lambda
                                )
                            for method, estimate in estimates.items():
                                records.add(
                                    status="measured",
                                    family="prior",
                                    task_id=f"o{seed_offset}_d{dimension}_n{support_count}_{regime}_s{seed}",
                                    seed_offset=seed_offset,
                                    seed=seed,
                                    dimension=dimension,
                                    support_count=support_count,
                                    regime=regime,
                                    method=method,
                                    query_mse=(query @ estimate - target)
                                    .square()
                                    .mean()
                                    .item(),
                                    regularization=matched_lambda
                                    if method
                                    in (
                                        "matched_prior_ridge",
                                        "correlation_matched_ridge",
                                    )
                                    else config["fixed_regularization"],
                                    coefficient_prior_variance=1 / dimension,
                                    observation_noise_variance=config["noise"] ** 2,
                                    repeated_observation_model="perfectly correlated copies"
                                    if regime == "replayed"
                                    else "independent noise",
                                )
    finally:
        records.close()
    return {
        "seed_offsets": config["seed_offsets"],
        "prior": "known Gaussian generative prior; no query-label tuning",
    }
