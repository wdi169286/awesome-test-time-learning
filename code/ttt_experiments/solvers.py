"""Quadratic estimators sharing the manuscript's summed-loss convention."""

import torch


def normal_system(x, y, regularization, prior=None, weights=None):
    if regularization <= 0:
        raise ValueError("regularization must be positive")
    if x.ndim < 2 or y.ndim != x.ndim:
        raise ValueError("x and y must have matching batch dimensions")
    if x.shape[:-1] != y.shape[:-1]:
        raise ValueError("x and y must contain the same observations")
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("Inputs must be finite")
    if prior is None:
        prior = x.new_zeros(*x.shape[:-2], x.shape[-1], y.shape[-1])
    if prior.shape != (*x.shape[:-2], x.shape[-1], y.shape[-1]):
        raise ValueError("Prior dimensions differ from the estimator")
    if weights is None:
        weights = x.new_ones(x.shape[:-1])
    if weights.shape != x.shape[:-1] or (weights < 0).any():
        raise ValueError("Observation weights must be nonnegative and match x")
    if not torch.isfinite(weights).all() or not torch.isfinite(prior).all():
        raise ValueError("Weights and prior must be finite")
    xt = x.transpose(-1, -2)
    weighted_x = x * weights.unsqueeze(-1)
    hessian = xt @ weighted_x
    identity = torch.eye(x.shape[-1], device=x.device, dtype=x.dtype)
    hessian = hessian + regularization * identity
    rhs = xt @ (y * weights.unsqueeze(-1)) + regularization * prior
    return hessian, rhs, prior


def objective(x, y, estimate, regularization, prior=None, weights=None):
    if prior is None:
        prior = torch.zeros_like(estimate)
    if weights is None:
        weights = x.new_ones(x.shape[:-1])
    errors = (x @ estimate - y).square().sum(-1)
    return 0.5 * (errors * weights).sum(-1) + 0.5 * regularization * (
        estimate - prior
    ).square().sum(dim=(-2, -1))


def ridge(x, y, regularization, prior=None, weights=None):
    hessian, rhs, _ = normal_system(x, y, regularization, prior, weights)
    factor = torch.linalg.cholesky(hessian)
    return torch.cholesky_solve(rhs, factor)


def gradient(x, y, regularization, steps, prior=None, weights=None):
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    hessian, rhs, estimate = normal_system(x, y, regularization, prior, weights)
    # A conservative stable step is computed per independent task.
    step_size = torch.linalg.eigvalsh(hessian).amax(-1).reciprocal()
    estimate = estimate.clone()
    for _ in range(steps):
        estimate = estimate - step_size[..., None, None] * (hessian @ estimate - rhs)
    return estimate


def conjugate_gradient(
    x, y, regularization, steps, prior=None, weights=None, tolerance=1e-10
):
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    hessian, rhs, estimate = normal_system(x, y, regularization, prior, weights)
    estimate = estimate.clone()
    residual = rhs - hessian @ estimate
    direction = residual.clone()
    squared = residual.square().sum(-2, keepdim=True)
    initial_squared = squared.clone()
    tiny = torch.finfo(x.dtype).tiny
    for _ in range(steps):
        active = squared > tolerance**2 * initial_squared.clamp_min(tiny)
        product = hessian @ direction
        denominator = (direction * product).sum(-2, keepdim=True)
        alpha = torch.where(
            active, squared / denominator.clamp_min(tiny), torch.zeros_like(squared)
        )
        estimate = estimate + alpha * direction
        residual = residual - alpha * product
        next_squared = residual.square().sum(-2, keepdim=True)
        beta = torch.where(
            active, next_squared / squared.clamp_min(tiny), torch.zeros_like(squared)
        )
        direction = residual + beta * direction
        squared = next_squared
    relative = (
        residual.square().sum(dim=(-2, -1))
        / initial_squared.sum(dim=(-2, -1)).clamp_min(tiny)
    ).sqrt()
    return estimate, relative


def recursive(x, y, regularization, prior=None, weights=None):
    _, _, estimate = normal_system(x, y, regularization, prior, weights)
    estimate = estimate.clone()
    precision_inverse = torch.eye(x.shape[-1], device=x.device, dtype=x.dtype)
    precision_inverse = (
        precision_inverse.expand(*x.shape[:-2], x.shape[-1], x.shape[-1]).clone()
        / regularization
    )
    if weights is None:
        weights = x.new_ones(x.shape[:-1])
    for index in range(x.shape[-2]):
        scale = weights[..., index].sqrt().unsqueeze(-1)
        feature = x[..., index, :] * scale
        target = y[..., index, :] * scale
        projected = (precision_inverse @ feature.unsqueeze(-1)).squeeze(-1)
        denominator = 1 + (feature * projected).sum(-1, keepdim=True)
        gain = projected / denominator
        error = target - (feature.unsqueeze(-2) @ estimate).squeeze(-2)
        estimate = estimate + gain.unsqueeze(-1) * error.unsqueeze(-2)
        precision_inverse = precision_inverse - gain.unsqueeze(
            -1
        ) * projected.unsqueeze(-2)
        precision_inverse = (
            precision_inverse + precision_inverse.transpose(-1, -2)
        ) * 0.5
    return estimate, precision_inverse


def solve(x, y, regularization, name, prior=None, weights=None):
    if name == "ridge":
        return ridge(x, y, regularization, prior, weights)
    if name == "rls":
        return recursive(x, y, regularization, prior, weights)[0]
    if name.startswith("gd"):
        return gradient(x, y, regularization, int(name[2:]), prior, weights)
    if name.startswith("cg"):
        return conjugate_gradient(x, y, regularization, int(name[2:]), prior, weights)[
            0
        ]
    raise ValueError("Unknown solver " + name)
