"""Specific regression checks required by the estimator and outer-gradient study."""

import torch
from common import write_json
from solvers import (
    conjugate_gradient,
    gradient,
    normal_system,
    objective,
    recursive,
    ridge,
)


def run(output):
    generator = torch.Generator().manual_seed(20261128)
    checks = []
    for batched in (False, True):
        for weighted in (False, True):
            shape = (3, 17, 7) if batched else (17, 7)
            x = torch.randn(shape, generator=generator, dtype=torch.float64)
            y = torch.randn(*shape[:-1], 4, generator=generator, dtype=torch.float64)
            prior = torch.randn(
                *shape[:-2], 7, 4, generator=generator, dtype=torch.float64
            )
            weights = (
                torch.rand(shape[:-1], generator=generator, dtype=torch.float64)
                if weighted
                else None
            )
            if weighted:
                weights[..., 0] = 0
            exact = ridge(x, y, 0.3, prior, weights)
            rls, covariance = recursive(x, y, 0.3, prior, weights)
            cg, residual = conjugate_gradient(x, y, 0.3, 14, prior, weights)
            assert (residual < 1e-8).all()
            hessian, rhs, _ = normal_system(x, y, 0.3, prior, weights)
            independent = torch.linalg.solve(hessian, rhs)
            for name, estimate in [
                ("rls", rls),
                ("cg", cg),
                ("direct_solve", independent),
            ]:
                torch.testing.assert_close(estimate, exact, atol=2e-9, rtol=2e-9)
                checks.append(
                    {
                        "name": name,
                        "batched": batched,
                        "weighted": weighted,
                        "max_error": (estimate - exact).abs().max().item(),
                    }
                )
            torch.testing.assert_close(
                covariance, torch.linalg.inv(hessian), atol=2e-9, rtol=2e-9
            )
            perm = torch.randperm(x.shape[-2], generator=generator)
            permuted, _ = recursive(
                x[..., perm, :],
                y[..., perm, :],
                0.3,
                prior,
                weights[..., perm] if weights is not None else None,
            )
            torch.testing.assert_close(permuted, exact, atol=2e-9, rtol=2e-9)
            initial = objective(x, y, prior, 0.3, prior, weights)
            improved = objective(
                x, y, gradient(x, y, 0.3, 4, prior, weights), 0.3, prior, weights
            )
            assert (improved <= initial + 1e-10).all()
    for kind in ("rank_deficient", "zero", "repeated", "anisotropic"):
        x = torch.randn(12, 6, generator=generator, dtype=torch.float64)
        if kind == "rank_deficient":
            x[:, 3:] = x[:, :3]
        if kind == "zero":
            x.zero_()
        if kind == "repeated":
            x = x[:1].expand(12, -1).clone()
        if kind == "anisotropic":
            x[:, -1] *= 1e-6
        y = torch.randn(12, 9, generator=generator, dtype=torch.float64)
        exact = ridge(x, y, 0.5)
        estimate, covariance = recursive(x, y, 0.5)
        torch.testing.assert_close(estimate, exact, atol=2e-9, rtol=2e-9)
        assert torch.linalg.eigvalsh(covariance).min() > 0
        checks.append(
            {"name": kind, "max_error": (estimate - exact).abs().max().item()}
        )
    x = torch.randn(8, 3, generator=generator, dtype=torch.float64, requires_grad=True)
    y = torch.randn(8, 2, generator=generator, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b: ridge(a, b, 0.7), (x, y), eps=1e-6, atol=1e-5
    )
    assert torch.autograd.gradcheck(
        lambda a, b: gradient(a, b, 0.7, 4), (x, y), eps=1e-6, atol=1e-5
    )
    for invalid_x, coefficient in [(x.detach(), 0), (x.detach() * float("nan"), 0.7)]:
        try:
            ridge(invalid_x, y.detach(), coefficient)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid input was silently accepted")
    fp32 = ridge(x.detach().float(), y.detach().float(), 0.7).double()
    reference = ridge(x.detach(), y.detach(), 0.7)
    torch.testing.assert_close(fp32, reference, atol=2e-5, rtol=2e-5)
    count = x.shape[0]
    normalized_ridge = ridge(
        x.detach() / count**0.5, y.detach() / count**0.5, 0.7 / count
    )
    torch.testing.assert_close(normalized_ridge, reference, atol=2e-9, rtol=2e-9)
    normalized_gd = gradient(
        x.detach() / count**0.5, y.detach() / count**0.5, 0.7 / count, 4
    )
    torch.testing.assert_close(
        normalized_gd, gradient(x.detach(), y.detach(), 0.7, 4), atol=2e-9, rtol=2e-9
    )
    result = {
        "status": "passed",
        "checks": checks,
        "gradient_checks": ["ridge_features_and_targets", "gd_features_and_targets"],
        "normalization_checks": [
            "ridge_sum_mean_equivalence",
            "gd_sum_mean_equivalence",
        ],
        "fp32_max_error": (fp32 - reference).abs().max().item(),
    }
    write_json(output, result)
    return result
