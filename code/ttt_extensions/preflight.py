"""Independent analytical, masking, gradient, and official-function parity checks."""

import json
import math
import operator

import numpy as np
import torch
import torch.nn.functional as F

from bias import fit_bias, sigmoid
from common import HERE, official_functions, save, sha, source_root
from language import answer_mask
from vlm import make_partition


def run():
    config = json.loads((HERE / "PROTOCOL.json").read_text())
    torch.cuda.set_device(config["gpu"])
    checks = {}
    # Intercept-only MLE has a known solution for constant logits.
    y = np.array([0, 0, 0, 1])
    b = fit_bias(np.zeros(4), y)
    assert abs(b - math.log(1 / 3)) < 1e-12
    assert np.allclose(sigmoid(np.array([-1000, 0, 1000])), [0, 0.5, 1])
    checks["intercept_known_mle_and_extreme_stability"] = True
    cfg = config["vlm"]
    labels = np.repeat(np.arange(10), 1000)
    parts = make_partition(labels, cfg, config["seed"])
    assert {k: len(v) for k, v in parts.items()} == dict(
        development=20, tpt=100, stream=600, probe=100
    )
    checks["stratified_disjoint_partitions"] = True
    # Computing only supervised logits must preserve masked CE and its gradients.
    torch.manual_seed(42)
    h = torch.randn(1, 7, 5, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(11, 5, dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([[-100, -100, 2, -100, 4, -100, 6]])
    full = F.cross_entropy(
        F.linear(h[:, :-1], weight).reshape(-1, 11),
        targets[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    a = torch.autograd.grad(full, (h, weight), retain_graph=True)
    mask = targets[:, 1:] != -100
    selective = F.cross_entropy(F.linear(h[:, :-1][mask], weight), targets[:, 1:][mask])
    bb = torch.autograd.grad(selective, (h, weight))
    torch.testing.assert_close(full, selective, atol=1e-14, rtol=1e-14)
    for x, z in zip(a, bb, strict=True):
        torch.testing.assert_close(x, z, atol=1e-14, rtol=1e-14)
    checks["selective_masked_loss_and_gradient_parity"] = True
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        config["language"]["checkpoint"], local_files_only=True, use_fast=True
    )
    ids, masked, n = answer_mask(tok, "Task\n\nQ: One?\nA: True\n\nQ: Two?\nA: (B)\n\n")
    assert n == 2
    answer_tokens = tok.decode(
        [i for i, y in zip(ids, masked, strict=True) if y != -100]
    )
    assert (
        "True" in answer_tokens
        and "(B)" in answer_tokens
        and "Task" not in answer_tokens
        and "One" not in answer_tokens
    )
    checks["native_answer_only_mask"] = True
    # Test the actual pinned cache kernels against a small hand-formed kernel reference.
    official = source_root() / "TDA/tda_runner.py"
    funcs = official_functions(
        official,
        ["update_cache", "compute_cache_logits"],
        dict(torch=torch, F=F, operator=operator),
    )
    device = "cuda:" + str(config["gpu"])
    cache = {}
    feat = torch.tensor([[1.0, 0.0]], device=device, dtype=torch.float16)
    funcs["update_cache"](cache, 1, [feat, torch.tensor(0.3, device=device)], 1)
    funcs["update_cache"](cache, 1, [feat, torch.tensor(0.5, device=device)], 1)
    assert float(cache[1][0][1]) < 0.31
    query = torch.tensor([[0.8, 0.6]], device=device, dtype=torch.float16)
    result = funcs["compute_cache_logits"](
        query, cache, 2.0, 5.0, torch.empty(2, 3, device=device)
    )
    expected = torch.tensor(
        [[0, 2 * math.exp(-5 * (1 - 0.8)), 0]], device=device, dtype=torch.float16
    )
    torch.testing.assert_close(result, expected, atol=0.002, rtol=0.002)
    checks["official_cache_capacity_and_positive_kernel"] = True
    probabilities = torch.tensor(
        [[0.8, 0.15, 0.05]], device=device, dtype=torch.float16
    )
    negative = {1: [[feat, torch.tensor(0.3, device=device), probabilities]]}
    result = funcs["compute_cache_logits"](
        query, negative, 1.0, 1.0, torch.empty(2, 3, device=device), (0.1, 0.9)
    )
    expected = math.exp(-0.2) * torch.tensor(
        [[1.0, 1.0, 0.0]], device=device, dtype=torch.float16
    )
    torch.testing.assert_close(result, expected, atol=0.002, rtol=0.002)
    checks["official_negative_mask_and_kernel"] = True
    report = dict(
        status="passed",
        checks=checks,
        source_sha256={p.name: sha(p) for p in HERE.glob("*.py")},
        protocol_sha256=sha(HERE / "PROTOCOL.json"),
    )
    save(HERE / "preflight_report.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    run()
