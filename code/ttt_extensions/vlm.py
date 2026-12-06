"""Pinned TPT modules and TDA functions, with explicitly new controlled interventions."""

import json
import math
import operator
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image, ImageEnhance
from torchvision.datasets import CIFAR10

from common import Jsonl, official_functions, save, seed, sha, source_root, timed


def condition_image(image, condition, identity):
    if condition == "clean":
        return image.copy()
    if condition == "brightness_0.4":
        return ImageEnhance.Brightness(image).enhance(0.4)
    assert condition == "gaussian_noise_0.12"
    rng = np.random.default_rng(8100000 + int(identity))
    a = np.asarray(image).astype(np.float32) / 255
    return Image.fromarray(
        (np.clip(a + rng.normal(0, 0.12, a.shape), 0, 1) * 255).round().astype(np.uint8)
    )


def make_partition(labels, cfg, seed_value, excluded=None):
    parts = {name: [] for name in ["development", "tpt", "stream", "probe"]}
    counts = [
        cfg["development_per_class"],
        cfg["tpt_evaluation_per_class"],
        cfg["stream_per_class"],
        cfg["probe_per_class"],
    ]
    for c in range(10):
        eligible = np.setdiff1d(
            np.flatnonzero(np.asarray(labels) == c), list(excluded or [])
        )
        assert len(eligible) >= sum(counts)
        order = np.random.default_rng(seed_value + c).permutation(eligible)
        offset = 0
        for name, n in zip(parts, counts, strict=True):
            parts[name] += order[offset : offset + n].tolist()
            offset += n
    sets = [set(v) for v in parts.values()]
    assert all(not a & b for i, a in enumerate(sets) for b in sets[i + 1 :])
    return parts


def run(config, out):
    cfg = config["vlm"]
    seed(config["seed"])
    device = "cuda:" + str(config["gpu"])
    torch.cuda.set_device(config["gpu"])
    tpt_root = source_root() / "TPT"
    sys.path.insert(0, str(tpt_root))
    from clip.custom_clip import ClipTestTimeTuning
    from torchvision.transforms import InterpolationMode

    namespace = dict(
        torch=torch, np=np, transforms=transforms, BICUBIC=InterpolationMode.BICUBIC
    )
    aug = official_functions(
        tpt_root / "data/datautils.py",
        ["get_preaugment", "augmix", "AugMixAugmenter"],
        namespace,
    )
    funcs = official_functions(
        tpt_root / "tpt_classification.py",
        ["select_confident_samples", "avg_entropy", "test_time_tuning"],
        dict(torch=torch, np=np),
    )
    classes = [
        "airplane",
        "automobile",
        "bird",
        "cat",
        "deer",
        "dog",
        "frog",
        "horse",
        "ship",
        "truck",
    ]
    # Loading from the already verified local file avoids another checkpoint download.
    model = ClipTestTimeTuning(
        device, classes, None, arch=cfg["checkpoint"], n_ctx=4, ctx_init="a_photo_of_a"
    ).eval()
    model.requires_grad_(False)
    model.prompt_learner.ctx.requires_grad_(True)
    assert [n for n, p in model.named_parameters() if p.requires_grad] == [
        "prompt_learner.ctx"
    ]
    frozen_versions = {
        n: p._version for n, p in model.named_parameters() if not p.requires_grad
    }
    runtime = json.loads((Path(__file__).parent / "runtime.json").read_text())
    data = CIFAR10(
        runtime.get("data_root", str(out.parent / "data")), train=False, download=True
    )
    excluded = set()
    if cfg.get("exclude_partition"):
        previous = json.loads(Path(cfg["exclude_partition"]).read_text())
        excluded = {identity for cohort in previous.values() for identity in cohort}
    parts = make_partition(data.targets, cfg, config["seed"], excluded=excluded)
    assert not excluded.intersection(parts["tpt"])
    save(out / "image_partition.json", parts)
    base = transforms.Compose(
        [
            transforms.Resize(224, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
        ]
    )
    normalize = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                (0.48145466, 0.4578275, 0.40821073),
                (0.26862954, 0.26130258, 0.27577711),
            ),
        ]
    )
    augmenter = aug["AugMixAugmenter"](
        base, normalize, n_views=cfg["tpt"]["views"] - 1, augmix=False
    )

    class FeatureReader(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, features):
            return (
                self.inner.logit_scale.exp()
                * features
                @ self.inner.get_text_features().t()
            )

    reader = FeatureReader(model)
    records = Jsonl(out / "tpt.jsonl")
    parity = {}
    feature_bank = {}
    base_scores = {}
    with torch.no_grad(), torch.cuda.amp.autocast():
        initial_text = model.get_text_features().detach().clone()

    def encode(image, views):
        tensors = torch.stack(
            augmenter(image) if views else [normalize(base(image))]
        ).to(device)
        with torch.no_grad(), torch.cuda.amp.autocast():
            z = model.image_encoder(tensors.type(model.dtype))
            z = F.normalize(z, dim=-1)
        return tensors, z.detach()

    # A zero-update forward and a one-step gradient/update parity test precede evaluation.
    tensors, z = encode(data[parts["development"][0]][0], True)
    with torch.no_grad(), torch.cuda.amp.autocast():
        uncached = model(tensors)
        cached = reader(z)
    torch.testing.assert_close(cached, uncached, atol=0.02, rtol=0.002)
    parity["cached_uncached_max_logit_difference"] = float(
        (cached - uncached).abs().max()
    )
    initial_ctx = model.prompt_learner.ctx.detach().clone()
    args = SimpleNamespace(cocoop=False, tta_steps=1, selection_p=0.1)

    def one_step(use_cache):
        with torch.no_grad():
            model.reset()
        optimizer = torch.optim.AdamW([model.prompt_learner.ctx], lr=0.005)
        scaler = torch.cuda.amp.GradScaler(init_scale=1000)
        funcs["test_time_tuning"](
            reader if use_cache else model,
            z if use_cache else tensors,
            optimizer,
            scaler,
            args,
        )
        return model.prompt_learner.ctx.detach().clone()

    ref = one_step(False)
    fast = one_step(True)
    torch.testing.assert_close(fast, ref, atol=2e-4, rtol=0.002)
    assert not torch.equal(fast, initial_ctx), "Prompt did not update"
    parity["one_step_prompt_max_difference"] = float((fast - ref).abs().max())
    with torch.no_grad():
        model.reset()
    with torch.no_grad(), torch.cuda.amp.autocast():
        reset = reader(z)
    torch.testing.assert_close(reset, cached, atol=0, rtol=0)
    parity["reset_exact"] = True
    save(out / "vlm_parity.json", parity)
    for condition in cfg["conditions"]:
        for identity in parts["tpt"]:
            seed(config["seed"] + identity)
            image = condition_image(data[identity][0], condition, identity)
            (tensors, z), extract_ms = timed(lambda image=image: encode(image, True))
            with torch.no_grad():
                model.reset()
            optimizer = torch.optim.AdamW(
                [model.prompt_learner.ctx], lr=cfg["tpt"]["learning_rate"]
            )
            scaler = torch.cuda.amp.GradScaler(init_scale=1000)
            with torch.no_grad(), torch.cuda.amp.autocast():
                scores = reader(z)
            _, selected = funcs["select_confident_samples"](
                scores, cfg["tpt"]["selection_p"]
            )
            assert len(selected) > 0
            target = int(data.targets[identity])

            def log(
                method,
                step,
                prob,
                objective,
                update_ms=0,
                identity=identity,
                condition=condition,
                target=target,
                selected=selected,
                extract_ms=extract_ms,
            ):
                probs = prob.detach().double().cpu().numpy()
                assert np.isfinite(probs).all() and np.isclose(
                    probs.sum(), 1, atol=1e-5
                )
                records.add(
                    image_id=identity,
                    condition=condition,
                    target=target,
                    method=method,
                    steps=step,
                    prediction=int(probs.argmax()),
                    probabilities=probs.tolist(),
                    nll=float(-np.log(max(probs[target], 1e-300))),
                    objective=float(objective),
                    selected_views=selected.tolist(),
                    extract_ms=extract_ms,
                    update_ms=update_ms,
                )

            with torch.no_grad():
                objective = funcs["avg_entropy"](scores[selected])
                log("frozen_single", 0, scores[0].double().softmax(-1), objective)
                log(
                    "frozen_all_views",
                    0,
                    scores.double().softmax(-1).mean(0),
                    objective,
                )
                log(
                    "frozen_selected_views",
                    0,
                    scores[selected].double().softmax(-1).mean(0),
                    objective,
                )
            cumulative = 0
            for step in range(1, max(cfg["tpt"]["steps"]) + 1):

                def update(z=z, selected=selected, optimizer=optimizer, scaler=scaler):
                    with torch.cuda.amp.autocast():
                        loss = funcs["avg_entropy"](reader(z)[selected])
                    assert torch.isfinite(loss)
                    optimizer.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    assert torch.isfinite(model.prompt_learner.ctx.grad).all()
                    scaler.step(optimizer)
                    scaler.update()
                    return float(loss.detach())

                _, ms = timed(update)
                cumulative += ms
                if step in cfg["tpt"]["steps"]:
                    with torch.no_grad(), torch.cuda.amp.autocast():
                        updated = reader(z)
                    log(
                        "tpt",
                        step,
                        updated[0].double().softmax(-1),
                        funcs["avg_entropy"](updated[selected]),
                        cumulative,
                    )
            if records.count % 250 == 0:
                print("TPT records", records.count, flush=True)
    records.close()
    if not cfg["tda"].get("enabled", True):
        save(
            out / "vlm_model.json",
            dict(
                checkpoint=cfg["checkpoint"],
                sha256=sha(cfg["checkpoint"]),
                backbone="ViT-B/32",
                views=cfg["tpt"]["views"],
                selected_views=int(cfg["tpt"]["views"] * cfg["tpt"]["selection_p"]),
                excluded_prior_image_ids=sorted(excluded),
                scope="Fresh-cohort official-view-budget TPT transfer; no TDA repetition",
            ),
        )
        return dict(tpt_records=records.count, tda_records=0, tda_probe_records=0)
    # Stream and probe features are computed once and reused under history interventions.
    with torch.no_grad():
        model.reset()
    for condition in cfg["conditions"]:
        ids = parts["stream"] + parts["probe"]
        vectors = []
        for offset in range(0, len(ids), 32):
            images = torch.stack(
                [
                    normalize(base(condition_image(data[i][0], condition, i)))
                    for i in ids[offset : offset + 32]
                ]
            ).to(device)
            with torch.no_grad(), torch.cuda.amp.autocast():
                values = F.normalize(
                    model.image_encoder(images.type(model.dtype)), dim=-1
                )
            vectors.append(values.detach().cpu())
        feature_bank[condition] = torch.cat(vectors)
        base_scores[condition] = (
            100.0
            * feature_bank[condition].float()
            @ initial_text.detach().float().cpu().t()
        )
    torch.save(
        dict(
            ids=parts["stream"] + parts["probe"],
            features=feature_bank,
            base_scores=base_scores,
            classes=classes,
        ),
        out / "stream_features.pt",
    )
    assert frozen_versions == {
        n: p._version for n, p in model.named_parameters() if not p.requires_grad
    }
    counts = run_tda(config, out, parts, data.targets, feature_bank, initial_text)
    save(
        out / "vlm_model.json",
        dict(
            checkpoint=cfg["checkpoint"],
            sha256=sha(cfg["checkpoint"]),
            backbone="ViT-B/32",
            precision="FP32 parameters, AMP computations",
            official_source_root=str(source_root()),
            feature_extraction_shared=True,
        ),
    )
    return dict(tpt_records=records.count, **counts)


def run_tda(config, out, parts, labels, bank, text):
    cfg = config["vlm"]["tda"]
    device = text.device
    root = source_root() / "TDA"
    funcs = official_functions(
        root / "tda_runner.py",
        ["update_cache", "compute_cache_logits"],
        dict(torch=torch, F=F, operator=operator),
    )
    u = official_functions(root / "utils.py", ["get_entropy"], dict(math=math))
    import yaml

    params = yaml.safe_load((root / "configs/imagenet.yaml").read_text())
    save(out / "tda_transferred_config.json", params)
    weights = text.detach().t().half()
    ids = parts["stream"] + parts["probe"]
    position = {v: i for i, v in enumerate(ids)}
    bank = {c: v.to(device).half() for c, v in bank.items()}
    records = Jsonl(out / "tda.jsonl")
    probe = Jsonl(out / "tda_probes.jsonl")

    def output(z, pos, neg):
        logits = 100.0 * z @ weights
        if pos:
            logits = logits + funcs["compute_cache_logits"](
                z, pos, params["positive"]["alpha"], params["positive"]["beta"], weights
            )
        if neg:
            n = params["negative"]
            m = n["mask_threshold"]
            logits = logits - funcs["compute_cache_logits"](
                z, neg, n["alpha"], n["beta"], weights, (m["lower"], m["upper"])
            )
        return logits

    def write(z, pos, neg):
        logits = 100.0 * z @ weights
        p = logits.softmax(-1)
        loss = -(p * logits.log_softmax(-1)).sum(-1)
        predicted = int(logits.argmax(-1))
        funcs["update_cache"](
            pos,
            predicted,
            [z.detach().clone(), loss.detach().clone()],
            params["positive"]["shot_capacity"],
        )
        n = params["negative"]
        entropy = u["get_entropy"](loss, weights)
        if n["entropy_threshold"]["lower"] < entropy < n["entropy_threshold"]["upper"]:
            funcs["update_cache"](
                neg,
                predicted,
                [z.detach().clone(), loss.detach().clone(), p.detach().clone()],
                n["shot_capacity"],
                True,
            )

    # Deterministic cache capacity/replacement checks against transparent hand examples.
    test = {}
    z = torch.zeros(1, text.shape[1], device=device, dtype=torch.float16)
    for loss in [3.0, 1.0, 2.0, 0.5]:
        funcs["update_cache"](test, 0, [z, torch.tensor(loss, device=device)], 2)
    assert [float(item[1]) for item in test[0]] == [0.5, 1.0]
    # Empty caches recover base; a query never mutates the cache.
    assert torch.equal(output(z, {}, {}), 100.0 * z @ weights)
    for scenario, conditions in cfg["scenarios"].items():
        for stream_seed in cfg["stream_seeds"]:
            order = (
                np.random.default_rng(stream_seed).permutation(parts["stream"]).tolist()
            )
            for mode in cfg["cache_modes"]:
                for schedule in cfg["prediction_schedules"]:
                    pos, neg = {}, {}
                    for block, condition in enumerate(conditions):
                        if mode == "reset_each_block":
                            pos, neg = {}, {}
                        block_ids = order[block * 200 : (block + 1) * 200]
                        assert not set(block_ids) & set(parts["probe"])
                        for identity in block_ids:
                            z = bank[condition][
                                position[identity] : position[identity] + 1
                            ]
                            if schedule == "official_write_then_predict":
                                write(z, pos, neg)
                            logits, query_ms = timed(
                                lambda z=z, pos=pos, neg=neg: output(z, pos, neg)
                            )
                            if schedule == "predict_then_write":
                                write(z, pos, neg)
                            records.add(
                                scenario=scenario,
                                stream_seed=stream_seed,
                                cache_mode=mode,
                                schedule=schedule,
                                block=block,
                                condition=condition,
                                image_id=identity,
                                target=int(labels[identity]),
                                prediction=int(logits.argmax()),
                                query_ms=query_ms,
                            )
                        before = (
                            {k: len(v) for k, v in pos.items()},
                            {k: len(v) for k, v in neg.items()},
                        )
                        for probe_condition in config["vlm"]["conditions"]:
                            zp = bank[probe_condition][
                                [position[i] for i in parts["probe"]]
                            ]
                            logits = output(zp, pos, neg)
                            base = 100.0 * zp @ weights
                            for j, identity in enumerate(parts["probe"]):
                                probe.add(
                                    scenario=scenario,
                                    stream_seed=stream_seed,
                                    cache_mode=mode,
                                    schedule=schedule,
                                    block=block,
                                    probe_condition=probe_condition,
                                    image_id=identity,
                                    target=int(labels[identity]),
                                    prediction=int(logits[j].argmax()),
                                    base_prediction=int(base[j].argmax()),
                                    positive_entries=sum(len(v) for v in pos.values()),
                                    negative_entries=sum(len(v) for v in neg.values()),
                                )
                        assert before == (
                            {k: len(v) for k, v in pos.items()},
                            {k: len(v) for k, v in neg.items()},
                        )
    records.close()
    probe.close()
    return dict(tda_records=records.count, tda_probe_records=probe.count)
