"""Real backbone inference and support-only adaptation on paired scene tasks."""

import math
import time
from functools import partial
from pathlib import Path

import torch
from common import Records, digest, elapsed, seed_all, write_json
from scenes import DEVELOPMENT_RULES, EVALUATION_RULES, SCENES, episode, render, text
from solvers import ridge

INSTRUCTION = "Each task assigns label A or B to objects using an unknown rule. Learn the rule from the labeled examples when provided. Reply with exactly A or B."


def prompt(scene, demonstrations=None):
    lines = [INSTRUCTION]
    if demonstrations:
        for description, answer in demonstrations:
            lines.extend([description, "Label " + answer])
    lines.extend([text(scene), "Label"])
    return "\n".join(lines)


class LanguageBackbone:
    def __init__(self, config, output):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = config["device"]
        self.max_context = config.get("max_context", 2048)
        self.tokenizer = AutoTokenizer.from_pretrained(
            config["checkpoint"], local_files_only=True
        )
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                config["checkpoint"],
                torch_dtype=torch.bfloat16,
                local_files_only=True,
                attn_implementation="sdpa",
            )
            .to(self.device)
            .eval()
        )
        self.model.requires_grad_(False)
        self.ids = [
            self.tokenizer.encode(label, add_special_tokens=False)
            for label in ("A", "B")
        ]
        if any(len(ids) != 1 for ids in self.ids):
            raise ValueError("This experiment requires single-token candidate labels")
        self.ids = [ids[0] for ids in self.ids]
        files = [path for path in Path(config["checkpoint"]).glob("*.safetensors")]
        write_json(
            Path(output) / "language_model.json",
            {
                "checkpoint": config["checkpoint"],
                "candidate_ids": self.ids,
                "safetensors_sha256": {path.name: digest(path) for path in files},
                "thinking": False,
                "precision": "bfloat16",
                "attention": "sdpa",
            },
        )

    def encode(self, prompts):
        chats = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for content in prompts
        ]
        tokens = self.tokenizer(
            chats, return_tensors="pt", padding=True, truncation=False
        ).to(self.device)
        if tokens.input_ids.shape[1] > self.max_context:
            raise ValueError("Prompt exceeds the tested context budget")
        return tokens

    def infer(self, prompts):
        tokens = self.encode(prompts)
        with torch.no_grad():
            hidden = self.model.model(**tokens).last_hidden_state[:, -1, :]
            logits = self.model.lm_head(hidden).float()[:, self.ids]
        return hidden.float().cpu(), logits.cpu()

    def scores(self, prompts, batch_size=4):
        hidden, logits = [], []
        for offset in range(0, len(prompts), batch_size):
            h, values = self.infer(prompts[offset : offset + batch_size])
            hidden.append(h)
            logits.append(values)
        return torch.cat(hidden), torch.cat(logits)


class LowRankLinear(torch.nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.rank = rank
        self.left = torch.nn.Parameter(
            torch.empty(
                rank,
                base.in_features,
                device=base.weight.device,
                dtype=base.weight.dtype,
            )
        )
        self.right = torch.nn.Parameter(
            torch.zeros(
                base.out_features,
                rank,
                device=base.weight.device,
                dtype=base.weight.dtype,
            )
        )
        torch.nn.init.kaiming_uniform_(self.left, a=math.sqrt(5))

    def forward(self, inputs):
        update = torch.nn.functional.linear(
            torch.nn.functional.linear(inputs, self.left), self.right
        )
        return self.base(inputs) + update


def lora_condition(
    backbone,
    support_ids,
    labels,
    query_ids,
    config,
    seed,
    example_prompts=None,
    batch_size=4,
):
    seed_all(seed)
    original_versions = {
        name: parameter._version
        for name, parameter in backbone.model.named_parameters()
    }
    if example_prompts is None:
        example_prompts = [prompt(scene) for scene in SCENES]
    query_prompts = [example_prompts[index] for index in query_ids]
    _, reference_logits = backbone.scores(query_prompts, batch_size)
    replacements = []
    for layer in backbone.model.model.layers[-2:]:
        for name in ("q_proj", "v_proj"):
            original = getattr(layer.self_attn, name)
            replacement = LowRankLinear(original, config["rank"])
            setattr(layer.self_attn, name, replacement)
            replacements.append((layer.self_attn, name, original, replacement))
    parameters = [
        parameter
        for _, _, _, module in replacements
        for parameter in (module.left, module.right)
    ]
    optimizer = torch.optim.AdamW(
        parameters, lr=config["learning_rate"], weight_decay=0.0
    )
    outputs = {}
    try:
        _, zero_logits = backbone.scores(query_prompts, batch_size)
        torch.testing.assert_close(zero_logits, reference_logits, atol=1e-5, rtol=1e-5)
        outputs[0] = {"logits": zero_logits, "update_ms": 0.0}
        if str(backbone.device).startswith("cuda"):
            torch.cuda.synchronize(backbone.device)
        update_ms = 0.0
        order = torch.randperm(
            len(support_ids), generator=torch.Generator().manual_seed(seed)
        ).tolist()
        for step in range(1, max(config["steps"]) + 1):
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            support_losses = []
            for position in order:
                index = support_ids[position]
                tokens = backbone.encode([example_prompts[index]])
                hidden = backbone.model.model(**tokens).last_hidden_state[:, -1, :]
                logits = backbone.model.lm_head(hidden).float()
                target = torch.tensor(
                    [backbone.ids[int(labels[index])]], device=backbone.device
                )
                loss = torch.nn.functional.cross_entropy(logits, target)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite LoRA support loss")
                (loss / len(support_ids)).backward()
                support_losses.append(loss.item())
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            if str(backbone.device).startswith("cuda"):
                torch.cuda.synchronize(backbone.device)
            update_ms += (time.perf_counter() - start) * 1000
            if step in config["steps"]:
                _, scores = backbone.scores(query_prompts, batch_size)
                outputs[step] = {
                    "logits": scores,
                    "update_ms": update_ms,
                    "last_support_loss": sum(support_losses) / len(support_losses),
                    "support_examples_processed": step * len(support_ids),
                }
    finally:
        for parent, name, original, _ in replacements:
            setattr(parent, name, original)
    _, reset_logits = backbone.scores(query_prompts, batch_size)
    torch.testing.assert_close(reset_logits, reference_logits, atol=1e-5, rtol=1e-5)
    if {
        name: parameter._version
        for name, parameter in backbone.model.named_parameters()
    } != original_versions:
        raise AssertionError("A frozen pretrained tensor was modified")
    return outputs


def extract_clip(config, output):
    import clip

    model, preprocess = clip.load(
        config["checkpoint"], device=config["device"], jit=False
    )
    model.eval().requires_grad_(False)
    images = torch.stack([preprocess(render(scene)) for scene in SCENES])
    with torch.no_grad():
        embeddings = []
        for offset in range(0, len(SCENES), 8):
            embeddings.append(
                model.encode_image(images[offset : offset + 8].to(config["device"]))
                .float()
                .cpu()
            )
    features = torch.cat(embeddings)
    # Arbitrary novel labels have no pretrained visual semantic definition.
    base = torch.zeros(len(SCENES), 2)
    write_json(
        Path(output) / "visual_model.json",
        {
            "checkpoint": config["checkpoint"],
            "sha256": digest(config["checkpoint"]),
            "base_scores": "uniform candidates for novel arbitrary rules",
            "input": "224x224 rendered scenes",
            "implementation": "frozen CLIP image features and supervised task heads",
        },
    )
    del model
    torch.cuda.empty_cache()
    return features, base


def head_predictions(features, base, support_ids, labels, query_ids, config):
    transform_start = time.perf_counter()
    generator = torch.Generator().manual_seed(config["projection_seed"])
    projection = torch.randn(
        features.shape[1], config["feature_dimension"], generator=generator
    ) / math.sqrt(config["feature_dimension"])
    projected = features @ projection
    projected = torch.nn.functional.normalize(projected, dim=-1)
    projected = torch.cat([projected, torch.ones(len(projected), 1)], dim=-1).double()
    x, query = projected[support_ids], projected[query_ids]
    target = torch.nn.functional.one_hot(
        torch.as_tensor(labels[support_ids]), 2
    ).double()
    transform_ms = (time.perf_counter() - transform_start) * 1000
    predictions = {"base": base[query_ids].double()}
    timings = {"base": {"update_ms": 0.0}}
    support_offset = base[support_ids].double().mean(0, keepdim=True)
    centered_base = base.double() - support_offset
    predictions["support_centered_base"] = centered_base[query_ids]
    direct, direct_ms = elapsed(lambda: ridge(x, target, config["regularization"]))
    predictions["direct_ridge"] = query @ direct
    timings["direct_ridge"] = {"update_ms": direct_ms}
    residual_target = target - torch.softmax(base[support_ids].double(), dim=-1)
    residual, residual_ms = elapsed(
        lambda: ridge(x, residual_target, config["regularization"])
    )
    for scale in config["residual_scales"]:
        predictions[f"residual_ridge_{scale}"] = base[query_ids].double() + scale * (
            query @ residual
        )
        timings[f"residual_ridge_{scale}"] = {"update_ms": residual_ms}
    centered_target = target - torch.softmax(centered_base[support_ids], dim=-1)
    centered_residual, centered_ms = elapsed(
        lambda: ridge(x, centered_target, config["regularization"])
    )
    predictions["centered_residual_ridge"] = centered_base[query_ids] + config[
        "centered_scale"
    ] * (query @ centered_residual)
    timings["centered_residual_ridge"] = {"update_ms": centered_ms}
    similarity = query[:, :-1] @ x[:, :-1].T
    predictions["nearest_neighbor"] = target[similarity.argmax(dim=-1)]
    parameter = torch.zeros(x.shape[1], 2, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([parameter], lr=0.05)
    training_start = time.perf_counter()
    for _ in range(config["head_steps"]):
        optimizer.zero_grad(set_to_none=True)
        loss = (
            torch.nn.functional.cross_entropy(
                x @ parameter, torch.as_tensor(labels[support_ids]), reduction="sum"
            )
            + 0.5 * config["regularization"] * parameter.square().sum()
        )
        loss.backward()
        optimizer.step()
    predictions["head_ce"] = (query @ parameter).detach()
    timings["head_ce"] = {"update_ms": (time.perf_counter() - training_start) * 1000}
    for method in predictions:
        timings.setdefault(method, {"update_ms": 0.0})
        timings[method].update(
            {
                "shared_feature_transform_ms": transform_ms,
                "timing_scope": "single CPU fit excluding backbone extraction and query prediction",
            }
        )
    return predictions, timings


def run(config, output):
    records = Records(Path(output) / "backbones.jsonl")
    scene_record = [
        {"scene_id": index, "attributes": list(scene), "text": text(scene)}
        for index, scene in enumerate(SCENES)
    ]
    write_json(Path(output) / "scenes.json", scene_record)
    try:
        for modality in config["modalities"]:
            backbone = None
            if modality == "language":
                backbone = LanguageBackbone(config[modality], output)
                features, base = backbone.scores(
                    [prompt(scene) for scene in SCENES], config["batch_size"]
                )
                # Batched left-padding parity is verified on varied prompt lengths.
                individual = backbone.infer([prompt(SCENES[0])])[1]
                torch.testing.assert_close(individual[0], base[0], atol=0.1, rtol=0.02)
            else:
                features, base = extract_clip(config[modality], output)
            torch.save(
                {"features": features, "base_scores": base, "scenes": scene_record},
                Path(output) / f"{modality}_features.pt",
            )
            rules = (
                DEVELOPMENT_RULES
                if config["split"] == "development"
                else EVALUATION_RULES
            )
            if config["rules"] > len(rules):
                raise ValueError("Requested more independent rules than available")
            for rule_index in range(config["rules"]):
                for draw in range(config["draws"]):
                    for shots in config["shots"]:
                        rule, support_ids, query_ids, labels = episode(
                            rule_index,
                            draw,
                            shots,
                            config["queries"],
                            config["split"],
                            config.get("query_sampling", "per_draw"),
                        )
                        predictions, adaptation_metadata = head_predictions(
                            features, base, support_ids, labels, query_ids, config
                        )
                        if backbone is not None and config["icl"]:
                            examples = [
                                (text(SCENES[index]), "AB"[labels[index]])
                                for index in support_ids
                            ]
                            icl_prompts = [
                                prompt(SCENES[index], examples) for index in query_ids
                            ]
                            (_, predictions["icl"]), inference_ms = elapsed(
                                partial(
                                    backbone.scores, icl_prompts, config["batch_size"]
                                ),
                                backbone.device,
                            )
                            adaptation_metadata["icl"] = {
                                "update_ms": 0.0,
                                "query_batch_ms": inference_ms,
                                "queries": len(query_ids),
                            }
                        if (
                            backbone is not None
                            and config["lora"]["enabled"]
                            and rule_index
                            < config.get("lora_rule_limit", config["rules"])
                            and draw < config.get("lora_draw_limit", config["draws"])
                        ):
                            adapted = lora_condition(
                                backbone,
                                support_ids,
                                labels,
                                query_ids,
                                config["lora"],
                                4000000 + 100 * rule_index + draw,
                                batch_size=config["batch_size"],
                            )
                            torch.testing.assert_close(
                                adapted[0]["logits"],
                                base[query_ids],
                                atol=0.1,
                                rtol=0.02,
                            )
                            for step, result in adapted.items():
                                if step:
                                    predictions[f"lora_{step}"] = result["logits"]
                                    adaptation_metadata[f"lora_{step}"] = {
                                        key: value
                                        for key, value in result.items()
                                        if key != "logits"
                                    }
                        for method, scores in predictions.items():
                            scores = scores.double()
                            log_probability = torch.log_softmax(scores, dim=-1)
                            for position, query_id in enumerate(query_ids):
                                answer = int(labels[query_id])
                                records.add(
                                    status="measured",
                                    family="backbones",
                                    modality=modality,
                                    split=config["split"],
                                    task_id=f"rule{rule_index}_draw{draw}_k{shots}",
                                    rule_index=rule_index,
                                    rule_table=list(rule),
                                    draw=draw,
                                    shots=shots,
                                    method=method,
                                    support_ids=support_ids,
                                    query_id=query_id,
                                    target=answer,
                                    prediction=int(scores[position].argmax()),
                                    baseline_prediction=int(base[query_id].argmax()),
                                    nll=-log_probability[position, answer].item(),
                                    scores=scores[position].tolist(),
                                    adaptation=adaptation_metadata.get(method, {}),
                                )
            if backbone is not None:
                del backbone
                torch.cuda.empty_cache()
    finally:
        records.close()
    return {
        "modalities": config["modalities"],
        "rules": config["rules"],
        "split": config["split"],
    }
