"""Fewshot-TTT mechanism transfer with native answers and new held-out BBH queries."""

import json
import math
import random
import re
from pathlib import Path

import numpy as np
import torch

from common import (
    Jsonl,
    official_functions,
    original_root,
    save,
    seed,
    sha,
    source_root,
    timed,
)


def answer_mask(tokenizer, text):
    """Mask every non-answer token in official contextual Q/A training sequences."""
    encoded = tokenizer(text, return_offsets_mapping=True, add_special_tokens=True)
    spans = [m.span(1) for m in re.finditer(r"\nA: ([^\n]+)\n\n", text)]
    assert spans, "No native answer spans"
    mask = []
    for a, b in encoded["offset_mapping"]:
        mask.append(any(b > left and a < right and b > a for left, right in spans))
    labels = [
        token if keep else -100
        for token, keep in zip(encoded["input_ids"], mask, strict=True)
    ]
    assert sum(mask) > 0 and sum(mask) < len(mask)
    # Ensure every answer span has at least one supervised token.
    assert all(
        any(
            keep and b > left and a < right
            for keep, (a, b) in zip(mask, encoded["offset_mapping"], strict=True)
        )
        for left, right in spans
    )
    return encoded["input_ids"], labels, len(spans)


def run(config, out):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = config["language"]
    root = original_root()
    official = source_root() / "Fewshot-TTT"
    LowRankLinear = official_functions(
        root / "backbones.py", ["LowRankLinear"], dict(torch=torch, math=math)
    )["LowRankLinear"]
    ns = official_functions(
        official / "src/methods/ttt.py",
        ["create_ttt_dataset", "build_inference_prompt"],
        dict(json=json, random=random),
    )
    parser = official_functions(official / "src/utils.py", ["post_process_answer"], {})[
        "post_process_answer"
    ]
    tasks = {}
    exec(
        compile(
            (official / "src/tasks.py").read_text(),
            str(official / "src/tasks.py"),
            "exec",
        ),
        tasks,
    )
    seed(config["seed"])
    device = "cuda:" + str(config["gpu"])
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["checkpoint"], local_files_only=True, use_fast=True
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = (
        AutoModelForCausalLM.from_pretrained(
            cfg["checkpoint"],
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .to(device)
        .eval()
    )
    model.requires_grad_(False)
    # Checkpointing bounds long contextual training memory; dropout remains identically disabled.
    assert not any(isinstance(m, torch.nn.Dropout) and m.p for m in model.modules())
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    frozen = {n: p._version for n, p in model.named_parameters()}
    records = Jsonl(out / "language.jsonl")
    losses = Jsonl(out / "language_support.jsonl")
    partitions = []
    checks = []

    def encode_text(text):
        # Explicit model transfer: raw official text-completion interface; no thinking tokens.
        tokens = tokenizer(text, return_tensors="pt", add_special_tokens=True).to(
            device
        )
        assert tokens.input_ids.shape[1] <= cfg["max_context"], (
            "Context exceeds frozen budget"
        )
        return tokens

    def first_logits(text):
        with torch.no_grad():
            hidden = model.model(
                **encode_text(text), use_cache=False
            ).last_hidden_state[:, -1, :]
            return model.lm_head(hidden).float().cpu()

    def generate(text):
        tokens = encode_text(text)
        with torch.no_grad():
            sequence = model.generate(
                **tokens,
                max_new_tokens=cfg["generation"]["max_new_tokens"],
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        raw = tokenizer.decode(
            sequence[0, tokens.input_ids.shape[1] :], skip_special_tokens=True
        )
        return raw, sequence.shape[1] - tokens.input_ids.shape[1]

    for ti, task in enumerate(cfg["tasks"]):
        data_path = root / "data/bbh" / (task + ".json")
        data = json.loads(data_path.read_text())["examples"]
        previous = json.loads(
            (root / "results/natural_main_v4" / (task + "_partition.json")).read_text()
        )
        excluded = set(previous["query_ids"])
        for row in previous["supports"]:
            excluded.update(row["support_ids"])
        candidates = sorted(set(range(len(data))) - excluded)
        rng = np.random.default_rng(config["seed"] + ti * 100)
        order = rng.permutation(candidates).tolist()
        assert len(order) >= 10 + cfg["new_queries_per_task"], (task, len(order))
        support_ids = order[:10]
        query_ids = order[10 : 10 + cfg["new_queries_per_task"]]
        assert not set(support_ids) & set(query_ids) and not set(query_ids) & excluded
        support = [(data[i]["input"], data[i]["target"]) for i in support_ids]
        meta = tasks["TASKS"][task]
        prefix = meta["task_prompt"] + " " + meta["answer_format"] + "\n\n"
        icl = ns["build_inference_prompt"](
            support, leave_one_out=False, shuffle_examples=False
        )
        prompts = [prefix + icl + "Q: " + data[i]["input"] + "\nA:" for i in query_ids]
        for p in prompts:
            encode_text(p)
        original = first_logits(prompts[0])
        replacement = []
        for layer in model.model.layers:
            for name in ("q_proj", "v_proj"):
                base = getattr(layer.self_attn, name)
                module = LowRankLinear(base, cfg["adapter"]["rank"])
                setattr(layer.self_attn, name, module)
                replacement.append((layer.self_attn, name, base, module))
        parameters = [p for _, _, _, m in replacement for p in (m.left, m.right)]
        optimizer = torch.optim.AdamW(
            parameters, lr=cfg["optimizer"]["learning_rate"], weight_decay=0.0
        )
        zero = first_logits(prompts[0])
        torch.testing.assert_close(zero, original, atol=0, rtol=0)
        samples_path = out / (task + "_training_sequences.json")
        seed(config["seed"] + ti)
        ns["create_ttt_dataset"](
            prefix, support, max(cfg["steps"]), str(samples_path), True
        )
        samples = json.loads(samples_path.read_text())
        training = []
        for row in samples:
            ids, labels, n_answers = answer_mask(tokenizer, row["text"])
            assert n_answers == 10 and len(ids) <= cfg["max_context"]
            training.append(
                (
                    torch.tensor([ids], device=device),
                    torch.tensor([labels], device=device),
                )
            )
        cumulative = 0.0
        try:
            for step in range(max(cfg["steps"]) + 1):
                if step in cfg["steps"]:
                    model.eval()
                    for identity, prompt in zip(query_ids, prompts, strict=True):
                        (raw, tokens), ms = timed(lambda text=prompt: generate(text))
                        prediction = parser(raw, meta["answer_format"])
                        records.add(
                            task=task,
                            query_id=identity,
                            target=data[identity]["target"],
                            method="frozen_icl" if step == 0 else "contextual_ttt",
                            steps=step,
                            support_ids=support_ids,
                            prediction=prediction,
                            correct=prediction.strip().lower()
                            == data[identity]["target"].strip().lower(),
                            raw_response=raw,
                            generated_tokens=tokens,
                            query_ms=ms,
                            cumulative_update_ms=cumulative,
                            cohort="new_query_identities",
                        )
                if step == max(cfg["steps"]):
                    break
                model.train()
                ids, labels = training[step]

                def update(
                    ids=ids, labels=labels, optimizer=optimizer, parameters=parameters
                ):
                    optimizer.zero_grad(set_to_none=True)
                    hidden = model.model(
                        input_ids=ids,
                        attention_mask=torch.ones_like(ids),
                        use_cache=False,
                    ).last_hidden_state
                    shifted = labels[:, 1:]
                    selected = shifted != -100
                    logits = model.lm_head(hidden[:, :-1, :][selected]).float()
                    value = torch.nn.functional.cross_entropy(logits, shifted[selected])
                    assert torch.isfinite(value)
                    value.backward()
                    grad = torch.nn.utils.clip_grad_norm_(
                        parameters, 1.0, error_if_nonfinite=True
                    )
                    assert float(grad) > 0
                    optimizer.step()
                    return float(value.detach()), float(grad)

                (value, grad), ms = timed(update)
                cumulative += ms
                losses.add(
                    task=task,
                    steps=step + 1,
                    loss=value,
                    gradient_norm=grad,
                    supervised_tokens=int((labels != -100).sum()),
                    context_tokens=ids.shape[1],
                    update_ms=ms,
                )
            model.eval()
        finally:
            for parent, name, base, _ in replacement:
                setattr(parent, name, base)
        restored = first_logits(prompts[0])
        torch.testing.assert_close(restored, original, atol=0, rtol=0)
        assert frozen == {n: p._version for n, p in model.named_parameters()}
        partitions.append(
            dict(
                task=task,
                support_ids=support_ids,
                query_ids=query_ids,
                excluded_previous_ids=sorted(excluded),
                data_sha256=sha(data_path),
                training_sequence_sha256=sha(samples_path),
            )
        )
        checks.append(
            dict(
                task=task,
                zero_adapter_exact=True,
                restored_exact=True,
                frozen_tensor_versions_unchanged=True,
            )
        )
        save(out / "language_partitions.json", partitions)
        save(out / "language_checks.json", checks)
        del optimizer, parameters, replacement, training
        torch.cuda.empty_cache()
        print("Language complete", task, flush=True)
    records.close()
    losses.close()
    save(
        out / "language_model.json",
        dict(
            checkpoint=cfg["checkpoint"],
            weights_sha256={
                p.name: sha(p) for p in Path(cfg["checkpoint"]).glob("*.safetensors")
            },
            interface="official raw text completion with native answers",
            precision="BF16",
            source_preparation="released checkpoint only",
            adapter_modules="all q_proj and v_proj; rank8, additive scale1",
        ),
    )
    return dict(
        query_records=records.count, support_records=losses.count, tasks=len(checks)
    )
