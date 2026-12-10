"""Official Qwen/Transformers forwards and official PEFT LoRA, with exact resets."""

import contextlib
import hashlib
import inspect
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .runtime import Ledger, ProtocolError, file_hash, read, seed, write


def state_hash(state):
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        v = value.detach().cpu().contiguous()
        h.update(key.encode())
        h.update(str(v.dtype).encode())
        h.update(str(tuple(v.shape)).encode())
        h.update(v.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class AnswerEngine:
    def __init__(self, manifest, cfg, modality, device="cuda:0", legacy=False):
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoProcessor,
            AutoTokenizer,
            Qwen2_5_VLForConditionalGeneration,
        )

        self.modality = modality
        self.vision = modality == "vision"
        self.device = torch.device(device)
        self.cfg = cfg
        self.legacy = legacy
        self.ledger = Ledger(self.device)
        self.path = Path(manifest["path"])
        self.model_manifest = manifest
        self.words = ("A", "B") if self.vision and not legacy else ("A", "B", "C", "D")
        self.limit = (
            cfg["optimizer"]["max_sequence_tokens"][modality] if not legacy else 4096
        )
        with self.ledger.measure("official_model_load"):
            if self.vision:
                pixels = (
                    cfg["vision"]["processor"]
                    if not legacy
                    else dict(min_pixels=224 * 224, max_pixels=224 * 224)
                )
                self.processor = AutoProcessor.from_pretrained(
                    self.path, **{k: pixels[k] for k in ["min_pixels", "max_pixels"]}
                )
                self.tokenizer = self.processor.tokenizer
                base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    self.path, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
                ).to(self.device)
            else:
                self.processor = None
                self.tokenizer = AutoTokenizer.from_pretrained(self.path, use_fast=True)
                base = AutoModelForCausalLM.from_pretrained(
                    self.path, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
                ).to(self.device)
            self.tokenizer.padding_side = "left"
            self.tokenizer.pad_token = self.tokenizer.eos_token
            base.eval().requires_grad_(False)
            self.backbone_parameters = {
                name: (param, param._version) for name, param in base.named_parameters()
            }
            names = [
                name
                for name, module in base.named_modules()
                if isinstance(module, torch.nn.Linear)
                and name.split(".")[-1] in cfg["optimizer"]["lora"]["target"]
                and not any(x in name for x in ["visual.", "vision_tower."])
            ]
            if not names:
                raise ProtocolError("No text attention q/v projections")
            lora = cfg["optimizer"]["lora"]
            config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=lora["rank"],
                lora_alpha=lora["alpha"],
                lora_dropout=lora["dropout"],
                target_modules=names,
                bias="none",
                init_lora_weights=True,
            )
            seed(7101)
            self.model = get_peft_model(base, config)
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            self.model.enable_input_require_grads()
            self.model.config.use_cache = False
            self.params = [p for p in self.model.parameters() if p.requires_grad]
            for p in self.params:
                p.data = p.data.float()
            self.base = base
            self.head = base.get_output_embeddings()
            self._disabled = False
            self.keep_logits = (
                "logits_to_keep" in inspect.signature(base.forward).parameters
            )
            self.tokens = []
            for word in self.words:
                ids = self.tokenizer.encode(word, add_special_tokens=False)
                if len(ids) != 1:
                    raise ProtocolError("Answer is not one token")
                self.tokens.append(ids[0])
            self.initial = self.adapter_state()
            self.initial_hash = state_hash(self.initial)
            self.reset(7101)
            from peft.tuners.lora.layer import Linear as OfficialLoraLinear

            self.backend = {
                "model_class": type(base).__name__,
                "model_source_sha256": file_hash(inspect.getfile(type(base))),
                "peft_layer_source_sha256": file_hash(
                    inspect.getfile(OfficialLoraLinear)
                ),
                "lora_config": config.to_dict(),
                "target_modules": names,
                "trainable_parameters": sum(p.numel() for p in self.params),
                "answer_loss": "Full-vocabulary CE at the single answer position; constrained probabilities for task metrics",
                "microbatch": 1,
                "logical_batch": 4,
                "attention": "official sdpa",
            }
            self.backend["lora_config"] = {
                k: sorted(v) if isinstance(v, set) else v
                for k, v in self.backend["lora_config"].items()
            }

    def adapter_state(self):
        from peft import get_peft_model_state_dict

        return {
            k: v.detach().cpu().clone()
            for k, v in get_peft_model_state_dict(self.model).items()
        }

    def load(self, state):
        from peft import set_peft_model_state_dict

        result = set_peft_model_state_dict(self.model, state)
        if result.unexpected_keys:
            raise ProtocolError(
                "Unexpected adapter keys: " + str(result.unexpected_keys)
            )
        if state_hash(self.adapter_state()) != state_hash(state):
            raise ProtocolError("Adapter state failed exact round trip")
        self.model.zero_grad(set_to_none=True)

    def reset(self, value):
        seed(value)
        with torch.no_grad():
            for name, module in self.model.named_modules():
                if hasattr(module, "lora_A") and "default" in module.lora_A:
                    torch.nn.init.kaiming_uniform_(
                        module.lora_A["default"].weight, a=math.sqrt(5)
                    )
                    torch.nn.init.zeros_(module.lora_B["default"].weight)
        self.model.zero_grad(set_to_none=True)
        self.model.eval()
        self.assert_frozen()
        return self.adapter_state()

    def assert_frozen(self):
        for name, (p, version) in self.backbone_parameters.items():
            if p.requires_grad or p._version != version:
                raise ProtocolError("Frozen parameter changed: " + name)

    def save(self, path, metadata):
        from safetensors.torch import save_file

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise ProtocolError("Checkpoint overwrite forbidden")
        state = self.adapter_state()
        with self.ledger.measure(
            "checkpoint_write",
            bytes=sum(x.numel() * x.element_size() for x in state.values()),
        ):
            save_file(state, str(path))
        write(
            path.with_suffix(".json"),
            dict(
                **metadata, state_sha256=state_hash(state), file_sha256=file_hash(path)
            ),
        )

    def load_file(self, path):
        from safetensors.torch import load_file

        path = Path(path)
        meta = read(path.with_suffix(".json"))
        if file_hash(path) != meta["file_sha256"]:
            raise ProtocolError("Checkpoint file hash mismatch")
        with self.ledger.measure("checkpoint_read"):
            self.load(load_file(str(path)))
        if state_hash(self.adapter_state()) != meta["state_sha256"]:
            raise ProtocolError("Checkpoint tensor hash mismatch")
        return meta

    @contextlib.contextmanager
    def frozen(self):
        previous = self._disabled
        self._disabled = True
        try:
            with self.model.disable_adapter():
                yield
        finally:
            self._disabled = previous

    def inputs(self, tasks, contexts=None, blind=False):
        from PIL import Image

        contexts = contexts or [[] for _ in tasks]
        if len(contexts) != len(tasks):
            raise ProtocolError("Context cardinality mismatch")
        texts = []
        images = []
        for task, context in zip(tasks, contexts, strict=True):
            messages = []
            if context:
                messages.append(
                    dict(
                        role="system",
                        content="Use the provided examples as permitted learning history. Solve the final query. Return exactly one answer letter.",
                    )
                )
            for example, label in context:
                if label not in range(len(self.words)):
                    raise ProtocolError("Invalid context label")
                content = [dict(type="text", text=example.prompt)]
                if self.vision and example.image:
                    with Image.open(example.image) as im:
                        picture = im.convert("RGB")
                    images.append(picture)
                    content.insert(0, dict(type="image"))
                messages += [
                    dict(
                        role="user", content=content if self.vision else example.prompt
                    ),
                    dict(role="assistant", content=self.words[label]),
                ]
            content = [dict(type="text", text=task.prompt)]
            if self.vision and task.image:
                with Image.open(task.image) as im:
                    picture = im.convert("RGB")
                if blind:
                    picture = Image.new("RGB", picture.size, (127, 127, 127))
                images.append(picture)
                content.insert(0, dict(type="image"))
            messages.append(
                dict(role="user", content=content if self.vision else task.prompt)
            )
            template = self.processor if self.vision else self.tokenizer
            texts.append(
                template.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    **({} if self.vision else {"enable_thinking": False}),
                )
            )
        if self.vision:
            inputs = self.processor(
                text=texts,
                images=images if images else None,
                padding=True,
                truncation=False,
                return_tensors="pt",
            )
        else:
            inputs = self.tokenizer(
                texts, padding=True, truncation=False, return_tensors="pt"
            )
        lengths = inputs["attention_mask"].sum(-1)
        if int(lengths.max()) > self.limit:
            raise ProtocolError(
                "Input exceeds frozen token cap; evidence cannot be truncated"
            )
        for text, ids, mask in zip(
            texts, inputs["input_ids"], inputs["attention_mask"], strict=True
        ):
            # The official visual processor expands image placeholders earlier in the
            # sequence; test answer-boundary tokenization before that expansion.
            prefix = self.tokenizer.encode(text, add_special_tokens=False)
            if ids[mask.bool()].tolist()[-8:] != prefix[-8:]:
                raise ProtocolError("Processed generation suffix differs")
            for word, token in zip(self.words, self.tokens, strict=True):
                if self.tokenizer.encode(
                    text + word, add_special_tokens=False
                ) != prefix + [token]:
                    raise ProtocolError("Answer boundary tokenization differs")
        image_id = getattr(self.base.config, "image_token_id", None)
        nimages = (
            int((inputs["input_ids"] == image_id).sum()) if image_id is not None else 0
        )
        counts = dict(
            text_input_tokens=int(lengths.sum()) - nimages, image_tokens=nimages
        )
        return inputs.to(self.device), counts

    def _forward(self, inputs, capture=False):
        hidden = []

        def head_hook(module, args):
            if capture:
                hidden.append(args[0][:, -1, :].detach().float())
            return (args[0][:, -1:, :], *args[1:]) if not self.keep_logits else None

        handle = self.head.register_forward_pre_hook(head_hook)
        try:
            result = self.model(
                **inputs,
                use_cache=False,
                return_dict=True,
                **({"logits_to_keep": 1} if self.keep_logits else {}),
            )
        finally:
            handle.remove()
        return result.logits[:, -1, :].float(), hidden[0] if hidden else None

    def predict(
        self, tasks, contexts=None, blind=False, features=False, count_output=True
    ):
        self.model.eval()
        result = []
        # Single examples make mixed-resolution/multi-image batch ordering unambiguous.
        for i, task in enumerate(tasks):
            with self.ledger.measure(
                "prediction_or_features",
                forward_calls=1,
                output_tokens=0 if features or not count_output else 1,
            ) as event:
                inputs, counts = self.inputs(
                    [task], None if contexts is None else [contexts[i]], blind
                )
                event.update(counts)
                with torch.no_grad():
                    logits, hidden = self._forward(inputs, features)
                probabilities = (
                    logits[:, self.tokens]
                    .softmax(-1)[0]
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
                row = dict(
                    identity=task.identity,
                    probabilities=probabilities.tolist(),
                    prediction=int(np.argmax(probabilities)),
                )
                if features:
                    row["feature"] = (
                        F.normalize(hidden[0], dim=0).cpu().numpy().tolist()
                    )
                result.append(row)
        self.assert_frozen()
        return result

    def train_step(self, tasks, labels, optimizer):
        if self._disabled:
            raise ProtocolError("Cannot train while adapter disabled")
        if len(tasks) != len(labels) or len(tasks) != 4:
            raise ProtocolError("Frozen logical training batch is four")
        if any(int(y) != y or not 0 <= int(y) < len(self.words) for y in labels):
            raise ProtocolError("Training label outside declared answer choices")
        optimizer.zero_grad(set_to_none=True)
        self.model.train()
        total = 0.0
        # Exact microbatch accumulation of four examples, one logical optimizer step.
        for task, label in zip(tasks, labels, strict=True):
            with self.ledger.measure(
                "train_microbatch", forward_calls=1, backward_calls=1
            ) as event:
                inputs, counts = self.inputs([task])
                event.update(counts)
                logits, _ = self._forward(inputs)
                loss = (
                    F.cross_entropy(
                        logits, torch.tensor([self.tokens[label]], device=self.device)
                    )
                    / 4
                )
                if not torch.isfinite(loss):
                    raise ProtocolError("Nonfinite training loss")
                loss.backward()
                total += float(loss.detach())
        with self.ledger.measure("optimizer", optimizer_steps=1):
            norm = torch.nn.utils.clip_grad_norm_(
                self.params,
                self.cfg["optimizer"]["gradient_clip"],
                error_if_nonfinite=True,
            )
            optimizer.step()
            for p in self.params:
                if not torch.isfinite(p).all():
                    raise ProtocolError("Nonfinite adapter")
        self.model.eval()
        self.assert_frozen()
        return dict(loss=total, gradient_norm=float(norm))

    def optimizer(self):
        c = self.cfg["optimizer"]
        return torch.optim.AdamW(
            self.params,
            lr=c["lr"],
            betas=tuple(c["betas"]),
            eps=c["eps"],
            weight_decay=c["weight_decay"],
        )
