"""Use official Transformers/PEFT through the validated answer engine."""
from pathlib import Path
import copy
import json
import numpy as np

from .core import digest, read
from .data import file_hash


def engine_config(cfg, modality, lr):
    return dict(optimizer=dict(lr=lr, betas=cfg["optimizer"]["betas"], eps=cfg["optimizer"]["eps"],
                               weight_decay=cfg["optimizer"]["weight_decay"], gradient_clip=cfg["optimizer"]["gradient_clip"],
                               max_sequence_tokens={"language": cfg["interface"]["max_tokens"], "vision": cfg["interface"]["max_tokens"]},
                               lora=dict(target=cfg["optimizer"]["target_modules"], rank=cfg["optimizer"]["lora_rank"],
                                         alpha=cfg["optimizer"]["lora_alpha"], dropout=cfg["optimizer"]["lora_dropout"])),
                vision=dict(processor={k: cfg["interface"][k] for k in ["min_pixels", "max_pixels"]}))


def load_engine(root, cfg, modality, lr, device):
    from followup_v2.model import AnswerEngine
    manifest = read(Path(root) / "assets" / ("model_" + modality + ".json"))
    expected = cfg["models"][modality]
    if manifest["model"] != expected["model"] or manifest["revision"] != expected["revision"]:
        raise ValueError("Pinned official model mismatch")
    return AnswerEngine(manifest, engine_config(cfg, modality, lr), modality, device=device)


def verify_models(root, cfg):
    manifests = {}
    for modality in ["language", "vision"]:
        manifest = read(Path(root) / "assets" / ("model_" + modality + ".json"))
        assert manifest["model"] == cfg["models"][modality]["model"] and manifest["revision"] == cfg["models"][modality]["revision"]
        for name, sha in manifest["files"].items():
            if file_hash(Path(manifest["path"]) / name) != sha:
                raise ValueError("Official checkpoint byte mismatch: " + name)
        manifests[modality] = digest(manifest)
    return manifests


def contexts_all(tasks, labels, queries):
    if len(tasks) != 16 or len(labels) != 16:
        raise ValueError("The full-context arm requires all sixteen supports")
    if {x.identity for x in tasks} & {x.identity for x in queries}:
        raise ValueError("Support/query identity overlap")
    bank = [(task, int(label)) for task, label in zip(tasks, labels, strict=True)]
    return [list(bank) for _ in queries]


def fit(engine, support, labels, query, seed, checkpoints, contexts=None, initial=None, alternate_contexts=None):
    """The trainer receives no evaluation targets and never selects a checkpoint."""
    from followup_v2.model import state_hash
    if len(support) != len(labels) or len(support) % 4 or len({t.identity for t in support}) != len(support):
        raise ValueError("Invalid training support")
    if set(t.identity for t in support) & set(t.identity for t in query):
        raise ValueError("Training/query overlap")
    order = np.random.default_rng(seed).permutation(len(support)).tolist()
    initial = engine.reset(seed) if initial is None else initial
    engine.load(initial)
    optimizer = engine.optimizer()
    if optimizer.state:
        raise ValueError("Optimizer must start without inherited moments")
    start = engine.ledger.mark()
    output, updates = [], []
    for step in range(max(checkpoints) + 1):
        if step in checkpoints:
            evaluation_start = engine.ledger.mark()
            state_before = state_hash(engine.adapter_state())
            point = dict(step=step, predictions=engine.predict(query, contexts), state_sha256=state_before)
            if alternate_contexts is not None:
                point["alternate_predictions"] = engine.predict(query, alternate_contexts)
            if state_hash(engine.adapter_state()) != state_before:
                raise ValueError("Evaluation changed the trained state")
            point["cost"] = engine.ledger.summary(start)
            point["endpoint_evaluation_cost"] = engine.ledger.summary(evaluation_start)
            output.append(point)
        if step == max(checkpoints):
            break
        indices = [order[(4 * step + i) % len(order)] for i in range(4)]
        updates.append(dict(step=step + 1, support_ids=[support[i].identity for i in indices],
                            targets=[int(labels[i]) for i in indices],
                            **engine.train_step([support[i] for i in indices], [labels[i] for i in indices], optimizer)))
    final_hash = state_hash(engine.adapter_state())
    from followup_v2.runtime import Ledger
    training_ledger = Ledger()
    training_ledger.events = [event for event in engine.ledger.since(start) if event["kind"] in ["train_microbatch", "optimizer"]]
    return dict(curve=output, initial_state_sha256=state_hash(initial), final_state_sha256=final_hash,
                updates=updates, training_cost=training_ledger.summary(), cost=engine.ledger.summary(start))


def score_query(dataset, predictions, query, **metadata):
    from .core import records
    # Prediction is already complete before the evaluator reads query gold.
    return records(predictions, query, dataset.labels(query, "evaluation"), **metadata)
