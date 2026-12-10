"""Exact reconstruction of old E4 feedback memories and strong frozen context reuse."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from .data import Task
from .metrics import metrics
from .model import AnswerEngine
from .retrieval import Retriever
from .runtime import Job, ProtocolError, binding, file_hash, protocol, read, write


def old_records(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [r for r in map(json.loads, f) if r.get("feedback") == "verifier"]


def draw_cohort(row, split, image_dir):
    # Reconstruct the hash-bound source generator, rather than invent a new cohort.
    idx = int(row["identity"])
    rng = np.random.default_rng(880000 + idx)
    image = Image.new("RGB", (224, 224), "white")
    draw = ImageDraw.Draw(image)
    red = int(rng.integers(0, 8))
    blue = int(rng.integers(1, 5))
    colors = ["red"] * red + ["blue"] * blue
    rng.shuffle(colors)
    positions = rng.permutation(16)[: len(colors)]
    for pos, color in zip(positions, colors, strict=True):
        x = 20 + (pos % 4) * 52
        y = 20 + (pos // 4) * 52
        r = int(rng.integers(10, 17))
        if split == "shift":
            draw.rectangle((x - r, y - r, x + r, y + r), fill=color)
        else:
            draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
    key = hashlib.sha256(image.tobytes()).hexdigest()
    if key != row["key"] or red % 4 != int(row["target"]):
        raise ProtocolError("Historical E4 generator/hash changed")
    dest = image_dir / (str(idx) + ".png")
    if not dest.exists():
        image.save(dest)
    else:
        with Image.open(dest) as old:
            if old.convert("RGB").tobytes() != image.tobytes():
                raise ProtocolError("Reconstructed image bytes differ")
    return Task(
        identity=str(idx),
        family="rendered_count",
        phase=split,
        episode=None,
        level=None,
        prompt=row["prompt"],
        image=str(dest),
        choices=("0", "1", "2", "3"),
    )


def reconstruct_memory(rows, cohorts, value, temperature):
    """The old bank sampling seed uses adaptation *index*, not global identity."""
    index = {(int(r["seed"]), r["split"], int(r["unit"]), r["method"]): r for r in rows}
    selected = []
    frozen = []
    for i, item in enumerate(cohorts["adapt"]):
        row = index[value, "adapt", int(item["identity"]), "frozen_single"]
        logits = torch.tensor(row["logits"], dtype=torch.float32)
        rg = torch.Generator().manual_seed(value * 100000 + i)
        candidates = torch.multinomial(
            (logits / temperature).softmax(-1), 8, True, generator=rg
        )
        reward = (candidates == int(item["target"])).float()
        selected.append(int(candidates[reward.argmax()]))
        frozen.append(logits)
    # Reproduce every old weak-memory prediction before accepting the stronger arm.
    frozen = torch.stack(frozen)
    for split, items in cohorts.items():
        for item in items:
            f = torch.tensor(
                index[value, split, int(item["identity"]), "frozen_single"]["logits"],
                dtype=torch.float32,
            )
            affinity = torch.nn.functional.cosine_similarity(f[None], frozen, dim=-1)
            predicted = selected[int(affinity.argmax())]
            if (
                predicted
                != index[value, split, int(item["identity"]), "frozen_feedback_memory"][
                    "prediction"
                ]
            ):
                raise ProtocolError(
                    "Original memory reconstruction failed; do not replace with oracle labels"
                )
    return selected, index


def run_e4(root, device="cuda:0"):
    root = Path(root)
    cfg, _ = protocol(root)
    cohort = cfg["e4_followup"]["cohort"].split(";", 1)[0].strip()
    legacy = root.parent / "results" / cohort
    scope = read(legacy / "scope.json")
    cohorts = read(legacy / "cohorts.json")
    rows = old_records(legacy / "records.jsonl.gz")
    # The historical temperature is verified from its immutable source protocol.
    launch = read(legacy / "binding.json")
    snapshot = root.parent / "snapshots" / cohort
    history_protocol = snapshot / "protocol.json"
    if (
        not history_protocol.exists()
        or file_hash(history_protocol) != launch["protocol_sha256"]
    ):
        raise ProtocolError("Historical E4 protocol hash mismatch")
    old_cfg = launch["protocol"]["E4"]
    if old_cfg["temperature"] != 0.8 or old_cfg["group_size"] != 8:
        raise ProtocolError(
            "Historical sampling recipe differs from verified reconstruction"
        )
    checkpoint = Path(scope["checkpoint"])
    if not checkpoint.exists():
        raise ProtocolError("Original E4 checkpoint missing")
    manifest = dict(
        model=scope["model"],
        path=str(checkpoint),
        revision="historical_E4_checkpoint",
        files={p.name: file_hash(p) for p in checkpoint.iterdir() if p.is_file()},
    )
    bound = binding(
        root,
        "e4_context",
        legacy_records_sha256=file_hash(legacy / "records.jsonl.gz"),
        cohort_sha256=file_hash(legacy / "cohorts.json"),
        historical_protocol_sha256=file_hash(history_protocol),
        model_manifest_sha256=hashlib.sha256(
            json.dumps(manifest, sort_keys=True).encode()
        ).hexdigest(),
    )
    with Job(root, "e4_context", bound) as job:
        image_dir = job.path / "images"
        image_dir.mkdir(exist_ok=True)
        tasks = {
            split: [draw_cohort(row, split, image_dir) for row in items]
            for split, items in cohorts.items()
        }
        if {x.identity for x in tasks["adapt"]} & {
            x.identity for split in ["fresh", "shift"] for x in tasks[split]
        }:
            raise ProtocolError("E4 adaptation/evaluation overlap")
        engine = AnswerEngine(manifest, cfg, "vision", device, legacy=True)
        write(job.path / "official_backend.json", engine.backend)
        job.ledgers.append(engine.ledger)
        # This must reproduce the old frozen logits and greedy decisions before reuse.
        with engine.frozen():
            checks = engine.predict(
                [tasks["adapt"][0], tasks["fresh"][0], tasks["shift"][0]]
            )
        first = {split: int(cohorts[split][0]["identity"]) for split in cohorts}
        historical = {
            (r["split"], int(r["unit"])): r
            for r in rows
            if r["method"] == "frozen_single" and int(r["seed"]) == 6201
        }
        for prediction, split in zip(checks, ["adapt", "fresh", "shift"], strict=True):
            old = historical[split, first[split]]
            p = torch.tensor(old["logits"]).softmax(-1).numpy()
            if prediction["prediction"] != old["prediction"] or not np.allclose(
                prediction["probabilities"], p, atol=3e-3, rtol=3e-3
            ):
                raise ProtocolError(
                    "Official frozen interface fails historical-logit parity"
                )
        retriever = Retriever(engine, root, tasks["adapt"])
        all_records = []
        for value in cfg["e4_followup"]["seeds"]:
            selected, index = reconstruct_memory(
                rows, cohorts, value, old_cfg["temperature"]
            )
            for split in ["fresh", "shift"]:
                key = dict(seed=value, split=split)
                unit = job.cached(key)
                if unit is None:
                    mark = engine.ledger.mark()
                    context = retriever.contexts(tasks[split], selected)
                    with engine.frozen():
                        predictions = engine.predict(tasks[split], context)
                    records = []
                    for item, prediction in zip(
                        cohorts[split], predictions, strict=True
                    ):
                        target = int(item["target"])
                        uid = int(item["identity"])
                        old_update = index[value, split, uid, "updated_single"]
                        old_memory = index[value, split, uid, "frozen_feedback_memory"]
                        records.append(
                            dict(
                                **prediction,
                                target=target,
                                correct=prediction["prediction"] == target,
                                seed=value,
                                split=split,
                                old_updated_prediction=old_update["prediction"],
                                old_memory_prediction=old_memory["prediction"],
                                old_frozen_prediction=index[
                                    value, split, uid, "frozen_single"
                                ]["prediction"],
                                retrieval_context=[
                                    dict(identity=t.identity, label=label)
                                    for t, label in context[len(records)]
                                ],
                            )
                        )
                    unit = dict(
                        records=records,
                        metrics=metrics(records),
                        selected_adaptation_answers=selected,
                        cost=engine.ledger.summary(mark),
                        cost_events=engine.ledger.since(mark),
                        verifier_calls_at_query=0,
                        weight_updates=0,
                    )
                    job.save(key, unit)
                all_records += unit["records"]
        if len(all_records) != 768:
            raise ProtocolError("Incomplete E4 context cohort")
        write(
            job.path / "completion.json",
            dict(
                status="complete",
                predictions=768,
                paired_old_records=True,
                queries_per_split_per_seed=128,
                seeds=cfg["e4_followup"]["seeds"],
                resource_cost=engine.ledger.summary(),
                cost_events=engine.ledger.events,
                bank_reconstruction="all original weak-memory predictions reproduced",
                frozen_interface_parity="passed",
            ),
        )
        return dict(status="complete", predictions=768, job=str(job.path))
