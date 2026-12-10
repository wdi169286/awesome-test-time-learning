"""Factorial evidence use and fixed/current-reference evidence recursion."""
from pathlib import Path
import copy
import json
import time
import numpy as np

from .backend import contexts_all, fit, load_engine, score_query
from .core import digest, evidence_labels, feedback_targets, ordered, read, records, select_evidence, write
from .data import Dataset, file_hash


def binding(root, cfg, dataset, operation, **extra):
    directory = Path(__file__).resolve().parent
    source = {p.name: file_hash(p) for p in directory.glob("*.py")}
    inherited = Path(__file__).resolve().parent.parent / "followup_v2"
    base_source = {p.name: file_hash(p) for p in inherited.glob("*.py")}
    return dict(protocol_sha256=digest(cfg), data_sha256=dataset.sha, source_sha256=digest(source),
                inherited_source_sha256=digest(base_source), operation=operation, **extra)


def score_development(dataset, predictions, query):
    rows = records(predictions, query, dataset.labels(query, "development"))
    return dict(accuracy=float(np.mean([r["correct"] for r in rows])), nll=float(np.mean([r["nll"] for r in rows])), records=rows)


def calibrate(root, cfg, modality, device):
    from followup_v2.runtime import Job
    dataset = Dataset(root, modality)
    bound = binding(root, cfg, dataset, "calibrate", modality=modality)
    with Job(root, "calibrate_" + modality, bound) as job:
        cached = job.cached(dict(stage="admission"))
        if cached is not None:
            write(Path(root) / "admission" / (modality + ".json"), cached)
            return cached
        engine = load_engine(root, cfg, modality, cfg["optimizer"]["lr_grid"][0], device)
        job.ledgers.append(engine.ledger)
        trials = []
        for study in ["A", "B"]:
            support, query = dataset.development(study)
            labels = dataset.labels(support, "development")
            with engine.frozen():
                baseline = score_development(dataset, engine.predict(query), query)
                blind = score_development(dataset, engine.predict(query, blind=True), query) if modality == "vision" else None
            chance = 1 / len(engine.words)
            if baseline["accuracy"] < chance + cfg["admission"]["minimum_above_chance"]:
                raise ValueError("Source-only initial competence gate failed")
            if blind is not None and baseline["accuracy"] - blind["accuracy"] < cfg["admission"]["minimum_visual_advantage"]:
                raise ValueError("Source-only visual evidence gate failed")
            for lr in cfg["optimizer"]["lr_grid"]:
                engine.cfg["optimizer"]["lr"] = lr
                result = fit(engine, support, labels, query, 8101, [32])
                measured = score_development(dataset, result["curve"][-1]["predictions"], query)
                if not result["updates"] or result["initial_state_sha256"] == result["final_state_sha256"]:
                    raise ValueError("Source-only training did not update the adapter")
                trials.append(dict(study=study, lr=lr, baseline=baseline, blind=blind, updated=measured, fit=result))
        lr = min(cfg["optimizer"]["lr_grid"], key=lambda x: (np.mean([t["updated"]["nll"] for t in trials if t["lr"] == x]), x))
        result = dict(status="passed", selected_lr=lr, trials=trials, protected_query_predictions=0,
                      positive_gain_selection=False, backend=engine.backend, binding=bound)
        job.save(dict(stage="admission"), result)
        write(Path(root) / "admission" / (modality + ".json"), result)
        return result


def admission(root, cfg, modality, dataset):
    row = read(Path(root) / "admission" / (modality + ".json"))
    if row["status"] != "passed" or row["binding"] != binding(root, cfg, dataset, "calibrate", modality=modality):
        raise ValueError("Admission belongs to a different code/data/protocol")
    return row


def run_a(root, cfg, modality, seed, device):
    from followup_v2.runtime import Job
    from followup_v2.retrieval import Retriever
    dataset = Dataset(root, modality)
    gate = admission(root, cfg, modality, dataset)
    bound = binding(root, cfg, dataset, "A", modality=modality, seed=seed, admission_sha256=digest(gate))
    with Job(root, "A_" + modality + "_" + str(seed), bound) as job:
        engine = load_engine(root, cfg, modality, gate["selected_lr"], device)
        job.ledgers.append(engine.ledger)
        write(job.path / "official_backend.json", engine.backend)
        for episode in range(cfg["A"]["episodes"]):
            support = ordered(dataset.select("A", "support", episode), seed, "support-order")
            query = dataset.select("A", "query", episode)
            clean = dataset.labels(support, "evidence")
            frozen_key = dict(stage="frozen", episode=episode)
            if job.cached(frozen_key) is None:
                with engine.frozen():
                    pred = engine.predict(query)
                job.save(frozen_key, dict(records=score_query(dataset, pred, query, seed=seed, episode=episode, arm="frozen")))
            retriever = Retriever(engine, root, support)
            for quality in cfg["A"]["qualities"]:
                key = dict(stage="quality", episode=episode, quality=quality)
                if job.cached(key) is not None:
                    continue
                mark = engine.ledger.mark()
                labels, intervention = evidence_labels(clean, [t.identity for t in support], quality, seed, len(engine.words))
                full_context = contexts_all(support, labels, query)
                short_context = retriever.contexts(query, labels, k=4)
                arms = {}
                with engine.frozen():
                    for arm, context in [("context_all", full_context), ("retrieval4", short_context)]:
                        arms[arm] = score_query(dataset, engine.predict(query, context), query, seed=seed, episode=episode, arm=arm)
                result = fit(engine, support, labels, query, seed * 100 + episode, cfg["A"]["steps"], alternate_contexts=full_context)
                support_predictions = engine.predict(support)
                support_fit = records(support_predictions, support, labels)
                support_semantics = records(support_predictions, support, clean)
                curve = []
                # Both prediction interfaces read exactly the same trained state.
                for point in result["curve"]:
                    curve.append(dict(step=point["step"], arm="update_only", records=score_query(dataset, point["predictions"], query, seed=seed, episode=episode, arm="update_only")))
                    curve.append(dict(step=point["step"], arm="update_context", records=score_query(dataset, point["alternate_predictions"], query, seed=seed, episode=episode, arm="update_context")))
                job.save(key, dict(support_ids=[t.identity for t in support], support_labels=labels, intervention=intervention,
                                   frozen_arms=arms, curve=curve, update_path=result,
                                   support_fit=support_fit, support_semantics=support_semantics,
                                   cost=engine.ledger.summary(mark)))


def save_optimizer(path, optimizer):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(optimizer.state_dict(), temp)
    temp.replace(path)
    return file_hash(path)


def evolve(root, cfg, dataset, engine, seed, reference, feedback, job):
    import torch
    from followup_v2.model import state_hash
    source_raw = dataset.select("B", "source")
    source_gold = dataset.labels(source_raw, "source")
    strata = {}
    for y in range(len(engine.words)):
        strata[y] = ordered([task for task, label in zip(source_raw, source_gold, strict=True) if label == y], seed, "source-order")
    if any(len(items) != 512 // len(engine.words) for items in strata.values()):
        raise ValueError("Source label balance")
    source = [strata[y][i] for i in range(512 // len(engine.words)) for y in range(len(engine.words))]
    clean = dataset.labels(source, "source")
    targets, corrupt_ids = feedback_targets(clean, [t.identity for t in source], seed, len(engine.words), feedback == "corrupted")
    target_by_id = dict(zip([t.identity for t in source], targets, strict=True))
    initial = engine.reset(seed)
    initial_hash = state_hash(initial)
    optimizer = engine.optimizer()
    checkpoints = []
    development = dataset.development("B")[1]
    for round_index in range(5):
        step = round_index * 32
        checkpoint_key = dict(stage="producer_checkpoint", step=step)
        cached = job.cached(checkpoint_key)
        if cached is not None:
            if file_hash(cached["path"]) != cached["file_sha256"] or file_hash(cached["optimizer_path"]) != cached["optimizer_sha256"]:
                raise ValueError("Producer continuation state corrupted")
            engine.load_file(cached["path"])
            optimizer.load_state_dict(torch.load(cached["optimizer_path"], map_location=engine.device, weights_only=True))
            checkpoints.append(cached)
        else:
            directory = job.path / "checkpoints" / (str(step) + "_" + str(time.time_ns()))
            path = directory / "producer.safetensors"
            engine.save(path, dict(seed=seed, step=step, reference=reference, feedback=feedback))
            opt_path = directory / "optimizer.pt"
            optimizer_sha = save_optimizer(opt_path, optimizer)
            prediction = engine.predict(development)
            checkpoint = dict(step=step, path=str(path), file_sha256=file_hash(path), optimizer_path=str(opt_path), optimizer_sha256=optimizer_sha,
                              state_sha256=state_hash(engine.adapter_state()), initial_state_sha256=initial_hash,
                              development=score_development(dataset, prediction, development), corrupted_ids=corrupt_ids)
            job.save(checkpoint_key, checkpoint)
            checkpoints.append(checkpoint)
        if round_index == 4:
            break
        # A completed next checkpoint contains both updated weights and optimizer.
        if job.cached(dict(stage="producer_checkpoint", step=step + 32)) is not None:
            continue
        events = []
        for offset in range(32):
            batch = source[(step + offset) * 4:(step + offset) * 4 + 4]
            current = engine.adapter_state()
            if reference == "initial":
                engine.load(initial)
            proposer_hash = state_hash(engine.adapter_state())
            proposals = engine.predict(batch)
            engine.load(current)
            labels, details = [], []
            for task, prediction in zip(batch, proposals, strict=True):
                label, audit = select_evidence(prediction["probabilities"], target_by_id[task.identity], seed, task.identity, round_index, cfg["B"]["candidates"])
                labels.append(label)
                details.append(dict(identity=task.identity, probabilities=prediction["probabilities"], selected=label, **audit))
            if reference == "initial" and proposer_hash != initial_hash:
                raise ValueError("Fixed-reference producer changed")
            engine.ledger.events.append(dict(kind="source_candidate_feedback", verifier_calls=4 * cfg["B"]["candidates"],
                                              samples=4 * cfg["B"]["candidates"], wall_seconds=0.0,
                                              label_reads=4, source_only=True))
            update = engine.train_step(batch, labels, optimizer)
            events.append(dict(step=step + offset + 1, proposer_state_sha256=proposer_hash,
                               learner_state_before=state_hash(current), evidence=details, update=update))
            job.event(dict(stage="recursive_update", step=step + offset + 1, reference=reference, feedback=feedback))
        round_key = dict(stage="round", round=round_index + 1)
        round_result = dict(events=events, verifier_calls=128 * cfg["B"]["candidates"])
        previous = job.cached(round_key)
        if previous is None:
            job.save(round_key, round_result)
        elif digest(previous) != digest(round_result):
            raise ValueError("Replayed unfinished round differs from its saved trace")
    return checkpoints


def run_b(root, cfg, modality, seed, reference, feedback, device):
    from followup_v2.runtime import Job
    from followup_v2.retrieval import Retriever
    from followup_v2.model import state_hash
    dataset = Dataset(root, modality)
    gate = admission(root, cfg, modality, dataset)
    bound = binding(root, cfg, dataset, "B", modality=modality, seed=seed, reference=reference, feedback=feedback, admission_sha256=digest(gate))
    with Job(root, "B_" + modality + "_" + str(seed) + "_" + reference + "_" + feedback, bound) as job:
        engine = load_engine(root, cfg, modality, gate["selected_lr"], device)
        job.ledgers.append(engine.ledger)
        write(job.path / "official_backend.json", engine.backend)
        checkpoints = {r["step"]: r for r in evolve(root, cfg, dataset, engine, seed, reference, feedback, job)}
        source = dataset.select("B", "source")
        source_labels = dataset.labels(source, "source")
        source_retriever = Retriever(engine, root, source)
        for episode in range(8):
            group = "same" if episode < 4 else "new"
            support = ordered(dataset.select("B", "support", episode), seed, "support-order")
            query = dataset.select("B", "query", episode)
            expected_student_hash = state_hash(engine.reset(seed * 100 + episode))
            for step, history in cfg["B"]["probe_conditions"]:
                key = dict(stage="transfer", episode=episode, group=group, producer_step=step, history=history)
                if job.cached(key) is not None:
                    continue
                mark = engine.ledger.mark()
                engine.load_file(checkpoints[step]["path"])
                context = source_retriever.contexts(support, source_labels, k=4) if history else None
                proposals = engine.predict(support, context)
                labels = [r["prediction"] for r in proposals]
                full_context = contexts_all(support, labels, query)
                with engine.frozen():
                    frozen = engine.predict(query)
                    contextual = engine.predict(query, full_context)
                student_seed = seed * 100 + episode
                result = fit(engine, support, labels, query, student_seed, cfg["B"]["student_steps"])
                if result["initial_state_sha256"] != expected_student_hash:
                    raise ValueError("Producer probes did not share the same reset learner")
                curve = [dict(step=p["step"], records=score_query(dataset, p["predictions"], query, seed=seed, episode=episode)) for p in result["curve"]]
                job.save(key, dict(key=key, support_ids=[t.identity for t in support], support_labels=labels, producer_proposals=proposals,
                                   producer_state_sha256=checkpoints[step]["state_sha256"], initial_student_state_sha256=result["initial_state_sha256"],
                                   final_student_state_sha256=result["final_state_sha256"], updates=result["updates"], curve=curve,
                                   frozen=score_query(dataset, frozen, query, seed=seed, episode=episode),
                                   context=score_query(dataset, contextual, query, seed=seed, episode=episode), cost=engine.ledger.summary(mark)))
