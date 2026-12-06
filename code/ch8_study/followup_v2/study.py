"""All fixed-controller E5A training and transfer arms, with no query-gold input."""

import time
from pathlib import Path

import numpy as np

from .assets import verify_assets
from .data import Dataset, corruption_ids, training_order
from .metrics import metrics, transitions
from .model import AnswerEngine, state_hash
from .retrieval import Retriever
from .runtime import (
    Job,
    ProtocolError,
    binding,
    file_hash,
    fingerprint,
    read,
    write,
)


def score_records(predictions, tasks, gold, purpose, **meta):
    labels = gold.get(tasks, purpose)
    if [x["identity"] for x in predictions] != [x.identity for x in tasks]:
        raise ProtocolError("Prediction order differs")
    out = []
    for row, task, target in zip(predictions, tasks, labels, strict=True):
        out.append(
            dict(
                **row,
                target=target,
                correct=row["prediction"] == target,
                family=task.family,
                episode=task.episode,
                **meta,
            )
        )
    return out


def sampled_labels(predictions, k, value, temperature=0.7, top_p=0.9):
    if k not in [1,2,4] or temperature <= 0 or not 0 < top_p <= 1:
        raise ProtocolError("Unregistered sampling budget/distribution")
    labels = []
    samples = []
    for row in predictions:
        p = np.asarray(row["probabilities"], dtype=float)
        p = np.exp(np.log(np.clip(p, 1e-300, 1)) / temperature)
        p /= p.sum()
        order = np.argsort(-p, kind="stable")
        cumulative = np.cumsum(p[order])
        keep = cumulative - p[order] < top_p
        selected = order[keep]
        q = np.zeros_like(p)
        q[selected] = p[selected]
        q /= q.sum()
        rng = np.random.default_rng(int(fingerprint([value, row["identity"]])[:16], 16))
        draws = rng.choice(len(q), 4, p=q)
        counts = np.bincount(draws[:k], minlength=len(q))
        labels.append(int(counts.argmax()))
        samples.append(draws[:k].tolist())
    return labels, samples


def student_curve(
    engine,
    support,
    labels,
    query,
    gold,
    initial_seed,
    step_limit=None,
    contexts=None,
    checkpoint_dir=None,
):
    """All protected predictions are made before gold is requested for scoring."""
    step_limit=engine.cfg['transfer']['steps'] if step_limit is None else step_limit
    if step_limit <= 0 or step_limit not in engine.cfg['transfer']['checkpoints']:
        raise ProtocolError("Student endpoint is not a declared checkpoint")
    initial = engine.reset(initial_seed)
    optimizer = engine.optimizer()
    order = training_order(support, initial_seed)
    by_id = {x.identity: int(y) for x, y in zip(support, labels, strict=True)}
    checkpoints = [x for x in engine.cfg["transfer"]["checkpoints"] if x <= step_limit]
    output = []
    updates = []
    start = engine.ledger.mark()
    delta = None
    training_events = []
    for step in range(step_limit + 1):
        if step in checkpoints:
            saved = None
            if checkpoint_dir is not None:
                path = Path(checkpoint_dir) / ("student_" + str(step) + ".safetensors")
                mark = engine.ledger.mark()
                engine.save(
                    path,
                    dict(
                        step=step,
                        initial_seed=initial_seed,
                        support_ids=[x.identity for x in support],
                        support_label_sha256=fingerprint(labels),
                    ),
                )
                saved = dict(path=str(path), sha256=file_hash(path))
                training_events += engine.ledger.since(mark)
            evaluation_start = engine.ledger.mark()
            predictions = engine.predict(query, contexts=contexts)
            rows = score_records(
                predictions,
                query,
                gold,
                "development" if query[0].phase == "development" else "evaluation",
                student_step=step,
            )
            eval_cost = engine.ledger.summary(evaluation_start)
            from .runtime import Ledger

            subset = Ledger()
            subset.events = list(training_events)
            output.append(
                dict(
                    step=step,
                    records=rows,
                    metrics=metrics(rows),
                    cost=engine.ledger.summary(start),
                    path_cost=dict(
                        training_and_checkpoint=subset.summary(),
                        endpoint_evaluation=eval_cost,
                    ),
                    checkpoint=saved,
                    transitions=(
                        transitions(output[0]["records"], rows) if output else None
                    ),
                )
            )
        if step == step_limit:
            break
        offset = (step * 4) % len(order)
        batch = order[offset : offset + 4]
        if len(batch) != 4:
            raise ProtocolError("Partial training batch")
        mark = engine.ledger.mark()
        update = engine.train_step(batch, [by_id[x.identity] for x in batch], optimizer)
        training_events += engine.ledger.since(mark)
        updates.append(dict(step=step + 1, **update))
    state = engine.adapter_state()
    delta = sum(float((state[k] - initial[k]).square().sum()) for k in state) ** 0.5
    if not np.isfinite(delta):
        raise ProtocolError("Invalid state delta")
    return dict(
        curve=output,
        updates=updates,
        adapter_delta_l2=delta,
        initial_state_sha256=state_hash(initial),
        final_state_sha256=state_hash(state),
        cost=engine.ledger.summary(start),
    )


def fixed_reference_development(engine, dataset, level, job):
    support, query = dataset.development(level)
    labels = dataset.gold.get(support, "development")
    value = 7101
    with engine.frozen():
        base_pred = engine.predict(query)
        proposal = engine.predict(support)
    rows = score_records(base_pred, query, dataset.gold, "development")
    references = {"no_update": dict(metrics=metrics(rows), records=rows)}
    retriever = Retriever(engine, dataset.root, support)
    argmax = [r["prediction"] for r in proposal]
    labelsets = {"argmax": argmax}
    for k in [1, 2, 4]:
        labelsets["sample" + str(k)] = sampled_labels(proposal, k, value)[0]
    for name, pseudo in labelsets.items():
        mark = engine.ledger.mark()
        contexts = retriever.contexts(query, pseudo)
        with engine.frozen():
            predictions = engine.predict(query, contexts)
        records = score_records(predictions, query, dataset.gold, "development")
        references["context_" + name] = dict(
            metrics=metrics(records), records=records, cost=engine.ledger.summary(mark)
        )
        fit = student_curve(engine, support, pseudo, query, dataset.gold, value)
        references["update_" + name] = dict(
            metrics=fit["curve"][-1]["metrics"],
            records=fit["curve"][-1]["records"],
            cost=fit["cost"],
            adapter_delta_l2=fit["adapter_delta_l2"],
        )
    # Oracle is a privileged gate, excluded from the fixed-reference competition.
    oracle = student_curve(engine, support, labels, query, dataset.gold, value)
    best = sorted(
        references,
        key=lambda name: (
            -references[name]["metrics"]["accuracy"],
            references[name].get("cost", {}).get("wall_seconds", 0),
            name,
        ),
    )[0]
    return dict(
        references=references,
        selected_reference=best,
        oracle=oracle,
        frozen_accuracy=metrics(rows)["accuracy"],
    )


def calibrate(root, modality, device="cuda:0"):
    from .runtime import protocol

    cfg, _ = protocol(root)
    dataset = Dataset(root, modality)
    manifest = verify_assets(root, modality)
    bound = binding(
        root,
        "calibrate",
        modality=modality,
        data_sha256=dataset.sha,
        model_manifest_sha256=fingerprint(manifest),
    )
    name = "admission_" + modality
    with Job(root, name, bound) as job:
        if (job.path / "admission.json").exists():
            result = read(job.path / "admission.json")
            if result["job_binding"] != job.tag:
                raise ProtocolError("Admission binding differs")
            return result
        engine = AnswerEngine(manifest, cfg, modality, device)
        write(job.path / "official_backend.json", engine.backend)
        job.ledgers.append(engine.ledger)
        attempts = []
        winner = None
        levels = (
            cfg["language"]["difficulty_grid_operations"]
            if modality == "language"
            else [None]
        )
        for level in levels:
            key = dict(level=level)
            result = job.cached(key)
            if result is None:
                result = fixed_reference_development(engine, dataset, level, job)
                _, query = dataset.development(level)
                blind = None
                if modality == "vision":
                    with engine.frozen():
                        blind_rows = engine.predict(query, blind=True)
                    blind = metrics(
                        score_records(blind_rows, query, dataset.gold, "development")
                    )["accuracy"]
                gain = 100 * (
                    result["oracle"]["curve"][-1]["metrics"]["accuracy"]
                    - result["frozen_accuracy"]
                )
                checks = dict(
                    frozen_competence=cfg["admission"]["minimum_frozen_accuracy"]
                    <= result["frozen_accuracy"]
                    <= cfg["admission"]["maximum_frozen_accuracy"],
                    oracle_update_gain=gain
                    >= cfg["admission"]["oracle_label_update_minimum_gain_pp"],
                    effective_update=result["oracle"]["adapter_delta_l2"] > 1e-8,
                    visual_grounding=blind is None
                    or 100 * (result["frozen_accuracy"] - blind)
                    >= cfg["admission"]["vision_minimum_image_present_minus_blind_pp"],
                )
                result.update(
                    level=level,
                    image_blind_accuracy=blind,
                    oracle_gain_pp=gain,
                    checks=checks,
                    passed=all(checks.values()),
                )
                job.save(key, result)
            attempts.append(result)
            if result["passed"]:
                winner = result
                break
        admission = dict(
            status="passed" if winner else "failed",
            job_binding=job.tag,
            binding=bound,
            modality=modality,
            level=winner["level"] if winner else None,
            selected_reference=winner["selected_reference"] if winner else None,
            attempts=attempts,
            environment=manifest["environment"],
            cost=engine.ledger.summary(),
            cost_events=engine.ledger.events,
            protected_predictions=0,
        )
        write(job.path / "admission.json", admission)
        return admission


def require_admission(root, modality, dataset, manifest):
    p = Path(root) / "runs" / ("admission_" + modality)
    if not (p / "admission.json").exists():
        raise ProtocolError("Source-only admission has not run")
    row = read(p / "admission.json")
    expected = binding(
        root,
        "calibrate",
        modality=modality,
        data_sha256=dataset.sha,
        model_manifest_sha256=fingerprint(manifest),
    )
    if row["status"] != "passed" or row["binding"] != expected:
        raise ProtocolError(
            "Admission failed or source/data/model binding changed; protected inference is forbidden"
        )
    if read(p / "status.json")["state"] != "complete":
        raise ProtocolError("Incomplete admission job")
    winners=[x for x in row['attempts'] if x.get('passed')]
    if len(winners)!=1 or winners[0]['level']!=row['level'] or not all(winners[0]['checks'].values()):
        raise ProtocolError('Admission ticket has no unique, fully qualified development attempt')
    for path in [Path(root)/'validation'/('smoke_'+modality+'.json'),
                 Path(root)/'runs'/('component_validation_'+modality)/'validation.json']:
        if not path.exists() or read(path).get('status')!='passed':
            raise ProtocolError('Full official-model and reference-path validation must pass before formal inference')
    smoke=read(Path(root)/'validation'/('smoke_'+modality+'.json'))
    if smoke['binding']!=binding(root,'smoke',modality=modality,data_sha256=dataset.sha):
        raise ProtocolError('Smoke validation binding changed')
    component=Path(root)/'runs'/('component_validation_'+modality)
    current=binding(root,'component_validation',modality=modality,
                    fixture_sha256=read(Path(root)/'component_fixtures'/modality/'manifest.json')['sha256'])
    if read(component/'binding.json')!=current or read(component/'status.json')['state']!='complete':
        raise ProtocolError('Full reference-path validation binding changed')
    data_audit=read(Path(root)/'validation'/('data_'+modality+'.json'))
    if data_audit['status']!='passed' or data_audit['binding']!=binding(root,'audit_data',modality=modality,data_sha256=dataset.sha):
        raise ProtocolError('Complete data isolation audit required')
    return row


def evolve(engine, dataset, level, value, feedback, job):
    source = dataset.select("producer_evolution", level)
    labels = dataset.gold.get(source, "source")
    if len(source) != 512:
        raise ProtocolError("Wrong evolution source size")
    corrupt = corruption_ids(source)
    targets = {
        x.identity: (
            (y + 1) % len(engine.words)
            if feedback == "corrupted" and x.identity in corrupt
            else y
        )
        for x, y in zip(source, labels, strict=True)
    }
    key = dict(stage="evolution", seed=value, feedback=feedback)
    cached = job.cached(key)
    if cached is not None:
        for row in cached["checkpoints"]:
            path = Path(row["path"])
            if file_hash(path) != row["sha256"]:
                raise ProtocolError("Saved producer checkpoint changed")
        return cached
    attempt = job.path / "evolution_attempts" / str(time.time_ns())
    attempt.mkdir(parents=True)
    engine.reset(value)
    optimizer = engine.optimizer()
    order = training_order(source, value)
    points = []
    updates = []
    start = engine.ledger.mark()
    engine.ledger.events.append(
        dict(
            kind="source_verified_label_access",
            feedback_label_reads=512,
            verifier_calls=0,
            wall_seconds=0.0,
            note="Offline independently verified/generated or dataset labels; no online verifier service call",
        )
    )
    development = dataset.select("development", level)
    for step in range(129):
        if step in engine.cfg["evolution"]["checkpoints"]:
            path = attempt / ("producer_" + str(step) + ".safetensors")
            engine.save(
                path,
                dict(seed=value, feedback=feedback, step=step, job_binding=job.tag),
            )
            predictions = engine.predict(development)
            rows = score_records(predictions, development, dataset.gold, "development")
            points.append(
                dict(
                    step=step,
                    path=str(path),
                    sha256=file_hash(path),
                    records=rows,
                    metrics=metrics(rows),
                    cost=engine.ledger.summary(start),
                    transitions=(
                        transitions(points[0]["records"], rows) if points else None
                    ),
                )
            )
        if step == 128:
            break
        batch = order[step * 4 : step * 4 + 4]
        updates.append(
            dict(
                step=step + 1,
                identities=[x.identity for x in batch],
                targets=[targets[x.identity] for x in batch],
                **engine.train_step(
                    batch, [targets[x.identity] for x in batch], optimizer
                ),
            )
        )
        job.event(dict(stage="evolution", step=step + 1, seed=value, feedback=feedback))
    result = dict(
        checkpoints=points,
        updates=updates,
        feedback=feedback,
        seed=value,
        corrupted_ids=sorted(corrupt) if feedback == "corrupted" else [],
        cost=engine.ledger.summary(start),
        cost_events=engine.ledger.since(start),
    )
    job.save(key, result)
    return result


def transfer_unit(
    engine,
    dataset,
    support,
    query,
    producer,
    history,
    source_retriever,
    source_labels,
    student_seed,
    job,
    key,
    sample_k=None,
    oracle=False,
):
    cached = job.cached(key)
    if cached is not None:
        return cached
    start = engine.ledger.mark()
    engine.load_file(producer["path"])
    contexts = source_retriever.contexts(support, source_labels) if history else None
    if oracle:
        labels = dataset.gold.get(support, "oracle_support")
        proposals = None
        samples = None
    else:
        proposals = engine.predict(support, contexts, count_output=sample_k is None)
        labels = [x["prediction"] for x in proposals]
        samples = None
        if sample_k:
            labels, samples = sampled_labels(proposals, sample_k, student_seed)
            engine.ledger.events.append(
                dict(
                    kind="producer_sampling",
                    samples=len(support) * sample_k,
                    output_tokens=len(support) * sample_k,
                    wall_seconds=0.0,
                    note="Samples from the constrained single-token categorical distribution; no extra forward for one-token samples",
                )
            )
    teacher_cost = engine.ledger.summary(start)
    # Frozen context prediction and student update consume the identical label bank.
    retriever = Retriever(engine, dataset.root, support)
    context = retriever.contexts(query, labels)
    with engine.frozen():
        frozen = engine.predict(query, context)
    frozen_rows = score_records(frozen, query, dataset.gold, "evaluation")
    context_cost = engine.ledger.summary(start)
    checkpoint_dir = (
        job.path / "transfer_attempts" / fingerprint(key) / str(time.time_ns())
    )
    fit = student_curve(
        engine,
        support,
        labels,
        query,
        dataset.gold,
        student_seed,
        checkpoint_dir=checkpoint_dir,
    )
    result = dict(
        key=key,
        support_identities=[x.identity for x in support],
        support_labels=labels,
        producer_proposals=proposals,
        sampled_candidates=samples,
        history=history,
        privileged_oracle=oracle,
        frozen_context_records=frozen_rows,
        frozen_context_metrics=metrics(frozen_rows),
        fit=fit,
        producer_cost=teacher_cost,
        context_cost=context_cost,
        cost=engine.ledger.summary(start),
        cost_events=engine.ledger.since(start),
    )
    job.save(key, result)
    return result


def run_e5(root, modality, value, feedback, device="cuda:0"):
    from .runtime import protocol

    cfg, _ = protocol(root)
    if (
        value not in cfg["evolution_seeds"]
        or feedback not in cfg["evolution"]["feedback"]
    ):
        raise ProtocolError("Unfrozen seed/feedback")
    dataset = Dataset(root, modality)
    manifest = verify_assets(root, modality)
    admission = require_admission(root, modality, dataset, manifest)
    level = admission["level"]
    bound = binding(
        root,
        "e5a",
        modality=modality,
        seed=value,
        feedback=feedback,
        data_sha256=dataset.sha,
        admission_sha256=fingerprint(admission),
        model_manifest_sha256=fingerprint(manifest),
    )
    with Job(root, "e5a_" + modality + "_" + str(value) + "_" + feedback, bound) as job:
        engine = AnswerEngine(manifest, cfg, modality, device)
        write(job.path / "official_backend.json", engine.backend)
        job.ledgers.append(engine.ledger)
        evolution = evolve(engine, dataset, level, value, feedback, job)
        source = dataset.select("producer_evolution", level)
        source_labels = dataset.gold.get(source, "source")
        source_retriever = Retriever(engine, root, source)
        expected = []
        for group in ["same_family", "new_family"]:
            for episode in range(8):
                support, query = dataset.episode(group, episode, level)
                student_seed = value * 100 + episode
                # Frozen no-update prediction is independently saved once per query cohort.
                basekey = dict(stage="no_update", group=group, episode=episode)
                if job.cached(basekey) is None:
                    mark = engine.ledger.mark()
                    with engine.frozen():
                        prediction = engine.predict(query)
                    job.save(
                        basekey,
                        dict(
                            records=score_records(
                                prediction, query, dataset.gold, "evaluation"
                            ),
                            cost=engine.ledger.summary(mark),
                        ),
                    )
                expected.append(basekey)
                for producer in evolution["checkpoints"]:
                    for history in [False, True]:
                        key = dict(
                            stage="transfer",
                            group=group,
                            episode=episode,
                            producer_step=producer["step"],
                            history=history,
                            reference="argmax",
                        )
                        transfer_unit(
                            engine,
                            dataset,
                            support,
                            query,
                            producer,
                            history,
                            source_retriever,
                            source_labels,
                            student_seed,
                            job,
                            key,
                        )
                        expected.append(key)
                        job.event(dict(**key, event="transfer_complete"))
                initial = evolution["checkpoints"][0]
                for k in [1, 2, 4]:
                    key = dict(
                        stage="transfer",
                        group=group,
                        episode=episode,
                        producer_step=0,
                        history=False,
                        reference="sample" + str(k),
                    )
                    transfer_unit(
                        engine,
                        dataset,
                        support,
                        query,
                        initial,
                        False,
                        source_retriever,
                        source_labels,
                        student_seed,
                        job,
                        key,
                        sample_k=k,
                    )
                    expected.append(key)
                key = dict(
                    stage="transfer",
                    group=group,
                    episode=episode,
                    producer_step=0,
                    history=False,
                    reference="oracle",
                )
                transfer_unit(
                    engine,
                    dataset,
                    support,
                    query,
                    initial,
                    False,
                    source_retriever,
                    source_labels,
                    student_seed,
                    job,
                    key,
                    oracle=True,
                )
                expected.append(key)
        for key in expected:
            if job.cached(key) is None:
                raise ProtocolError("Incomplete E5A unit: " + str(key))
        write(
            job.path / "completion.json",
            dict(
                expected_units=len(expected) + 1,
                transfer_units=224,
                no_update_units=16,
                evolution_units=1,
                unit_keys=expected,
                seed=value,
                feedback=feedback,
                modality=modality,
                level=level,
                selected_reference=admission["selected_reference"],
                student_steps=cfg['transfer']['steps'],
                student_checkpoints=cfg['transfer']['checkpoints'],
                all_cost=engine.ledger.summary(),
                cost_events=engine.ledger.events,
                admission_sha256=fingerprint(admission),
                negative_outcomes_retained=True,
            ),
        )
        return dict(status="complete", job=str(job.path), units=len(expected) + 1)
