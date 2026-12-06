"""Real-model numerical/gradient/reset checks and complete run audits."""

from pathlib import Path

import numpy as np
import torch

from .assets import verify_assets
from .data import Dataset
from .model import AnswerEngine, state_hash
from .runtime import (
    ProtocolError,
    binding,
    file_hash,
    protocol,
    read,
    write,
)


def smoke(root, modality, device="cuda:0"):
    cfg, ph = protocol(root)
    manifest = verify_assets(root, modality)
    dataset = Dataset(root, modality)
    support, query = dataset.development(2 if modality == "language" else None)
    items = support[:4]
    labels = dataset.gold.get(items, "development")
    engine = AnswerEngine(manifest, cfg, modality, device)
    initial = engine.reset(7101)
    with engine.frozen():
        base = engine.predict(items)
    enabled = engine.predict(items)
    if not np.array_equal(
        [r["probabilities"] for r in base], [r["probabilities"] for r in enabled]
    ):
        raise ProtocolError("Zero LoRA changes frozen probabilities")
    # Compare the optimized last-position projection with the official full forward.
    inputs, _ = engine.inputs(items[:1])
    target = engine.tokens[labels[0]]
    with torch.no_grad():
        fast, _ = engine._forward(inputs)
        official = (
            engine.model(**inputs, use_cache=False, return_dict=True)
            .logits[:, -1, :]
            .float()
        )
    torch.testing.assert_close(fast, official, atol=0.03, rtol=0.005)
    fast_loss = torch.nn.functional.cross_entropy(
        fast, torch.tensor([target], device=engine.device)
    )
    augmented = {k: v for k, v in inputs.items()}
    augmented["input_ids"] = torch.cat(
        [inputs["input_ids"], torch.tensor([[target]], device=engine.device)], 1
    )
    augmented["attention_mask"] = torch.cat(
        [
            inputs["attention_mask"],
            torch.ones(
                (1, 1), device=engine.device, dtype=inputs["attention_mask"].dtype
            ),
        ],
        1,
    )
    gold = torch.full_like(augmented["input_ids"], -100)
    gold[:, -1] = target
    with torch.no_grad():
        official_loss = engine.model(
            **augmented, labels=gold, use_cache=False, return_dict=True
        ).loss.float()
    torch.testing.assert_close(fast_loss, official_loss, atol=0.04, rtol=0.01)
    # Check the training gradient, not merely an inference/loss coincidence.
    gradients=[]
    for optimized in [True,False]:
        engine.model.zero_grad(set_to_none=True)
        logits=(engine._forward(inputs)[0] if optimized else
                engine.model(**inputs,use_cache=False,return_dict=True).logits[:,-1,:].float())
        loss=torch.nn.functional.cross_entropy(logits,torch.tensor([target],device=engine.device))
        loss.backward()
        gradients.append(torch.cat([p.grad.detach().float().cpu().flatten()
                                    for p in engine.params if p.grad is not None]))
        del logits,loss
    if gradients[0].shape!=gradients[1].shape or gradients[0].norm()<=0:
        raise ProtocolError('Official training gradients are missing')
    gradient_cosine=float(torch.nn.functional.cosine_similarity(gradients[0],gradients[1],dim=0))
    gradient_relative_error=float((gradients[0]-gradients[1]).norm()/gradients[1].norm())
    if gradient_cosine<0.99 or gradient_relative_error>0.05:
        raise ProtocolError('Optimized answer gradient differs from official full forward')
    del gradients
    engine.model.zero_grad(set_to_none=True)
    try:
        engine.train_step(items,[-1]*4,engine.optimizer())
    except ProtocolError:
        pass
    else:
        raise ProtocolError('Negative training labels accepted')
    optimizer = engine.optimizer()
    update = engine.train_step(items, labels, optimizer)
    changed = engine.adapter_state()
    delta = sum(float((changed[k] - initial[k]).square().sum()) for k in initial) ** 0.5
    if delta <= 1e-8 or update["gradient_norm"] <= 0:
        raise ProtocolError("No real adapter update")
    for state in optimizer.state.values():
        for name, value in state.items():
            if name in ["exp_avg", "exp_avg_sq"] and value.dtype != torch.float32:
                raise ProtocolError("Adam state is not FP32")
    engine.load(initial)
    if state_hash(engine.adapter_state()) != state_hash(initial):
        raise ProtocolError("Reset is not exact")
    restored = engine.predict(items)
    if not np.array_equal(
        [r["probabilities"] for r in base], [r["probabilities"] for r in restored]
    ):
        raise ProtocolError("Restored predictions differ")
    context = [[(support[1], dataset.gold.get([support[1]], "development")[0])]]
    with engine.frozen():
        multi = engine.predict([query[0]], context)
    if not np.isfinite(multi[0]["probabilities"]).all():
        raise ProtocolError("Multimodal context not finite")
    feature = engine.predict(items[:1], features=True)[0]["feature"]
    if not np.isclose(np.linalg.norm(feature), 1, atol=1e-5):
        raise ProtocolError("Frozen retrieval representation not normalized")
    engine.assert_frozen()
    result = dict(
        status="passed",
        official_backend=engine.backend,
        modality=modality,
        protocol_sha256=ph,
        binding=binding(root, "smoke", modality=modality, data_sha256=dataset.sha),
        zero_adapter_parity=True,
        official_full_forward_parity=True,
        official_answer_loss_parity=True,
        official_gradient_cosine=gradient_cosine,
        official_gradient_relative_error=gradient_relative_error,
        invalid_training_label_rejected=True,
        nonzero_gradient=True,
        adapter_delta_l2=delta,
        fp32_optimizer=True,
        exact_reset=True,
        context_forward=True,
        hidden_retrieval=True,
        protected_predictions=0,
        cost=engine.ledger.summary(),
        cost_events=engine.ledger.events,
    )
    write(Path(root) / "validation" / ("smoke_" + modality + ".json"), result)
    return {k: v for k, v in result.items() if k not in ["cost_events", "binding"]}


def audit(root):
    from .analysis import load_job

    cfg, ph = protocol(root)
    result = dict(protocol_sha256=ph, jobs={}, admission={}, formal_complete=True)
    for modality in cfg.get('required_modalities',['language', 'vision']):
        p = Path(root) / "runs" / ("admission_" + modality) / "admission.json"
        result["admission"][modality] = read(p)["status"] if p.exists() else "not_run"
        for value in cfg["evolution_seeds"]:
            for feedback in cfg["evolution"]["feedback"]:
                name = "e5a_" + modality + "_" + str(value) + "_" + feedback
                job = load_job(root, name)
                if job is None:
                    result["jobs"][name] = "incomplete"
                    result["formal_complete"] = False
                    continue
                if len(job["units"]) != 241:
                    raise ProtocolError("Wrong total declared units")
                dataset = Dataset(root, modality)
                for unit in job["units"].values():
                    if "fit" in unit:
                        fit = unit["fit"]
                        key = unit["key"]
                        support, query = dataset.episode(
                            key["group"], key["episode"], job["completion"]["level"]
                        )
                        if unit["support_identities"] != [x.identity for x in support]:
                            raise ProtocolError("Transfer support cohort changed")
                        if unit["privileged_oracle"] != (key["reference"] == "oracle"):
                            raise ProtocolError("Oracle information not isolated")
                        if len(fit["updates"]) != cfg['transfer']['steps'] or [
                            x["step"] for x in fit["curve"]
                        ] != cfg['transfer']['checkpoints']:
                            raise ProtocolError("Missing learner steps/checkpoints")
                        for point in fit["curve"]:
                            checkpoint = point.get("checkpoint")
                            if (
                                not checkpoint
                                or file_hash(checkpoint["path"]) != checkpoint["sha256"]
                            ):
                                raise ProtocolError(
                                    "Missing or changed saved student adapter"
                                )
                            expected = 64 if modality == "language" else 32
                            if len(point["records"]) != expected:
                                raise ProtocolError("Missing query records")
                            if [x["identity"] for x in point["records"]] != [
                                x.identity for x in query
                            ]:
                                raise ProtocolError("Protected query identities differ")
                            targets = dataset.gold.get(query, "evaluation")
                            if [x["target"] for x in point["records"]] != targets:
                                raise ProtocolError("Evaluation gold differs")
                            if not all(
                                np.isfinite(r["probabilities"]).all()
                                for r in point["records"]
                            ):
                                raise ProtocolError("Nonfinite endpoint")
                    if "checkpoints" in unit:
                        for point in unit["checkpoints"]:
                            if file_hash(point["path"]) != point["sha256"]:
                                raise ProtocolError("Producer checkpoint changed")
                        if [x["step"] for x in unit["checkpoints"]] != [
                            0,
                            32,
                            64,
                            96,
                            128,
                        ] or len(unit["updates"]) != 128:
                            raise ProtocolError("Missing producer steps")
                        expected = 128 if feedback == "corrupted" else 0
                        if len(unit["corrupted_ids"]) != expected:
                            raise ProtocolError("Corruption scope differs")
                result["jobs"][name] = "passed"
    e4 = load_job(root, "e4_context")
    result["jobs"]["e4_context"] = "complete" if e4 else "incomplete"
    if not e4 and cfg.get('require_e4_here',False):
        result["formal_complete"] = False
    result["status"] = (
        "passed_complete_cohort"
        if result["formal_complete"]
        else "implementation_available_formal_cohorts_incomplete"
    )
    write(Path(root) / "analysis/integrity_audit.json", result)
    return result
