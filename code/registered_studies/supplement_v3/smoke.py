"""Source-only official-backend checks before any protected prediction."""
from pathlib import Path
import numpy as np

from .backend import contexts_all, load_engine
from .core import digest, read, write
from .data import Dataset


def smoke(root, cfg, modality, device):
    from followup_v2.model import state_hash
    data = Dataset(root, modality)
    support, query = data.development("A")
    support, query = support[:16], query[:4]
    labels = data.labels(support, "development")
    engine = load_engine(root, cfg, modality, cfg["optimizer"]["lr_grid"][0], device)
    initial = engine.reset(8151)
    initial_hash = state_hash(initial)
    with engine.frozen():
        baseline = engine.predict(query)
        contextual = engine.predict(query[:1], contexts_all(support, labels, query[:1]))
    optimizer = engine.optimizer()
    update = engine.train_step(support[:4], labels[:4], optimizer)
    changed = state_hash(engine.adapter_state())
    if changed == initial_hash or not np.isfinite([update["loss"], update["gradient_norm"]]).all():
        raise ValueError("Official update did not produce a finite nonzero adapter change")
    with engine.frozen():
        after = engine.predict(query)
    np.testing.assert_allclose([r["probabilities"] for r in baseline], [r["probabilities"] for r in after], atol=1e-7, rtol=0)
    if state_hash(engine.reset(8151)) != initial_hash:
        raise ValueError("Official adapter reset is not exact")
    engine.assert_frozen()
    report = dict(status="passed", modality=modality, source_development_only=True, protected_predictions=0,
                  initial_state_sha256=initial_hash, updated_state_sha256=changed, update=update,
                  full_context_examples=16, baseline=baseline, contextual=contextual, backend=engine.backend,
                  protocol_sha256=digest(cfg), data_sha256=data.sha, cost=engine.ledger.summary())
    write(Path(root) / "validation" / ("official_smoke_" + modality + ".json"), report)
    return report
