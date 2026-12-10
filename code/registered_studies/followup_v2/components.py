"""Full-budget production-path checks on separate engineering fixture identities.

These are implementation tests. Their synthetic outcomes are never admitted as
E5A results, model-selection evidence or substitutes for the frozen VSR cohort.
"""

import hashlib
import random
from pathlib import Path

from .assets import verify_assets
from .data import Dataset, Gold, Task
from .model import AnswerEngine
from .retrieval import Retriever
from .runtime import Job, ProtocolError, binding, fingerprint, protocol, write
from .study import evolve, transfer_unit


def fixture(root, modality):
    from .tasks import arithmetic, digest
    from PIL import Image, ImageDraw

    root = Path(root)
    directory = root / "component_fixtures" / modality
    directory.mkdir(parents=True, exist_ok=True)
    frozen = Dataset(root, modality)
    forbidden = {x.identity for x in frozen.tasks}
    rng = random.Random(7501)
    tasks, gold = [], []
    used = set(forbidden)
    for phase, n in [("producer_evolution", 512), ("development", 128)]:
        for i in range(n):
            if modality == "language":
                while True:
                    item = arithmetic(rng, 4)
                    identity = digest(
                        {"family": "arithmetic", "problem": item["problem"]}
                    )
                    if identity not in used:
                        break
                target = i % 4
                choices = item["distractors"]
                rng.shuffle(choices)
                choices.insert(target, item["answer"])
                prompt = (
                    item["prompt"]
                    + "\n"
                    + "\n".join(
                        chr(65 + j) + ": " + value for j, value in enumerate(choices)
                    )
                    + "\nAnswer with exactly one letter."
                )
                image = None
            else:
                target = i % 2
                while True:
                    picture = Image.new("RGB", (224, 224), (240, 240, 240))
                    draw = ImageDraw.Draw(picture)
                    xs = [rng.randint(25, 85), rng.randint(135, 195)]
                    if not target:
                        xs.reverse()
                    red_y, blue_y = rng.randint(25, 195), rng.randint(25, 195)
                    radius = rng.randint(8, 20)
                    draw.ellipse(
                        (
                            xs[0] - radius,
                            red_y - radius,
                            xs[0] + radius,
                            red_y + radius,
                        ),
                        fill="red",
                    )
                    draw.rectangle(
                        (
                            xs[1] - radius,
                            blue_y - radius,
                            xs[1] + radius,
                            blue_y + radius,
                        ),
                        fill="blue",
                    )
                    identity = hashlib.sha256(picture.tobytes()).hexdigest()
                    if identity not in used:
                        break
                image = str(directory / (identity + ".png"))
                if not Path(image).exists():
                    picture.save(image)
                choices = ["false", "true"]
                prompt = "Is the red object to the left of the blue object?\nA: false\nB: true\nAnswer with exactly one letter."
            used.add(identity)
            tasks.append(
                Task(
                    identity,
                    "engineering_fixture",
                    phase,
                    None,
                    None,
                    prompt,
                    image,
                    tuple(choices),
                )
            )
            gold.append({"identity": identity, "target": target})
    dataset = object.__new__(Dataset)
    dataset.root = directory
    dataset.modality = modality
    dataset.tasks = tasks
    dataset.gold = Gold(tasks, gold)
    dataset.sha = fingerprint([t.public() for t in tasks])
    write(
        directory / "manifest.json",
        {
            "fixture_only": True,
            "rows": 640,
            "data_seed": 7501,
            "formal_identity_overlap": 0,
            "sha256": dataset.sha,
        },
    )
    return dataset


def validate_components(root, modality, device="cuda:0"):
    cfg, _ = protocol(root)
    manifest = verify_assets(root, modality)
    dataset = fixture(root, modality)
    bound = binding(
        root, "component_validation", modality=modality, fixture_sha256=dataset.sha
    )
    with Job(root, "component_validation_" + modality, bound) as job:
        engine = AnswerEngine(manifest, cfg, modality, device)
        write(job.path / "official_backend.json", engine.backend)
        job.ledgers.append(engine.ledger)
        evolution = evolve(engine, dataset, None, 7501, "verified", job)
        source = dataset.select("producer_evolution")
        labels = dataset.gold.get(source, "source")
        retriever = Retriever(engine, dataset.root, source)
        support, query = dataset.development()
        support = support[: 32 if modality == "language" else 16]
        query = query[: 64 if modality == "language" else 32]
        cases = [
            (0, False, "argmax"),
            (128, False, "argmax"),
            (0, True, "argmax"),
            (128, True, "argmax"),
        ]
        cases += [(0, False, "sample" + str(k)) for k in [1, 2, 4]] + [
            (0, False, "oracle")
        ]
        checked = 0
        for step, history, reference in cases:
            producer = next(p for p in evolution["checkpoints"] if p["step"] == step)
            key = {
                "stage": "fixture_transfer",
                "producer_step": step,
                "history": history,
                "reference": reference,
            }
            unit = transfer_unit(
                engine,
                dataset,
                support,
                query,
                producer,
                history,
                retriever,
                labels,
                7502,
                job,
                key,
                sample_k=int(reference[-1]) if reference.startswith("sample") else None,
                oracle=reference == "oracle",
            )
            if len(unit["fit"]["updates"]) != cfg['transfer']['steps']:
                raise ProtocolError("Incomplete component update")
            for point in unit["fit"]["curve"]:
                engine.load_file(point["checkpoint"]["path"])
                checked += 1
        result = {
            "status": "passed",
            "implementation_test_only": True,
            "modality": modality,
            "producer_steps": 128,
            "producer_checkpoints": 5,
            "reference_conditions": 8,
            "student_steps_per_condition": cfg['transfer']['steps'],
            "student_checkpoint_roundtrips": checked,
            "formal_identity_overlap": 0,
            "protected_predictions": 0,
            "not_a_competence_admission": True,
            "cost": engine.ledger.summary(),
        }
        write(job.path / "validation.json", result)
        return result
