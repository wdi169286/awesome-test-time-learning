"""Fail closed on unsupported scientific settings and incomplete unit matrices."""
from itertools import product
from .core import digest


def validate_protocol(cfg):
    if len(cfg["seeds"]) != 3 or len(set(cfg["seeds"])) != 3:
        raise ValueError("Three independent registered seeds are required")
    if cfg["optimizer"]["batch"] != 4 or cfg["optimizer"]["steps"] != 32:
        raise ValueError("Unsupported optimizer schedule")
    if cfg["A"]["episodes"] != 8 or cfg["A"]["support"] != 16 or cfg["A"]["query"] != 32:
        raise ValueError("Unsupported evidence factorial")
    if cfg["B"]["rounds"] != 4 or cfg["B"]["source_total"] != 512 or cfg["B"]["steps_per_round"] != 32:
        raise ValueError("Unsupported recursion schedule")
    if cfg["B"]["episodes_per_group"] != 4 or cfg["B"]["support"] != 16 or cfg["B"]["query"] != 32:
        raise ValueError("Unsupported transfer layout")
    if cfg["optimizer"]["lora_dropout"] != 0 or cfg["statistics"]["sd_ddof"] != 1:
        raise ValueError("Reset replay or SD convention changed")
    if cfg["B"]["sampling_temperature"] != 1.0 or cfg["B"]["candidates"] != 4 or cfg["B"]["corruption_fraction"] != .25:
        raise ValueError("Source evidence generation changed")
    if cfg["A"]["steps"] != [0, 8, 32] or cfg["B"]["student_steps"] != [0, 8, 32]:
        raise ValueError("Undeclared student budget")
    if cfg["B"]["probe_conditions"] != [[0, False], [0, True], [32, False], [64, False], [128, False], [128, True]]:
        raise ValueError("Unsupported producer/history crossing")
    if cfg["admission"]["positive_update_gain_required"] or cfg["B"]["query_feedback"]:
        raise ValueError("Outcome selection or query supervision is forbidden")
    return True


def expected_keys(study, cfg):
    if study == "A":
        return [dict(stage="frozen", episode=e) for e in range(8)] + [dict(stage="quality", episode=e, quality=q) for e, q in product(range(8), cfg["A"]["qualities"])]
    return ([dict(stage="producer_checkpoint", step=s) for s in [0, 32, 64, 96, 128]]
            + [dict(stage="round", round=r) for r in range(1, 5)]
            + [dict(stage="transfer", episode=e, group="same" if e < 4 else "new", producer_step=s, history=h)
               for e in range(8) for s, h in cfg["B"]["probe_conditions"]])


def complete_units(study, cfg, units):
    actual = [digest(row["key"]) for row in units]
    required = {digest(key) for key in expected_keys(study, cfg)}
    return len(actual) == len(set(actual)) and set(actual) == required
