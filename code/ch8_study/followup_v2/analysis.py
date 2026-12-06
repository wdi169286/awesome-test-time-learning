"""Complete-cohort analysis, paired effects, CSV/LaTeX exports and measured figures."""

import collections
import csv
import json
from pathlib import Path

import numpy as np

from .metrics import metrics, paired_effect, paired_hierarchy
from .runtime import ProtocolError, file_hash, fingerprint, protocol, read, write


def load_job(root, name):
    path = Path(root) / "runs" / name
    if (
        not (path / "status.json").exists()
        or read(path / "status.json")["state"] != "complete"
    ):
        return None
    if not (path / "completion.json").exists():
        return None
    tag = fingerprint(read(path / "binding.json"))
    units = {}
    if read(path / "binding.json")["protocol_sha256"] != protocol(root)[1]:
        raise ProtocolError("Result belongs to another protocol")
    for p in (path / "units").glob("*.json"):
        row = read(p)
        if (
            row["job_binding"] != tag
            or fingerprint(row["payload"]) != row["payload_sha256"]
        ):
            raise ProtocolError("Damaged result unit")
        key = json.dumps(row["key"], sort_keys=True)
        if key in units:
            raise ProtocolError("Duplicate complete unit")
        units[key] = row["payload"]
    return dict(
        path=path,
        units=units,
        completion=read(path / "completion.json"),
        binding=read(path / "binding.json"),
    )


def get(job, **key):
    k = json.dumps(key, sort_keys=True)
    if k not in job["units"]:
        raise ProtocolError("Missing declared result unit: " + k)
    return job["units"][k]


def transfer_rows(
    job,
    group,
    producer_step,
    history=False,
    reference="argmax",
    student_step=None,
    context=False,
):
    student_step=job['completion']['student_steps'] if student_step is None else student_step
    rows = []
    s = job["completion"]["seed"]
    for ep in range(8):
        unit = get(
            job,
            stage="transfer",
            group=group,
            episode=ep,
            producer_step=producer_step,
            history=history,
            reference=reference,
        )
        if context:
            records = unit["frozen_context_records"]
        else:
            records = next(
                x["records"] for x in unit["fit"]["curve"] if x["step"] == student_step
            )
        for row in records:
            rows.append(dict(row, seed=s, episode=ep))
    return rows


def base_rows(job, group):
    return [
        dict(row, seed=job["completion"]["seed"], episode=ep)
        for ep in range(8)
        for row in get(job, stage="no_update", group=group, episode=ep)["records"]
    ]


def equal_weight_metrics(rows):
    groups = collections.defaultdict(list)
    for row in rows:
        groups[(row["seed"], row["family"], row["episode"])].append(row)
    values = {k: metrics(v) for k, v in groups.items()}
    seed_family = collections.defaultdict(list)
    for (s, f, ep), v in values.items():
        seed_family[s, f].append(v)
    keys = ["accuracy", "nll", "brier", "ece10"]
    per_seed = {}
    for s in sorted({x[0] for x in seed_family}):
        families = [
            np.mean([[v[k] for k in keys] for v in vs], axis=0)
            for (seed, f), vs in seed_family.items()
            if seed == s
        ]
        per_seed[s] = dict(
            zip(keys, map(float, np.mean(families, axis=0)), strict=True)
        )
    out = {k: float(np.mean([r[k] for r in per_seed.values()])) for k in keys}
    out.update(
        per_seed=per_seed,
        seed_sd_accuracy=float(
            np.std([r["accuracy"] for r in per_seed.values()], ddof=1)
        ),
        records=len(rows),
    )
    return out


def effect(a, b):
    return paired_hierarchy(paired_effect(a, b))


def fixed_rows(job, group):
    reference = job["completion"]["selected_reference"]
    if reference == "no_update":
        return base_rows(job, group)
    mode, label = reference.split("_", 1)
    if label not in ["argmax", "sample1", "sample2", "sample4"]:
        raise ProtocolError("Unregistered development reference")
    return transfer_rows(job, group, 0, reference=label, context=mode == "context")


def e5_summary(root, modality):
    cfg,_=protocol(root)
    seeds = cfg['evolution_seeds']
    jobs = {}
    for feedback in ["verified", "corrupted"]:
        for s in seeds:
            job = load_job(root, "e5a_" + modality + "_" + str(s) + "_" + feedback)
            if job is None:
                return None
            if job["completion"]["expected_units"] != 241 or len(job["units"]) != 241:
                raise ProtocolError("Incomplete E5A cohort")
            jobs[feedback, s] = job
    bindings = {job["binding"]["protocol_sha256"] for job in jobs.values()}
    sources = {job["binding"]["source_sha256"] for job in jobs.values()}
    if len(bindings) != 1 or len(sources) != 1:
        raise ProtocolError("Mixed protocols or implementation versions")
    output = []
    curves = []
    references = []
    long_rows = []
    for group in ["same_family", "new_family"]:
        arm_rows = {}
        for feedback in ["verified", "corrupted"]:
            base = sum([base_rows(jobs[feedback, s], group) for s in seeds], [])
            p0 = sum([transfer_rows(jobs[feedback, s], group, 0) for s in seeds], [])
            pt = sum([transfer_rows(jobs[feedback, s], group, 128) for s in seeds], [])
            context = sum(
                [
                    transfer_rows(jobs[feedback, s], group, 128, context=True)
                    for s in seeds
                ],
                [],
            )
            fixed = sum([fixed_rows(jobs[feedback, s], group) for s in seeds], [])
            arm_rows[feedback] = (p0, pt)
            output.append(
                dict(
                    modality=modality,
                    group=group,
                    feedback=feedback,
                    frozen=equal_weight_metrics(base),
                    initial_update=equal_weight_metrics(p0),
                    evolved_update=equal_weight_metrics(pt),
                    evolved_context=equal_weight_metrics(context),
                    fixed_reference=equal_weight_metrics(fixed),
                    reference_name=jobs[feedback, seeds[0]]["completion"][
                        "selected_reference"
                    ],
                    delta_E=effect(pt, p0),
                    update_minus_context=effect(pt, context),
                    update_minus_fixed=effect(pt, fixed),
                )
            )
            for step in [0, 32, 64, 96, 128]:
                for student_step in cfg['transfer']['checkpoints']:
                    current = sum(
                        [
                            transfer_rows(
                                jobs[feedback, s],
                                group,
                                step,
                                student_step=student_step,
                            )
                            for s in seeds
                        ],
                        [],
                    )
                    initial = sum(
                        [
                            transfer_rows(
                                jobs[feedback, s], group, 0, student_step=student_step
                            )
                            for s in seeds
                        ],
                        [],
                    )
                    cost = []
                    trans = []
                    for s in seeds:
                        for ep in range(8):
                            unit = get(
                                jobs[feedback, s],
                                stage="transfer",
                                group=group,
                                episode=ep,
                                producer_step=step,
                                history=False,
                                reference="argmax",
                            )
                            point = next(
                                x
                                for x in unit["fit"]["curve"]
                                if x["step"] == student_step
                            )
                            evo = get(
                                jobs[feedback, s],
                                stage="evolution",
                                seed=s,
                                feedback=feedback,
                            )
                            producer = next(
                                x for x in evo["checkpoints"] if x["step"] == step
                            )
                            cost.append(
                                dict(
                                    seed=s,
                                    episode=ep,
                                    producer=unit["producer_cost"],
                                    student=point["cost"],
                                    evolution=producer["cost"],
                                    evolution_amortization_episodes=16,
                                    interpretation="Measured diagnostic-inclusive component costs; use path_cost for deployment-only endpoint inference when available",
                                    path_cost=point.get("path_cost"),
                                )
                            )
                            if point["transitions"]:
                                trans.append(
                                    dict(seed=s, episode=ep, **point["transitions"])
                                )
                    curves.append(
                        dict(
                            modality=modality,
                            group=group,
                            feedback=feedback,
                            producer_step=step,
                            student_step=student_step,
                            metrics=equal_weight_metrics(current),
                            delta_E=effect(current, initial),
                            costs=cost,
                            error_transitions=trans,
                        )
                    )
            # Informed producer comparison is a separate predeclared memory/history control.
            informed0 = sum(
                [
                    transfer_rows(jobs[feedback, s], group, 0, history=True)
                    for s in seeds
                ],
                [],
            )
            informedT = sum(
                [
                    transfer_rows(jobs[feedback, s], group, 128, history=True)
                    for s in seeds
                ],
                [],
            )
            output[-1]["informed_delta_E"] = effect(informedT, informed0)
            output[-1]["initial_history_effect"] = effect(informed0, p0)
            output[-1]["evolved_history_effect"] = effect(informedT, pt)
            for reference in ["argmax", "sample1", "sample2", "sample4", "oracle"]:
                updated = sum(
                    [
                        transfer_rows(jobs[feedback, s], group, 0, reference=reference)
                        for s in seeds
                    ],
                    [],
                )
                reused = sum(
                    [
                        transfer_rows(
                            jobs[feedback, s],
                            group,
                            0,
                            reference=reference,
                            context=True,
                        )
                        for s in seeds
                    ],
                    [],
                )
                references.append(
                    dict(
                        group=group,
                        feedback=feedback,
                        reference=reference,
                        privileged=reference == "oracle",
                        updated=equal_weight_metrics(updated),
                        frozen_context=equal_weight_metrics(reused),
                        update_minus_context=effect(updated, reused),
                        update_minus_initial_argmax=effect(updated, p0),
                    )
                )
        # Direct paired difference of evidence-transfer effects, preserving all four arms.
        clean0, cleanT = arm_rows["verified"]
        bad0, badT = arm_rows["corrupted"]
        clean = paired_effect(cleanT, clean0)
        bad = paired_effect(badT, bad0)
        interaction = {
            s: {
                f: {
                    ep: (np.asarray(v) - np.asarray(bad[s][f][ep])).tolist()
                    for ep, v in es.items()
                }
                for f, es in fs.items()
            }
            for s, fs in clean.items()
        }
        for row in output:
            if row["group"] == group:
                row["feedback_interaction"] = paired_hierarchy(interaction)
    source = []
    for (feedback, s), job in jobs.items():
        evo = get(job, stage="evolution", seed=s, feedback=feedback)
        source += [
            dict(
                feedback=feedback,
                seed=s,
                step=x["step"],
                metrics=x["metrics"],
                cost=x["cost"],
                transitions=x["transitions"],
            )
            for x in evo["checkpoints"]
        ]
        for unit in job["units"].values():
            if "fit" not in unit:
                continue
            key = unit["key"]
            for point in unit["fit"]["curve"]:
                long_rows.append(
                    dict(
                        modality=modality,
                        seed=s,
                        feedback=feedback,
                        group=key["group"],
                        episode=key["episode"],
                        producer_step=key["producer_step"],
                        history=key["history"],
                        reference=key["reference"],
                        student_step=point["step"],
                        method="update",
                        **point["metrics"],
                        adapter_delta_l2=unit["fit"]["adapter_delta_l2"],
                        correction_rate=(
                            point["transitions"]["correction_rate"]
                            if point["transitions"]
                            else None
                        ),
                        regression_rate=(
                            point["transitions"]["regression_rate"]
                            if point["transitions"]
                            else None
                        ),
                        measured_unit_wall_seconds=point["cost"]["wall_seconds"],
                    )
                )
            long_rows.append(
                dict(
                    modality=modality,
                    seed=s,
                    feedback=feedback,
                    group=key["group"],
                    episode=key["episode"],
                    producer_step=key["producer_step"],
                    history=key["history"],
                    reference=key["reference"],
                    student_step=0,
                    method="frozen_context",
                    **unit["frozen_context_metrics"],
                    adapter_delta_l2=0.0,
                    correction_rate=None,
                    regression_rate=None,
                    measured_unit_wall_seconds=unit["context_cost"]["wall_seconds"],
                )
            )
    return dict(
        status="complete",
        student_steps=cfg['transfer']['steps'],
        rows=output,
        curves=curves,
        reference_frontiers=references,
        long_form=long_rows,
        source_competence=source,
        unit_files={str(job["path"]): len(job["units"]) for job in jobs.values()},
    )


def e4_summary(root):
    job = load_job(root, "e4_context")
    if job is None:
        return None
    if len(job["units"]) != 6 or job["completion"]["predictions"] != 768:
        raise ProtocolError("Incomplete E4 context result")
    result = []
    for split in ["fresh", "shift"]:
        rows = []
        for value in [6201, 6202, 6203]:
            unit = get(job, seed=value, split=split)
            rows.extend(
                dict(x, family="rendered_count", episode=0) for x in unit["records"]
            )
        contrasts = {}
        for field in [
            "old_updated_prediction",
            "old_memory_prediction",
            "old_frozen_prediction",
        ]:
            previous = [dict(r, correct=r[field] == r["target"]) for r in rows]
            contrasts["context_minus_" + field] = effect(rows, previous)
        result.append(
            dict(
                split=split,
                metrics=equal_weight_metrics(rows),
                contrasts=contrasts,
                costs=[
                    get(job, seed=s, split=split)["cost"] for s in [6201, 6202, 6203]
                ],
            )
        )
    return dict(status="complete", rows=result)


def export(root, result):
    base = Path(root) / "analysis"
    out = base / "cohorts" / fingerprint(result)[:16]
    out.mkdir(parents=True, exist_ok=True)
    write(out / "summary.json", result)
    write(
        base / "latest.json",
        dict(
            status=result["status"],
            directory=str(out),
            summary_sha256=file_hash(out / "summary.json"),
        ),
    )
    write(base / "summary.json", result)
    if result["e4_context"]:
        e4rows = []
        for row in result["e4_context"]["rows"]:
            for name, value in row["contrasts"].items():
                e4rows.append(
                    dict(
                        split=row["split"],
                        contrast=name,
                        context_accuracy=100 * row["metrics"]["accuracy"],
                        seed_sd=100 * row["metrics"]["seed_sd_accuracy"],
                        effect=100 * value["mean"],
                        ci_low=100 * value["ci95"][0],
                        ci_high=100 * value["ci95"][1],
                    )
                )
        with (out / "e4_context.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(e4rows[0]))
            w.writeheader()
            w.writerows(e4rows)
        lines = [
            r"\begin{tabular}{llrr}",
            r"\toprule",
            r"Split & Paired reference & Context accuracy & Difference [95\% CI] \\",
            r"\midrule",
        ]
        for row in e4rows:
            lines.append(
                f"{row['split']} & {row['contrast'].replace('_',' ')} & {row['context_accuracy']:.2f} & {row['effect']:+.2f} [{row['ci_low']:.2f},{row['ci_high']:.2f}]"
                + r" \\"
            )
        lines += [r"\bottomrule", r"\end{tabular}"]
        (out / "e4_context.tex").write_text("\n".join(lines) + "\n")
    rows = []
    for modality in ["language", "vision"]:
        data = result["e5a"].get(modality)
        if not data:
            continue
        with (out / ("e5a_" + modality + "_all_conditions.csv")).open(
            "w", newline=""
        ) as f:
            w = csv.DictWriter(f, fieldnames=list(data["long_form"][0]))
            w.writeheader()
            w.writerows(data["long_form"])
        for r in data["rows"]:
            rows.append(
                dict(
                    model=modality,
                    transfer=r["group"],
                    feedback=r["feedback"],
                    frozen_accuracy=100 * r["frozen"]["accuracy"],
                    initial_update_accuracy=100 * r["initial_update"]["accuracy"],
                    evolved_update_accuracy=100 * r["evolved_update"]["accuracy"],
                    evolved_seed_sd=100 * r["evolved_update"]["seed_sd_accuracy"],
                    delta_E=100 * r["delta_E"]["mean"],
                    ci_low=100 * r["delta_E"]["ci95"][0],
                    ci_high=100 * r["delta_E"]["ci95"][1],
                    fixed_reference=r["reference_name"],
                    fixed_accuracy=100 * r["fixed_reference"]["accuracy"],
                    update_minus_fixed=100 * r["update_minus_fixed"]["mean"],
                )
            )
    if rows:
        with (out / "e5a_main.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        lines = [
            r"\begin{tabular}{lllrrrrr}",
            r"\toprule",
            r"Model & Transfer & Feedback & Frozen & Initial & Evolved & $\Delta_E$ [95\% CI] & Fixed \\",
            r"\midrule",
        ]
        for r in rows:
            lines.append(
                f"{r['model']} & {r['transfer'].replace('_',' ')} & {r['feedback']} & {r['frozen_accuracy']:.2f} & {r['initial_update_accuracy']:.2f} & {r['evolved_update_accuracy']:.2f} & {r['delta_E']:+.2f} [{r['ci_low']:.2f},{r['ci_high']:.2f}] & {r['fixed_accuracy']:.2f}"
                + r" \\"
            )
        lines += [r"\bottomrule", r"\end{tabular}"]
        (out / "e5a_main.tex").write_text("\n".join(lines) + "\n")
        plot(out, result)


def plot(out, result):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for modality, data in result["e5a"].items():
        if not data:
            continue
        fig, axes = plt.subplots(1, 4, figsize=(13, 3.1), layout="constrained")
        for feedback, color in [("verified", "#246dad"), ("corrupted", "#b24938")]:
            for group, style in [("same_family", "-"), ("new_family", "--")]:
                cur = [
                    r
                    for r in data["curves"]
                    if r["feedback"] == feedback
                    and r["group"] == group
                    and r["student_step"] == data['student_steps']
                ]
                x = [r["producer_step"] for r in cur]
                y = [100 * r["delta_E"]["mean"] for r in cur]
                axes[1].plot(
                    x,
                    y,
                    style,
                    color=color,
                    label=feedback + " / " + group.replace("_", " "),
                )
                axes[1].fill_between(
                    x,
                    [100 * r["delta_E"]["ci95"][0] for r in cur],
                    [100 * r["delta_E"]["ci95"][1] for r in cur],
                    color=color,
                    alpha=0.10,
                )
                cost = [
                    np.mean(
                        [
                            v["producer"]["wall_seconds"]
                            + (
                                v["path_cost"]["training_and_checkpoint"][
                                    "wall_seconds"
                                ]
                                + v["path_cost"]["endpoint_evaluation"]["wall_seconds"]
                                if v["path_cost"]
                                else v["student"]["wall_seconds"]
                            )
                            + v["evolution"]["wall_seconds"] / 16
                            for v in r["costs"]
                        ]
                    )
                    for r in cur
                ]
                axes[3].plot(
                    cost,
                    [100 * r["metrics"]["accuracy"] for r in cur],
                    style,
                    color=color,
                )
            source = [r for r in data["source_competence"] if r["feedback"] == feedback]
            steps = [0, 32, 64, 96, 128]
            axes[0].plot(
                steps,
                [
                    100
                    * np.mean(
                        [r["metrics"]["accuracy"] for r in source if r["step"] == step]
                    )
                    for step in steps
                ],
                color=color,
                label=feedback,
            )
        for i, group in enumerate(["same_family", "new_family"]):
            row = next(
                r
                for r in data["rows"]
                if r["group"] == group and r["feedback"] == "verified"
            )
            e = row["feedback_interaction"]
            axes[2].vlines(i, 100 * e["ci95"][0], 100 * e["ci95"][1], color="#333333")
            axes[2].scatter(i, 100 * e["mean"], color="#333333")
        axes[0].set(
            title="(a) Source competence",
            xlabel="Producer steps",
            ylabel="Development accuracy (%)",
        )
        axes[1].set(
            title="(b) Later-learning benefit",
            xlabel="Producer steps",
            ylabel=r"$\Delta_E$ (points)",
        )
        axes[1].axhline(0, color="gray", lw=0.7)
        axes[2].set(
            title="(c) Feedback dependence",
            xticks=[0, 1],
            xticklabels=["Same family", "New family"],
            ylabel="Verified - corrupted effect (points)",
        )
        axes[2].axhline(0, color="gray", lw=0.7)
        axes[3].set(
            title="(d) Actual measured cost",
            xlabel="Seconds / episode (evolution / 16)",
            ylabel="Transfer accuracy (%)",
        )
        axes[0].legend(fontsize=7)
        axes[1].legend(fontsize=6)
        fig.suptitle(
            modality + "; paired descriptive intervals; one pretrained checkpoint"
        )
        fig.savefig(out / ("e5a_" + modality + ".pdf"))
        plt.close(fig)


def analyze(root, allow_incomplete=False):
    from .validation import audit

    audit(root)
    cfg, ph = protocol(root)
    e5 = {m: e5_summary(root, m) for m in cfg.get('required_modalities',['language', 'vision'])}
    e4 = e4_summary(root)
    missing = [m for m, v in e5.items() if v is None] + ([] if e4 or not cfg.get('require_e4_here',False) else ["e4_context"])
    if missing and not allow_incomplete:
        raise ProtocolError(
            "Complete-cohort export blocked; missing " + ",".join(missing)
        )
    result = dict(
        status="complete" if not missing else "incomplete_no_missing_cells_imputed",
        protocol_sha256=ph,
        e4_context=e4,
        e5a=e5,
        missing=missing,
        interpretation="E5A changes evidence producers with fixed U0. Neither controller evolution nor sustained RSI is identified. Negative outcomes are included; descriptive intervals are not equivalence tests.",
    )
    export(root, result)
    return dict(
        status=result["status"], missing=missing, output=str(Path(root) / "analysis")
    )
