"""Check gold-query scoring and decompose the AG News permuted-support result."""
from pathlib import Path
import json
import math
import statistics

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def analyze():
    data = ROOT / "results/raw/registered"
    paired, checked = [], 0
    for mode in ("language", "vision"):
        gold = {r["identity"]: r["target"] for r in map(
            json.loads, (data / "prepared" / mode / "gold.jsonl").read_text(encoding="utf-8").splitlines())}
        for folder in sorted((data / "runs").glob("A_" + mode + "_*")):
            seed = read(folder / "binding.json")["seed"]
            for path in sorted((folder / "units").glob("*.json")):
                unit = read(path)
                payload = unit["payload"]
                groups = ([payload["records"]] if unit["key"]["stage"] == "frozen" else
                          list(payload["frozen_arms"].values()) + [p["records"] for p in payload["curve"]])
                for rows in groups:
                    for row in rows:
                        probabilities = row["probabilities"]
                        assert row["target"] == gold[row["identity"]]
                        assert len(probabilities) == (4 if mode == "language" else 2)
                        assert all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities)
                        assert abs(sum(probabilities) - 1) < 1e-6
                        assert row["prediction"] == max(range(len(probabilities)), key=probabilities.__getitem__)
                        assert row["correct"] == int(row["prediction"] == row["target"])
                        assert abs(row["nll"] + math.log(max(probabilities[row["target"]], 1e-30))) < 1e-12
                        checked += 1
                if mode == "language" and unit["key"].get("quality") == "misleading":
                    updated = next(p["records"] for p in payload["curve"]
                                   if p["arm"] == "update_context" and p["step"] == 32)
                    context = {r["identity"]: r for r in payload["frozen_arms"]["context_all"]}
                    assert {r["identity"] for r in updated} == context.keys()
                    for row in updated:
                        before = context[row["identity"]]
                        assert before["target"] == row["target"]
                        paired.append(dict(seed=seed, episode=row["episode"], identity=row["identity"],
                                           before=before["correct"], after=row["correct"],
                                           nll_before=before["nll"], nll_after=row["nll"],
                                           change=row["nll"] - before["nll"]))
    assert checked == 50688 and len(paired) == 768
    transitions = {}
    for name, select in [
        ("all", lambda r: True),
        ("wrong_to_wrong", lambda r: not r["before"] and not r["after"]),
        ("wrong_to_correct", lambda r: not r["before"] and r["after"]),
        ("correct_to_wrong", lambda r: r["before"] and not r["after"]),
        ("correct_to_correct", lambda r: r["before"] and r["after"]),
    ]:
        rows = [r for r in paired if select(r)]
        transitions[name] = dict(
            count=len(rows), fraction=len(rows) / len(paired),
            nll_before=statistics.fmean(r["nll_before"] for r in rows),
            nll_after=statistics.fmean(r["nll_after"] for r in rows),
            mean_nll_change=statistics.fmean(r["change"] for r in rows),
            contribution_to_overall_nll_change=sum(r["change"] for r in rows) / len(paired))
    by_seed = []
    for seed in (8201, 8202, 8203):
        rows = [r for r in paired if r["seed"] == seed]
        assert len(rows) == 256
        by_seed.append(dict(seed=seed, before=statistics.fmean(r["before"] for r in rows),
                            after=statistics.fmean(r["after"] for r in rows),
                            nll_before=statistics.fmean(r["nll_before"] for r in rows),
                            nll_after=statistics.fmean(r["nll_after"] for r in rows),
                            delta_nll=statistics.fmean(r["change"] for r in rows),
                            delta_accuracy=100 * statistics.fmean(r["after"] - r["before"] for r in rows)))
    return dict(status="passed", query_records_checked=checked,
                scoring="negative log of gold-query probability, normalized over identical declared answer tokens",
                paired_permuted_language_predictions=len(paired),
                nll_change=dict(mean=statistics.fmean(r["delta_nll"] for r in by_seed),
                                sd=statistics.stdev(r["delta_nll"] for r in by_seed)),
                accuracy_change_pp=dict(mean=statistics.fmean(r["delta_accuracy"] for r in by_seed),
                                        sd=statistics.stdev(r["delta_accuracy"] for r in by_seed)),
                transition_decomposition=transitions, seed_statistics=by_seed)


if __name__ == "__main__":
    result = analyze()
    expected = read(ROOT / "results/reliability/nll_diagnostic.json")
    assert result == expected
    print(json.dumps(result, indent=2))
