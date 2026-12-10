"""Pinned public datasets, disjoint rosters and pre-inference image eligibility."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import re
import urllib.request
import time

from .core import digest, read, write


@dataclass(frozen=True)
class Task:
    identity: str
    family: str
    phase: str
    episode: int
    level: int | None
    prompt: str
    image: str | None
    choices: tuple

    def public(self):
        return asdict(self)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(repo, revision, filename, directory):
    target = Path(directory) / repo.replace("/", "--") / revision / filename
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(target.suffix + ".download")
        url = "https://huggingface.co/datasets/" + repo + "/resolve/" + revision + "/" + filename
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=60) as response, temp.open("wb") as out:
                    __import__("shutil").copyfileobj(response, out)
                break
            except (OSError, TimeoutError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
        temp.replace(target)
    return target


def text_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def canonical_text(text):
    return re.sub(r"\W+", " ", text.casefold()).strip()


def take_unique(candidates, used, count):
    chosen = []
    for row in candidates:
        if row["identity"] not in used:
            used.add(row["identity"])
            chosen.append(row)
            if len(chosen) == count:
                break
    if len(chosen) != count:
        raise ValueError("Insufficient disjoint language stratum")
    return chosen


def language_pools(root, cfg):
    import pyarrow.parquet as pq
    pools = defaultdict(list)
    origins = {}
    for name in ["ag_news", "trec"]:
        spec = cfg["datasets"][name]
        for split in ["train", "test"]:
            filename = "data/" + split + "-00000-of-00001.parquet" if name == "ag_news" else split + ".jsonl"
            path = download(spec["repo"], spec["revision"], filename, root / "downloads")
            origins[str(path)] = file_hash(path)
            rows = pq.read_table(path).to_pylist() if name == "ag_news" else text_rows(path)
            for row in rows:
                if name == "ag_news":
                    label = int(row["label"])
                else:
                    label = {"DESC": 0, "ENTY": 1, "HUM": 2, "LOC": 3}.get(row["label_coarse_original"])
                    if label is None:
                        continue
                identity = digest(["canonical-public-text", canonical_text(row["text"])])
                pools[name, split, label].append(dict(identity=identity, text=row["text"], label=label))
    return pools, origins


def language_prompt(row, dataset):
    taxonomy = ["world affairs", "sports", "business", "science and technology"] if dataset == "ag_news" else ["description or abstract concept", "entity", "person or group", "location"]
    task = "Classify this news report by its main topic." if dataset == "ag_news" else "Classify the information requested by this question."
    return task + "\n" + row["text"] + "\n" + "\n".join(chr(65 + i) + ". " + name for i, name in enumerate(taxonomy)) + "\nReturn exactly one answer letter."


def requests(cfg):
    """One specification of every row required by execution and analysis."""
    out = []
    for study in ["A", "B"]:
        out.append((study, "development", -1, 128, "same"))
        if study == "B":
            out.append((study, "source", -1, 512, "same"))
        count = cfg[study]["episodes"] if study == "A" else 2 * cfg[study]["episodes_per_group"]
        for episode in range(count):
            group = "same" if study == "A" or episode < cfg["B"]["episodes_per_group"] else "new"
            for phase, n in [("support", 16), ("query", 32)]:
                out.append((study, phase, episode, n, group))
    return out


def make_language(root, cfg):
    pools, origins = language_pools(root, cfg)
    used = set()
    rows, labels = [], []
    for study, phase, episode, n, group in requests(cfg):
        dataset = "trec" if group == "new" else "ag_news"
        split = "test" if phase == "query" else "train"
        for y in range(4):
            candidates = sorted(pools[dataset, split, y], key=lambda r: digest([cfg["data_seed"], r["identity"]]))
            chosen = take_unique(candidates, used, n // 4)
            for r in chosen:
                used.add(r["identity"])
                rows.append(dict(identity=r["identity"], family=dataset, phase=phase, episode=episode, level=None,
                                 prompt=language_prompt(r, dataset), image=None, choices=["A", "B", "C", "D"],
                                 study=study, group=group))
                labels.append(dict(identity=r["identity"], target=y))
    return rows, labels, dict(origins=origins, rejected=[], model_calls=0)


RELATIONS = {
    "horizontal": ["left of", "right of", "at the left side of", "at the right side of"],
    "vertical": ["above", "below", "beneath", "under", "over", "on", "on top of"],
    "depth": ["behind", "in front of", "at the back of", "ahead of"],
    "containment": ["in", "inside", "contains", "within", "enclosed by", "outside", "surrounding"],
}


def make_vision(root, cfg, legacy):
    from followup_v2.assets import download_image
    spec = cfg["datasets"]["vsr"]
    relations_by_family = dict(RELATIONS, contact=cfg["vision_split"]["contact_relations"])
    origins, pools = {}, defaultdict(list)
    for split in ["train", "dev", "test"]:
        path = download(spec["repo"], spec["revision"], split + ".jsonl", root / "downloads")
        origins[str(path)] = file_hash(path)
        for r in text_rows(path):
            family = next((f for f, relations in relations_by_family.items() if r["relation"].strip().casefold() in relations), None)
            if family is not None:
                pools[family, int(r["label"])].append(dict(r, family=family))
    legacy_audit = read(Path(legacy) / "assets/vision_image_audit.json")
    legacy_images = legacy_audit["images"]
    forbidden = {r["image"] for r in legacy_images}
    prior = [(r["sha256"], int(r["phash"], 16)) for r in legacy_images]
    rejected = []
    image_dir = root / "source_images"
    image_dir.mkdir(exist_ok=True)
    for attempt in range(12):
        selected, used = [], set(forbidden)
        for study, phase, episode, n, group in requests(cfg):
            if study == "A" and episode >= 0:
                family = cfg["vision_split"]["adaptation_families"][episode % 4]
                families = [family]
            elif study == "B" and episode >= 0:
                families = [cfg["vision_split"]["source_families"], cfg["vision_split"]["new_families"]][int(group == "new")]
                families = [families[episode % 2]]
            else:
                families = cfg["vision_split"]["source_families"]
            for family in families:
                for label in [0, 1]:
                    candidates = sorted(pools[family, label], key=lambda r: digest([cfg["data_seed"], r["image"], r["caption"]]))
                    found = []
                    for r in candidates:
                        if r["image"] not in used:
                            used.add(r["image"])
                            found.append(r)
                            if len(found) == n // (2 * len(families)):
                                break
                    if len(found) != n // (2 * len(families)):
                        raise ValueError("Insufficient image stratum before inference: " + family)
                    selected.extend(dict(r, study=study, phase=phase, episode=episode, group=group) for r in found)
        def acquire(r):
            try:
                return download_image(r, image_dir), None
            except Exception as error:
                return None, type(error).__name__ + ": " + str(error)
        write(root / "acquisition_roster.json", dict(attempt=attempt, rows=selected, workers=32, model_calls=0))
        with ThreadPoolExecutor(max_workers=32) as pool:
            acquired = list(pool.map(acquire, selected))
        bad, accepted = [], list(prior)
        for r, (image, error) in zip(selected, acquired, strict=True):
            reason = error
            if image is not None:
                phash = int(image["phash"], 16)
                if any(image["sha256"] == sha or (phash ^ other).bit_count() <= 4 for sha, other in accepted):
                    reason = "pre-inference exact or perceptual duplicate"
                else:
                    accepted.append((image["sha256"], phash))
            if reason:
                bad.append(r["image"])
                rejected.append(dict(image=r["image"], reason=reason))
        if bad:
            forbidden.update(bad)
            write(root / "preparation_progress.json", dict(attempt=attempt, rejected=rejected, model_calls=0))
            continue
        rows, gold, image_audit = [], [], []
        for r, (im, _) in zip(selected, acquired, strict=True):
            identity = digest(["vsr", r["image"]])
            rows.append(dict(identity=identity, family=r["family"], phase=r["phase"], episode=r["episode"], level=None,
                             prompt="Judge whether the image supports this caption.\n" + r["caption"] + "\nA. false\nB. true\nReturn exactly one answer letter.",
                             image=im["path"], choices=["A", "B"], study=r["study"], group=r["group"]))
            gold.append(dict(identity=identity, target=int(r["label"])))
            image_audit.append(im)
        return rows, gold, dict(origins=origins, images=image_audit, rejected=rejected, legacy_images_excluded=len(prior), phash_threshold=4, model_calls=0)
    raise ValueError("Image eligibility did not converge before inference")


def prepare(root, cfg, modality, legacy):
    root = Path(root)
    dest = root / "prepared" / modality
    if (dest / "manifest.json").exists():
        Dataset(root, modality)
        return read(dest / "manifest.json")
    rows, gold, audit = make_language(root, cfg) if modality == "language" else make_vision(root, cfg, legacy)
    if len(rows) != 1536 or len({r["identity"] for r in rows}) != len(rows):
        raise ValueError("Full disjoint A/B cohort cardinality")
    dest.mkdir(parents=True, exist_ok=True)
    for filename, data in [("public_inputs.jsonl", rows), ("gold.jsonl", gold)]:
        path = dest / filename
        payload = "".join(json.dumps(r, sort_keys=True) + "\n" for r in data)
        if path.exists() and path.read_text() != payload:
            raise ValueError("Prepared cohort overwrite")
        path.write_text(payload, encoding="utf-8")
    write(dest / "eligibility_audit.json", audit)
    roster_path = dest / "cohort_roster.csv"
    import csv
    with roster_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["identity", "study", "phase", "episode", "group", "family"])
        writer.writeheader()
        writer.writerows({field: r[field] for field in writer.fieldnames} for r in rows)
    manifest = dict(rows=len(rows), protocol_sha256=digest(cfg), modality=modality,
                    files={p.name: file_hash(p) for p in dest.iterdir() if p.is_file() and p.name != "manifest.json"}, model_calls=0)
    write(dest / "manifest.json", manifest)
    Dataset(root, modality)
    return manifest


class Dataset:
    def __init__(self, root, modality):
        self.root, self.modality = Path(root), modality
        folder = self.root / "prepared" / modality
        self.manifest = read(folder / "manifest.json")
        if self.manifest["protocol_sha256"] != digest(read(self.root / "protocol.json")) or self.manifest["modality"] != modality:
            raise ValueError("Data roster belongs to another frozen protocol or interface")
        for name, sha in self.manifest["files"].items():
            if file_hash(folder / name) != sha:
                raise ValueError("Prepared data integrity: " + name)
        self.roster = text_rows(folder / "public_inputs.jsonl")
        self.tasks = {r["identity"]: Task(**{k: (tuple(r[k]) if k == "choices" else r[k]) for k in Task.__dataclass_fields__}) for r in self.roster}
        self._gold = {r["identity"]: r["target"] for r in text_rows(folder / "gold.jsonl")}
        if len(self.tasks) != len(self.roster) or self.tasks.keys() != self._gold.keys():
            raise ValueError("Public/gold identity sets")
        cfg = read(self.root / "protocol.json")
        for study, phase, episode, n, group in requests(cfg):
            items = [r for r in self.roster if r["study"] == study and r["phase"] == phase and r["episode"] == episode]
            if len(items) != n or any(r["group"] != group for r in items):
                raise ValueError("Missing or misassigned study partition")
            counts = defaultdict(int)
            for row in items:
                task = self.tasks[row["identity"]]
                y = self._gold[task.identity]
                if not 0 <= y < len(task.choices) or bool(task.image) != (modality == "vision"):
                    raise ValueError("Invalid label or modality")
                counts[y] += 1
            classes = 2 if modality == "vision" else 4
            if set(counts) != set(range(classes)) or len(set(counts.values())) != 1:
                raise ValueError("Partition label imbalance")
        self.sha = file_hash(folder / "manifest.json")

    def select(self, study, phase, episode=-1):
        return sorted([self.tasks[r["identity"]] for r in self.roster if r["study"] == study and r["phase"] == phase and r["episode"] == episode], key=lambda t: t.identity)

    def labels(self, tasks, purpose):
        allowed = {"development": {"development"}, "source": {"source"}, "evidence": {"support"}, "evaluation": {"query", "development"}}
        if purpose not in allowed:
            raise ValueError("Unregistered gold purpose")
        for task in tasks:
            if self.tasks.get(task.identity) != task or task.phase not in allowed[purpose]:
                raise ValueError("Gold access rejected")
        return [int(self._gold[t.identity]) for t in tasks]

    def development(self, study):
        strata = defaultdict(list)
        for task in self.select(study, "development"):
            strata[task.family, self._gold[task.identity]].append(task)
        support, query = [], []
        for items in strata.values():
            assert len(items) % 2 == 0
            support += items[:len(items) // 2]
            query += items[len(items) // 2:]
        assert len(support) == len(query) == 64
        return sorted(support, key=lambda t: t.identity), sorted(query, key=lambda t: t.identity)
