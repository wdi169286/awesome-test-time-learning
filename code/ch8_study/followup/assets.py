"""Pinned official checkpoints and outcome-independent image acquisition/audits."""

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .data import write_dataset
from .runtime import (
    ProtocolError,
    environment,
    file_hash,
    jsonlines,
    protocol,
    read,
    write,
)


def stage_model(root, modality):
    from huggingface_hub import snapshot_download

    cfg, _ = protocol(root)
    name = cfg[modality]["model"]
    revision = cfg["models"][name]
    root = Path(root)
    cache = root.parent / "hf_cache/hub"
    path = Path(
        snapshot_download(
            name,
            revision=revision,
            cache_dir=cache,
            ignore_patterns=["*.bin", "*.msgpack", "*.h5", "*.ot"],
            max_workers=4,
        )
    )
    required = ["config.json", "tokenizer_config.json"]
    if not all((path / x).is_file() for x in required) or not list(
        path.glob("*.safetensors")
    ):
        raise ProtocolError("Incomplete official checkpoint")
    files = {p.name: file_hash(p) for p in sorted(path.iterdir()) if p.is_file()}
    index = path / "model.safetensors.index.json"
    if index.exists():
        for shard in set(read(index)["weight_map"].values()):
            if shard not in files:
                raise ProtocolError("Missing weight shard: " + shard)
    manifest = dict(
        model=name,
        revision=revision,
        path=str(path),
        files=files,
        environment=environment(),
    )
    write(root / "assets" / ("model_" + modality + ".json"), manifest)
    return manifest


def download_image(item, folder):
    import requests
    from PIL import Image

    name = Path(item["image"]).name
    if name != item["image"]:
        raise ProtocolError("Unexpected image filename")
    dest = folder / name
    if not dest.exists():
        url = item["image_link"]
        if not url.startswith(
            ("http://images.cocodataset.org/", "https://images.cocodataset.org/")
        ):
            raise ProtocolError("Unexpected image source")
        # COCO publishes HTTP image URLs; its custom hostname can have a TLS hostname
        # mismatch. Use the identical official S3 bucket with validated TLS as fallback.
        object_path = url.split("images.cocodataset.org/", 1)[1]
        urls = ["https://s3.amazonaws.com/images.cocodataset.org/" + object_path, url]
        error = None
        for attempt in range(4):
            try:
                response = requests.get(urls[attempt % len(urls)], timeout=(15, 90))
                response.raise_for_status()
                import os

                temp = dest.with_suffix("." + str(os.getpid()) + ".download")
                temp.write_bytes(response.content)
                with Image.open(temp) as image:
                    image.verify()
                temp.replace(dest)
                break
            except (requests.RequestException, OSError) as exc:
                error = exc
                time.sleep(min(2**attempt, 8))
        else:
            raise ProtocolError(
                "Image unavailable before inference: " + name + " / " + str(error)
            )
    with Image.open(dest) as image:
        image = image.convert("RGB")
        size = image.size
        import imagehash

        phash = str(imagehash.phash(image, hash_size=8))
    return dict(
        image=name,
        path=str(dest),
        sha256=file_hash(dest),
        phash=phash,
        width=size[0],
        height=size[1],
        identity=item["image"],
    )


def prepare_vision(root, workers=8):
    root = Path(root)
    cfg, _ = protocol(root)
    source = root / "source_assets/vsr"
    raw = source / "frozen_cohort_metadata.jsonl"
    if file_hash(raw) != cfg["vision"]["cohort_sha256"]:
        raise ProtocolError("Frozen VSR cohort changed")
    rows = jsonlines(raw)
    if len(rows) != 1408 or len({x["image"] for x in rows}) != 1408:
        raise ProtocolError("Image-identity overlap")
    folder = source / "images"
    folder.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        images = list(pool.map(lambda x: download_image(x, folder), rows))
    pairs = []
    # Across all distinct phase/episode partitions. Never remove pairs by outcomes.
    for i, left in enumerate(images):
        for j in range(i):
            right = images[j]
            if (rows[i]["phase"], rows[i]["episode"]) == (
                rows[j]["phase"],
                rows[j]["episode"],
            ):
                continue
            distance = (int(left["phash"], 16) ^ int(right["phash"], 16)).bit_count()
            if left["sha256"] == right["sha256"] or distance <= 4:
                pairs.append(
                    dict(
                        left=left["identity"],
                        right=right["identity"],
                        phash_distance=distance,
                        exact=left["sha256"] == right["sha256"],
                    )
                )
    audit = dict(
        status="passed" if not pairs else "requires_pre_inference_protocol_amendment",
        images=images,
        conflicts=pairs,
        threshold=4,
        model_calls=0,
    )
    write(root / "assets/vision_image_audit.json", audit)
    if pairs:
        raise ProtocolError(
            "Cross-partition image duplicates found; preserve roster and amend protocol before any protected inference"
        )
    public = []
    gold = []
    for row, image in zip(rows, images, strict=True):
        identity = hashlib.sha256(("vsr:" + row["image"]).encode()).hexdigest()
        public.append(
            dict(
                identity=identity,
                family=row["family"],
                phase=row["phase"],
                episode=row["episode"],
                level=None,
                prompt="Does this statement correctly describe the image?\n"
                + row["caption"]
                + "\nA: false\nB: true\nAnswer with exactly one letter.",
                image=image["path"],
                choices=["false", "true"],
            )
        )
        gold.append(dict(identity=identity, target=int(row["label"])))
    write_dataset(
        root / "prepared/vision",
        public,
        gold,
        dict(
            modality="vision",
            source_sha256=file_hash(raw),
            image_audit_sha256=file_hash(root / "assets/vision_image_audit.json"),
        ),
    )
    return dict(images=len(images), status="passed")


def verify_assets(root, modality):
    root = Path(root)
    cfg, _ = protocol(root)
    manifest = read(root / "assets" / ("model_" + modality + ".json"))
    if (
        manifest["model"] != cfg[modality]["model"]
        or manifest["revision"] != cfg["models"][manifest["model"]]
    ):
        raise ProtocolError("Wrong model revision")
    path = Path(manifest["path"])
    for name, sha in manifest["files"].items():
        if file_hash(path / name) != sha:
            raise ProtocolError("Model/tokenizer bytes changed: " + name)
    if modality == "vision":
        audit = read(root / "assets/vision_image_audit.json")
        if audit["status"] != "passed":
            raise ProtocolError("Image audit not admitted")
        for row in audit["images"]:
            if file_hash(row["path"]) != row["sha256"]:
                raise ProtocolError("Image bytes changed")
    return manifest
