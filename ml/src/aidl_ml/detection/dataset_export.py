"""Write and verify a YOLO view of the frozen canonical manifest."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import yaml

from aidl_ml.detection import CLASSES
from aidl_ml.detection.data import sha, yolo_line
from aidl_ml.detection.dataset_pipeline import validate_splits

POLICY = "dental-canonical-v1"
V2_POLICY = "dental-canonical-v2"
SPLITS = ("train", "valid", "test")
REPOSITORY = Path(__file__).resolve().parents[4]
OFFICIAL_ROOT = REPOSITORY / "data/detection/dental_canonical"
OFFICIAL_LOCK = REPOSITORY / "docs/data/dental_canonical_v1.lock.json"
OFFICIAL_V2_ROOT = REPOSITORY / "data/detection/dental_canonical_v2"
OFFICIAL_V2_LOCK = REPOSITORY / "docs/data/dental_canonical_v2.lock.json"
OFFICIAL_V2_1_ROOT = REPOSITORY / "data/detection/dental_canonical_v2_1"


def portable_provenance_sha256(provenance):
    """Hash supervision and raster identities independently of local paths."""
    digest = hashlib.sha256()
    for ident, row in sorted(provenance.items()):
        portable = {k: v for k, v in row.items() if k not in {"image_path", "image_file"}}
        digest.update((json.dumps([ident, portable], sort_keys=True, separators=(",", ":")) + "\n").encode())
    return digest.hexdigest()


def frozen_contract(export, provenance, records):
    return {"policy": export["policy"], "seed": export["seed"], "classes": export["classes"],
              "splits": dict(Counter(r["split"] for r in records if r["status"] == "accepted")),
              "manifest_sha256": export["files_sha256"]["manifest.jsonl"],
              "leakage_links_sha256": export["files_sha256"]["leakage_links.jsonl"],
              "portable_provenance_sha256": portable_provenance_sha256(provenance)}


def validate_frozen_contract(export, provenance, records, lock):
    actual = frozen_contract(export, provenance, records)
    if actual != lock:
        changed = [key for key in actual if actual[key] != lock.get(key)]
        raise ValueError(f"Official dental dataset differs from the frozen lock: {changed}")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf8")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")


def read_manifest(root):
    with (root / "manifest.jsonl").open(encoding="utf8") as stream:
        return list(map(json.loads, stream))


def write_export(stage, destination, records, materialize, inputs, links, metadata, policy=POLICY):
    validate_splits(records)
    write_jsonl(stage / "manifest.jsonl", records)
    write_jsonl(stage / "leakage_links.jsonl", links)
    provenance = {}
    lists = {split: [] for split in SPLITS}
    for split in SPLITS:
        (stage / "images" / split).mkdir(parents=True)
        (stage / "labels" / split).mkdir(parents=True)
    for row in records:
        if row["status"] != "accepted":
            continue
        split, ident = row["split"], row["image_id"]
        image = materialize(inputs, row, stage / "images" / split / ident)
        image_path = (destination.resolve() / image.relative_to(stage)
                      if image.is_relative_to(stage) else image.resolve())
        lists[split].append(image_path.as_posix())
        labels = [yolo_line(a["target"], a["box"]) for a in row["annotations"]]
        label_text = "\n".join(labels) + ("\n" if labels else "")
        (stage / "labels" / split / (ident + ".txt")).write_text(label_text, encoding="utf8")
        annotations = [{k: a[k] for k in ("target", "box", "source", "kind") if k in a}
                       for a in row["annotations"]]
        sources = sorted({a["source"] for a in annotations}) or [row["primary_source"]]
        provenance[ident] = {"split": split, "sources": sources, "primary_source": row["primary_source"],
                             "normal_control": bool(row.get("normal_control")),
                             "coverage_assumed": row["coverage_assumed"],
                             "supervision": row["supervision"], "source_annotations": annotations,
                             "normal_control": bool(row.get("normal_control")),
                             "source_sha256": row["sha256"], "image_sha256": sha(image),
                             "image_file": image.name, "image_path": image_path.as_posix(),
                             "split_group_id": row["split_group_id"],
                             "image_labels": row.get("image_labels", {})}
    for split in SPLITS:
        listing = sorted(lists[split], key=lambda p: Path(p).stem)
        (stage / (split + ".txt")).write_text("\n".join(listing) + "\n", encoding="utf8")
    config = {"path": str(destination.resolve()), "train": "train.txt", "val": "valid.txt",
              "test": "test.txt", "names": list(CLASSES)}
    (stage / "dataset.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf8")
    write_json(stage / "provenance.json", provenance)
    metadata = {**metadata, "policy": policy, "classes": list(CLASSES), "images": len(provenance),
                "include_pseudo": any(r["supervision"] in {"source_and_pseudo", "school_pseudo_only"}
                                      for r in provenance.values()),
                "files_sha256": {name: sha(stage / name) for name in
                ("manifest.jsonl", "leakage_links.jsonl", "dataset.yaml", "provenance.json",
                 *(s + ".txt" for s in SPLITS))}}
    write_json(stage / "export.json", metadata)


def validate_export(root, verify_images=True, destination=None, check_lock=True):
    root = Path(root).resolve()
    export = json.loads((root / "export.json").read_text(encoding="utf8"))
    if export.get("policy") not in {POLICY, V2_POLICY}:
        raise ValueError("Expected a canonical dental export")
    for name, digest in export["files_sha256"].items():
        if sha(root / name) != digest:
            raise ValueError(f"Changed canonical file: {name}")
    config = yaml.safe_load((root / "dataset.yaml").read_text(encoding="utf8"))
    if (Path(config["path"]).resolve() != Path(destination or root).resolve() or config["names"] != list(CLASSES)
            or [config[k] for k in ("train", "val", "test")] != [s + ".txt" for s in SPLITS]):
        raise ValueError("Canonical YAML changed")
    records = read_manifest(root)
    validate_splits(records)
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf8"))
    root_path = Path(destination or root).resolve()
    lock_path = (OFFICIAL_LOCK if root_path == OFFICIAL_ROOT.resolve() else
                 OFFICIAL_V2_LOCK if root_path == OFFICIAL_V2_ROOT.resolve() else None)
    if check_lock and lock_path is not None:
        lock = json.loads(lock_path.read_text(encoding="utf8"))
        validate_frozen_contract(export, provenance, records, lock)
    expected = {r["image_id"]: r for r in records if r["status"] == "accepted"}
    if set(provenance) != set(expected):
        raise ValueError("Canonical provenance population changed")
    for split in SPLITS:
        ids = {i for i, r in expected.items() if r["split"] == split}
        paths = [Path(p) for p in (root / (split + ".txt")).read_text(encoding="utf8").splitlines() if p]
        images = [root / p.relative_to(Path(destination).resolve())
                  if destination and p.is_relative_to(Path(destination).resolve()) else p for p in paths]
        labels = list((root / "labels" / split).iterdir())
        if len(images) != len(ids) or {p.stem for p in images} != ids:
            raise ValueError(f"Changed image population: {split}")
        local_expected = {p.name for p in images if p.parent == root / "images" / split}
        if {p.name for p in (root / "images" / split).iterdir()} != local_expected:
            raise ValueError(f"Unexpected local images: {split}")
        if {p.name for p in labels} != {i + ".txt" for i in ids}:
            raise ValueError(f"Changed label population: {split}")
        for listed, image in zip(paths, images, strict=True):
            ident, row = image.stem, expected[image.stem]
            allowed = (root, Path("data/detection/v3_source/images").resolve())
            if not any(image.resolve().is_relative_to(base) for base in allowed):
                raise ValueError(f"Image outside the canonical and reused export: {ident}")
            if (provenance[ident]["split"] != split or provenance[ident]["image_file"] != image.name
                    or Path(provenance[ident]["image_path"]) != listed):
                raise ValueError(f"Changed image provenance: {ident}")
            if not image.is_file():
                raise ValueError(f"Missing image: {ident}")
            label = root / "labels" / split / (ident + ".txt")
            lines = [yolo_line(a["target"], a["box"]) for a in row["annotations"]]
            if label.read_text(encoding="utf8").splitlines() != lines:
                raise ValueError(f"Changed labels: {ident}")
            if verify_images and sha(image) != provenance[ident]["image_sha256"]:
                raise ValueError(f"Changed image: {ident}")
    return {"images": len(expected), "manifest_sha256": export["files_sha256"]["manifest.jsonl"],
            "splits": dict(Counter(r["split"] for r in expected.values()))}
