"""Build a separate training-only school pseudo-label supplement."""

import argparse
import json
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path

import yaml

from aidl_ml.datasets.manifest import ImageStore
from aidl_ml.detection.data import materialize_image, sha, yolo_line


def build(base, split_dir, output):
    base, output = base.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    source = json.loads((base / "export.json").read_text(encoding="utf8"))
    if source["include_pseudo"] or source["split_run_sha256"] != sha(split_dir / "run.json"):
        raise ValueError("Expected matching source-only export")
    run = json.loads((split_dir / "run.json").read_text(encoding="utf8"))
    if sha(split_dir / "train_pseudo.jsonl") != run["files_sha256"]["train_pseudo.jsonl"]:
        raise ValueError("Changed pseudo manifest")
    provenance = json.loads((base / "provenance.json").read_text(encoding="utf8"))
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
    images, labels = stage / "images/train", stage / "labels/train"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    stores, pseudo_paths = {}, []
    with ExitStack() as stack:
        for row in map(json.loads, (split_dir / "train_pseudo.jsonl").read_text(encoding="utf8").splitlines()):
            ident, ref = row["image_id"], row["image_ref"]
            if ident in provenance or row["supervision"] != "pseudo":
                raise ValueError("Duplicate or invalid pseudo family")
            if ref["path"] not in stores:
                stores[ref["path"]] = stack.enter_context(ImageStore(Path(ref["path"])))
            materialize_image(stores[ref["path"]], ref, row["sha256"], images / ident)
            image = next(images.glob(ident + ".*"))
            pseudo_paths.append((output / "images/train" / image.name).as_posix())
            (labels / (ident + ".txt")).write_text("\n".join(
                yolo_line(a["target"], a["box"]) for a in row["annotations"]) + "\n", encoding="utf8")
            provenance[ident] = {"split": "train", "sources": ["school_pseudo"],
                "coverage_assumed": [], "supervision": "pseudo", "source_annotations": row["annotations"]}
    source_paths = [p.as_posix() for p in sorted((base / "images/train").iterdir())]
    (stage / "train.txt").write_text("\n".join(source_paths + pseudo_paths) + "\n", encoding="utf8")
    config = yaml.safe_load((base / "dataset.yaml").read_text(encoding="utf8"))
    config.update(path=output.as_posix(), train=(output / "train.txt").as_posix(),
                  val=(base / "images/valid").as_posix())
    config.pop("test", None)
    (stage / "dataset.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf8")
    (stage / "provenance.json").write_text(json.dumps(provenance), encoding="utf8")
    (stage / "export.json").write_text(json.dumps({"include_pseudo": True, "source_export": base.as_posix(),
        "source_export_sha256": sha(base / "export.json"), "pseudo_images": len(pseudo_paths)}, indent=2), encoding="utf8")
    os.replace(stage, output)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path("data/detection/v3_source"))
    p.add_argument("--split-dir", type=Path, default=Path("data/splits/dental_family_v3"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    build(args.base, args.split_dir, args.output)


if __name__ == "__main__":
    main()
