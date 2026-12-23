"""Fine-tune ResNet18 on matched source-excluded views of the shortcut study."""

import argparse
import hashlib
import io
import json
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from aidl_ml.detection import CLASSES
from aidl_ml.detection.data import sha
from aidl_ml.detection.dataset_export import OFFICIAL_ROOT
from aidl_ml.detection.image_classifier import ImageDataset, predict, run
from aidl_ml.detection.image_inference import load_classifier
from aidl_ml.detection.shortcut_study import (
    WEIGHTS,
    balanced_weights,
    condition_metrics,
    extra_metrics,
    fraction_group,
    targets,
)


def digest_ids(rows):
    return hashlib.sha256("\n".join(r["id"] for r in rows).encode()).hexdigest()


def training_record(row, path, curated=True):
    positive, ambiguous = set(row["positive"]), set(row["ambiguous"])
    if row["source"] == "mio":
        ambiguous.update(c for c in CLASSES if c != "gingivitis")
    if curated:
        _, w = targets(row, "curated_balanced_extra")
        for i, c in enumerate(CLASSES):
            if c in positive and not w[i]:
                positive.remove(c)
                ambiguous.add(c)
    return {"id": row["id"], "group": row["group"], "path": str(path),
            "positive": sorted(positive), "ambiguous": sorted(ambiguous),
            "negative": row.get("negative", []), "raw": sorted(set(row["positive"]) | set(row["ambiguous"]))}


def materialize(rows, directory):
    """Resize archive images once in temporary storage for both training arms."""
    paths, archives = {}, {}
    try:
        for row in rows:
            archive = row["archive"]
            if archive not in archives:
                archives[archive] = zipfile.ZipFile(archive)
            data = archives[archive].read(row["member"])
            with Image.open(io.BytesIO(data)) as image:
                image.draft("RGB", (224, 224))
                image = image.convert("RGB")
            image = ImageOps.pad(image, (224, 224), method=Image.Resampling.BILINEAR, color=(124, 116, 104))
            path = directory / (hashlib.sha256(row["id"].encode()).hexdigest() + ".png")
            image.save(path, compress_level=1)
            paths[row["id"]] = path
    finally:
        for archive in archives.values():
            archive.close()
    return paths


def sample_training(rows, records, size):
    probabilities = balanced_weights(rows)
    probabilities /= probabilities.sum()
    indices = np.random.default_rng(42).choice(len(rows), size=size, replace=True, p=probabilities)
    return [records[rows[i]["id"]] for i in indices]


def scoped_views(train, extras, records):
    """Use identical photos and original draws, changing only MIO supervision."""
    mio = [records[r["id"]] for r in extras if r["source"] == "mio"]
    masked = [{**r, "positive": [], "negative": [], "ambiguous": list(CLASSES)} for r in mio]
    original = sample_training(train, records, len(train))
    return {"baseline": original + masked, "candidates": original + mio}


def hard_negative_views(train, extras, records):
    """Compare weak labels against all-zero school and single-positive negatives."""
    original = sample_training(train, records, len(train))
    school = [records[r["id"]] for r in extras if r["source"] == "school_normal"]

    def strengthen(record):
        positive = set(record["positive"])
        ambiguous = set(record["ambiguous"])
        if record.get("school_normal"):
            return {**record, "positive": [], "ambiguous": [], "negative": list(CLASSES)}
        if len(positive) == 1:
            return {**record, "negative": sorted(set(record.get("negative", [])) |
                    (set(CLASSES) - positive - ambiguous))}
        return record

    school = [{**r, "school_normal": True} for r in school]
    return {"baseline": original + school,
            "candidates": [strengthen(r) for r in original + school]}


def mio_zero_views(train, extras, records):
    """Test all-zero healthy MIO labels against gingiva-only supervision."""
    original = sample_training(train, records, len(train))
    mio = [r for r in extras if r["source"] == "mio"]
    control = [records[r["id"]] for r in mio]
    candidate = [{**records[r["id"]], "positive": [], "ambiguous": [], "negative": list(CLASSES)}
                 if r["label"] == "healthy" else records[r["id"]] for r in mio]
    return {"baseline": original + control, "candidates": original + candidate}


def experiment(cache, output, epochs, batch, workers, device, held_source="ods", scope="mixed"):
    if output.exists():
        raise FileExistsError(output)
    meta = json.loads((cache / "rows.json").read_text(encoding="utf8"))
    if meta["manifest_sha256"] != sha(OFFICIAL_ROOT / "manifest.jsonl"):
        raise ValueError("Canonical manifest changed")
    rows, n = meta["rows"], meta["canonical_count"]
    base = rows[:n]
    held_groups = {r["group"] for r in base if held_source in r["sources"]}
    if not held_groups:
        raise ValueError(f"Unknown held source: {held_source}")
    train = [r for r in base if r["split"] == "train" and r["group"] not in held_groups]
    valid = [r for r in base if r["split"] == "valid" and r["group"] not in held_groups]
    challenge = [r for r in base if r["split"] in ("train", "valid") and held_source in r["sources"]]
    extra_train = [r for r in rows[n:] if fraction_group(r["group"]) < .7]
    if scope in ("gingivitis", "mio_all_zero"):
        extra_train = [r for r in extra_train if r["source"] == "mio"]
    elif scope == "hard_negatives":
        extra_train = [r for r in extra_train if r["source"] == "school_normal"]
    extra_valid_idx = [i for i in range(n, len(rows)) if fraction_group(rows[i]["group"]) >= .7]
    extra_valid = [rows[i] for i in extra_valid_idx]
    if {r["group"] for r in train + extra_train} & {r["group"] for r in valid + challenge + extra_valid}:
        raise ValueError("A photo family crosses an evaluation boundary")
    features = np.load(cache / "features.npz")["x"]
    output.mkdir(parents=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    results = {}
    with tempfile.TemporaryDirectory(prefix="dental_transfer_") as tmp:
        paths = materialize(rows[n:], Path(tmp))
        used = train + valid + challenge + rows[n:]
        records = {r["id"]: training_record(r, paths.get(r["id"], r.get("path")),
                                          curated=scope != "hard_negatives") for r in used}
        valid_records = [records[r["id"]] for r in valid]
        eval_rows = challenge + extra_valid
        eval_records = [records[r["id"]] for r in eval_rows]
        if scope == "gingivitis":
            views = scoped_views(train, extra_train, records)
        elif scope == "hard_negatives":
            views = hard_negative_views(train, extra_train, records)
        elif scope == "mio_all_zero":
            views = mio_zero_views(train, extra_train, records)
        else:
            views = {"baseline": sample_training(train, records, len(train)),
                     "candidates": sample_training(train + extra_train, records, len(train))}
        for name, sampled in views.items():
            run(WEIGHTS, output / name, epochs=epochs, batch=batch, workers=workers, device_name=device,
                records_override={"train": sampled, "valid": valid_records},
                training_view={"name": name, "held_source": held_source, "cache_sha256": sha(cache / "rows.json"),
                               "scope": scope, "sampling": "fixed source-weighted draws with replacement",
                               "presentations": len(sampled)})
            model = load_classifier(output / name, torch.device(device))
            loader = torch.utils.data.DataLoader(ImageDataset(eval_records, 224), batch_size=batch,
                                                 num_workers=workers, shuffle=False)
            scores = np.asarray(predict(model, loader, torch.device(device)))
            report = json.loads((output / name / "metrics.json").read_text(encoding="utf8"))
            results[name] = {"checkpoint_sha256": report["checkpoint_sha256"], "best_epoch": report["best_epoch"],
                "history": report["history"], f"non_{held_source}_validation": report["harmonized"],
                f"{held_source}_challenge": condition_metrics(challenge, scores[:len(challenge)], held_source),
                "candidate_holdout": extra_metrics(extra_valid, features[extra_valid_idx], scores[len(challenge):])}
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    report = {"manifest_sha256": meta["manifest_sha256"], "cache_sha256": sha(cache / "rows.json"),
              "features_sha256": sha(cache / "features.npz"), "trainer_sha256": sha(
                  Path(__file__).with_name("image_classifier.py")),
              "script_sha256": sha(Path(__file__)), "epochs": epochs, "batch": batch, "seed": 42,
              "held_source": held_source, "scope": scope,
              "train_presentations_per_epoch": len(train) + (len(extra_train) if scope != "mixed" else 0),
              "candidate_train_images": len(extra_train),
              "validation_images": len(valid), "validation_ids_sha256": digest_ids(valid),
              f"{held_source}_challenge_images": len(challenge), f"{held_source}_ids_sha256": digest_ids(challenge),
              "candidate_holdout_ids_sha256": digest_ids(extra_valid), "results": results,
              "notes": f"Both arms exclude {held_source} families. "
                       + ("Both arms see the same MIO images. Only the candidate receives their gingivitis labels. "
                          if scope == "gingivitis" else
                          "The candidate gives school normals and unambiguous single-positive negatives full weight. "
                          if scope == "hard_negatives" else
                          "The candidate gives healthy MIO photos all-zero labels. " if scope == "mio_all_zero" else
                          "Candidates add scoped MIO labels and weak school normals. ")
                       +
                       f"Checkpoint selection uses non-{held_source} validation. MIO holdout shares its source with training. "
                       "Missing labels remain weak negatives."}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--held-source", default="ods")
    parser.add_argument("--scope", choices=("mixed", "gingivitis", "hard_negatives", "mio_all_zero"), default="mixed")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1 or args.workers < 0:
        parser.error("Invalid training settings")
    experiment(args.cache, args.output, args.epochs, args.batch, args.workers, args.device, args.held_source, args.scope)


if __name__ == "__main__":
    main()
