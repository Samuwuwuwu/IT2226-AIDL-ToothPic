"""Screen, deduplicate, and safely merge external oral-condition image folders."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

CANONICAL_CLASSES: tuple[str, ...] = (
    "calculus",
    "caries",
    "hypodontia",
    "mouth_ulcer",
    "normal",
    "tooth_discoloration",
)

IMAGE_SUFFIXES: set[str] = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
}

DEFAULT_LABEL_ALIASES: dict[str, str] = {
    "calculus": "calculus",
    "tartar": "calculus",
    "dental_calculus": "calculus",
    "caries": "caries",
    "cavity": "caries",
    "cavities": "caries",
    "dental_caries": "caries",
    "tooth_decay": "caries",
    "hypodontia": "hypodontia",
    "missing_tooth": "hypodontia",
    "missing_teeth": "hypodontia",
    "mouth_ulcer": "mouth_ulcer",
    "oral_ulcer": "mouth_ulcer",
    "ulcer": "mouth_ulcer",
    "ulcers": "mouth_ulcer",
    "canker_sore": "mouth_ulcer",
    "aphthous_ulcer": "mouth_ulcer",
    "normal": "normal",
    "healthy": "normal",
    "healthy_teeth": "normal",
    "tooth_discoloration": "tooth_discoloration",
    "discoloration": "tooth_discoloration",
    "stained_teeth": "tooth_discoloration",
    "stains": "tooth_discoloration",
}


def _require_pillow() -> tuple[Any, Any]:
    """Import Pillow lazily so pure-Python helpers stay importable without PIL."""
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:  # pragma: no cover - exercised in no-PIL test
        raise RuntimeError(
            "Pillow is required for image inspection and deduplication. "
            "Install ml dependencies (`pip install -e ml`)."
        ) from exc
    return Image, ImageOps


def normalize_label(raw: str) -> str:
    """Normalize a raw folder or class name for alias lookup."""
    cleaned = "_".join(raw.strip().lower().replace("-", " ").replace("_", " ").split())
    return cleaned


def resolve_canonical_label(
    folder_name: str,
    label_map: dict[str, str] | None = None,
) -> str | None:
    """Map a folder name to a canonical class, or return None if unrelated."""
    normalized_overrides: dict[str, str] = {}
    if label_map:
        for src, dst in label_map.items():
            target = normalize_label(dst)
            if target not in CANONICAL_CLASSES:
                raise ValueError(
                    f"Invalid target class {dst!r} in label_map; "
                    f"must be one of {CANONICAL_CLASSES}."
                )
            normalized_overrides[normalize_label(src)] = target

    key = normalize_label(folder_name)
    if key in normalized_overrides:
        return normalized_overrides[key]
    return DEFAULT_LABEL_ALIASES.get(key)


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hamming_distance(a: int, b: int) -> int:
    """Return Hamming distance between two integer hashes."""
    return (a ^ b).bit_count()


def compute_dhash(image: Any, hash_size: int = 8) -> int:
    """Compute a 64-bit horizontal difference hash (dHash) for an image."""
    Image, _ = _require_pillow()
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = gray.tobytes()
    width = hash_size + 1
    bits = 0
    for row in range(hash_size):
        offset = row * width
        for col in range(hash_size):
            bits = (bits << 1) | int(pixels[offset + col] > pixels[offset + col + 1])
    return bits


def inspect_image(
    path: Path,
    *,
    min_side: int = 64,
    max_aspect_ratio: float = 3.5,
    gray_chroma_threshold: float = 4.0,
) -> dict[str, Any]:
    """Inspect image integrity, dimensions, color chroma, and dHash."""
    Image, ImageOps = _require_pillow()
    with Image.open(path) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        img.load()
        width, height = img.size
        mode = img.mode
        aspect_ratio = max(width, height) / max(1, min(width, height))
        dhash = compute_dhash(img)

        rgb = img.convert("RGB")
        rgb.thumbnail((64, 64), Image.Resampling.BILINEAR)
        raw_bytes = rgb.tobytes()
        n_pixels = len(raw_bytes) // 3
        if n_pixels:
            chroma_sum = 0
            for idx in range(0, n_pixels * 3, 3):
                r, g, b = raw_bytes[idx], raw_bytes[idx + 1], raw_bytes[idx + 2]
                chroma_sum += max(r, g, b) - min(r, g, b)
            mean_chroma = chroma_sum / n_pixels
        else:
            mean_chroma = 0.0

    suspected_gray = mode in ("L", "1") or mean_chroma < gray_chroma_threshold
    return {
        "width": width,
        "height": height,
        "mode": mode,
        "aspect_ratio": round(aspect_ratio, 3),
        "dhash": dhash,
        "mean_chroma": round(mean_chroma, 3),
        "suspected_grayscale_or_xray": suspected_gray,
        "too_small": min(width, height) < min_side,
        "extreme_aspect": aspect_ratio > max_aspect_ratio,
    }


def index_reference_dataset(
    ref_root: Path,
) -> tuple[dict[str, str], list[tuple[int, str]], int]:
    """Index SHA-256 and dHash across all splits of a reference dataset."""
    Image, ImageOps = _require_pillow()
    if not ref_root.is_dir():
        raise ValueError(f"Reference dataset directory does not exist: {ref_root}")

    sha_to_rel: dict[str, str] = {}
    dhashes: list[tuple[int, str]] = []
    unreadable = 0

    candidates = sorted(
        p for p in ref_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    for path in candidates:
        rel = path.relative_to(ref_root).as_posix()
        try:
            sha = sha256_file(path)
            with Image.open(path) as raw_img:
                img = ImageOps.exif_transpose(raw_img)
                img.load()
                dhash = compute_dhash(img)
        except Exception:
            unreadable += 1
            continue
        sha_to_rel.setdefault(sha, rel)
        dhashes.append((dhash, rel))
    return sha_to_rel, dhashes, unreadable


def _validate_output_safety(reference_root: Path, output_root: Path) -> None:
    """Prevent overwriting or writing into the reference dataset or its val/test splits."""
    ref_res = reference_root.resolve()
    out_res = output_root.resolve()

    if out_res == ref_res:
        raise ValueError("output_root must not equal reference_root.")
    if ref_res in out_res.parents:
        raise ValueError("output_root must not be inside reference_root.")
    if out_res in ref_res.parents:
        raise ValueError("output_root must not contain reference_root.")

    for protected in ("val", "test"):
        prot_dir = (reference_root / protected).resolve()
        if out_res == prot_dir or prot_dir in out_res.parents or out_res in prot_dir.parents:
            raise ValueError(f"output_root must not overlap protected split: {prot_dir}")


def _copy_train_reference(reference_root: Path, output_root: Path) -> dict[str, int]:
    """Copy existing reference train images into output_root/train without modifying source."""
    ref_train = reference_root / "train"
    copied_counts: dict[str, int] = {}
    if not ref_train.is_dir():
        return copied_counts

    for cls_dir in sorted((p for p in ref_train.iterdir() if p.is_dir()), key=lambda p: p.name):
        dest_cls_dir = output_root / "train" / cls_dir.name
        dest_cls_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        for src in sorted(cls_dir.rglob("*")):
            if src.is_file() and src.suffix.lower() in IMAGE_SUFFIXES:
                shutil.copy2(src, dest_cls_dir / src.name)
                count += 1
        copied_counts[cls_dir.name] = count
    return copied_counts


def screen_external_dataset(
    external_root: Path,
    reference_root: Path,
    output_root: Path,
    *,
    label_map: dict[str, str] | None = None,
    dhash_threshold: int = 6,
    drop_grayscale: bool = True,
    drop_extreme_aspect: bool = False,
    drop_too_small: bool = True,
    external_test_per_class: int = 0,
    seed: int = 42,
    copy_reference_train: bool = False,
) -> dict[str, Any]:
    """Screen an external dataset against reference splits and stage clean training images."""
    if not external_root.is_dir():
        raise ValueError(f"External dataset directory does not exist: {external_root}")
    _validate_output_safety(reference_root, output_root)

    ref_shas, ref_dhashes, ref_unreadable = index_reference_dataset(reference_root)
    ext_shas: dict[str, str] = {}
    ext_dhashes: list[tuple[int, str]] = []

    class_folders = sorted(
        (p for p in external_root.iterdir() if p.is_dir()),
        key=lambda p: p.name,
    )
    if not class_folders:
        raise ValueError(f"No class subdirectories found in: {external_root}")

    report_rows: list[dict[str, Any]] = []
    accepted_by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    status_counts: Counter[str] = Counter()

    for folder in class_folders:
        canonical = resolve_canonical_label(folder.name, label_map=label_map)
        files = sorted(
            p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        for path in files:
            rel = path.relative_to(external_root).as_posix()
            base_row: dict[str, Any] = {
                "source_relpath": rel,
                "source_folder": folder.name,
                "canonical_class": canonical or "",
                "status": "",
                "matched_reference": "",
                "width": "",
                "height": "",
                "aspect_ratio": "",
                "mean_chroma": "",
                "sha256_prefix": "",
                "dest_path": "",
            }

            if canonical is None:
                base_row["status"] = "dropped_unmapped_class"
                status_counts[base_row["status"]] += 1
                report_rows.append(base_row)
                continue

            try:
                sha = sha256_file(path)
                info = inspect_image(path)
            except Exception:
                base_row["status"] = "dropped_corrupt"
                status_counts[base_row["status"]] += 1
                report_rows.append(base_row)
                continue

            base_row.update(
                {
                    "width": info["width"],
                    "height": info["height"],
                    "aspect_ratio": info["aspect_ratio"],
                    "mean_chroma": info["mean_chroma"],
                    "sha256_prefix": sha[:12],
                }
            )

            if sha in ref_shas:
                base_row["status"] = "dropped_exact_dup_ref"
                base_row["matched_reference"] = ref_shas[sha]
                status_counts[base_row["status"]] += 1
                report_rows.append(base_row)
                continue

            if sha in ext_shas:
                base_row["status"] = "dropped_exact_dup_ext"
                base_row["matched_reference"] = ext_shas[sha]
                status_counts[base_row["status"]] += 1
                report_rows.append(base_row)
                continue

            dhash = int(info["dhash"])
            ref_match = next(
                (r_rel for r_hash, r_rel in ref_dhashes if hamming_distance(dhash, r_hash) <= dhash_threshold),
                None,
            )
            if ref_match is not None:
                base_row["status"] = "dropped_near_dup_ref"
                base_row["matched_reference"] = ref_match
                status_counts[base_row["status"]] += 1
                report_rows.append(base_row)
                continue

            ext_match = next(
                (e_rel for e_hash, e_rel in ext_dhashes if hamming_distance(dhash, e_hash) <= dhash_threshold),
                None,
            )
            if ext_match is not None:
                base_row["status"] = "dropped_near_dup_ext"
                base_row["matched_reference"] = ext_match
                status_counts[base_row["status"]] += 1
                report_rows.append(base_row)
                continue

            if drop_too_small and info["too_small"]:
                base_row["status"] = "dropped_too_small"
                status_counts[base_row["status"]] += 1
                report_rows.append(base_row)
                continue

            if drop_grayscale and info["suspected_grayscale_or_xray"]:
                base_row["status"] = "dropped_suspected_grayscale_or_xray"
                status_counts[base_row["status"]] += 1
                report_rows.append(base_row)
                continue

            if drop_extreme_aspect and info["extreme_aspect"]:
                base_row["status"] = "dropped_extreme_aspect"
                status_counts[base_row["status"]] += 1
                report_rows.append(base_row)
                continue

            ext_shas[sha] = rel
            ext_dhashes.append((dhash, rel))
            row_idx = len(report_rows)
            report_rows.append(base_row)
            accepted_by_class[canonical].append(
                {
                    "row_idx": row_idx,
                    "src": path,
                    "sha8": sha[:8],
                    "class": canonical,
                }
            )

    output_root.mkdir(parents=True, exist_ok=True)
    ref_train_copied = _copy_train_reference(reference_root, output_root) if copy_reference_train else {}

    rng = random.Random(seed)
    kept_train_counts: dict[str, int] = {}
    kept_ext_test_counts: dict[str, int] = {}

    for cls in sorted(accepted_by_class):
        items = list(accepted_by_class[cls])
        rng.shuffle(items)
        n_holdout = min(external_test_per_class, len(items) // 3) if external_test_per_class > 0 else 0
        holdout_items = items[:n_holdout]
        train_items = items[n_holdout:]

        for split_name, subset, counter_dict in (
            ("external_test", holdout_items, kept_ext_test_counts),
            ("train", train_items, kept_train_counts),
        ):
            if not subset:
                continue
            dest_dir = output_root / split_name / cls
            dest_dir.mkdir(parents=True, exist_ok=True)
            for item in subset:
                src_path: Path = item["src"]
                dest_name = f"ext_{item['sha8']}_{src_path.name}"
                dest_path = dest_dir / dest_name
                if dest_path.exists():
                    dest_name = f"ext_{item['sha8']}_{item['row_idx']}_{src_path.name}"
                    dest_path = dest_dir / dest_name
                shutil.copy2(src_path, dest_path)

                status = "kept_external_test" if split_name == "external_test" else "kept_train"
                status_counts[status] += 1
                report_rows[item["row_idx"]]["status"] = status
                report_rows[item["row_idx"]]["dest_path"] = dest_path.relative_to(output_root).as_posix()
            counter_dict[cls] = len(subset)

    report_fields = [
        "source_relpath",
        "source_folder",
        "canonical_class",
        "status",
        "matched_reference",
        "width",
        "height",
        "aspect_ratio",
        "mean_chroma",
        "sha256_prefix",
        "dest_path",
    ]
    report_path = output_root / "screen_report.csv"
    with report_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=report_fields)
        writer.writeheader()
        writer.writerows(report_rows)

    summary: dict[str, Any] = {
        "external_root": str(external_root),
        "reference_root": str(reference_root),
        "output_root": str(output_root),
        "reference_indexed_images": len(ref_dhashes),
        "reference_unreadable_images": ref_unreadable,
        "external_candidates_scanned": len(report_rows),
        "status_counts": dict(sorted(status_counts.items())),
        "kept_train_by_class": kept_train_counts,
        "kept_external_test_by_class": kept_ext_test_counts,
        "copied_reference_train_by_class": ref_train_copied,
        "dhash_threshold": dhash_threshold,
        "seed": seed,
        "report_csv": str(report_path),
    }
    summary_path = output_root / "screen_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external", type=Path, required=True, help="External raw class-folder root")
    parser.add_argument("--reference", type=Path, required=True, help="Reference dataset root (with train/val/test)")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for screened dataset and report")
    parser.add_argument("--dhash-threshold", type=int, default=6, help="Max 64-bit dHash Hamming distance for near-dups")
    parser.add_argument("--external-test-per-class", type=int, default=0, help="Optional holdout images per class")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed for holdout sampling")
    parser.add_argument("--copy-reference-train", action="store_true", help="Also copy reference/train into output/train")
    parser.add_argument("--keep-grayscale", action="store_true", help="Do not drop suspected grayscale/X-ray images")
    parser.add_argument("--drop-extreme-aspect", action="store_true", help="Drop extreme aspect-ratio collages")
    parser.add_argument(
        "--label-map",
        type=Path,
        default=None,
        help="Optional JSON file mapping raw folder names to canonical classes",
    )
    args = parser.parse_args()

    custom_map: dict[str, str] | None = None
    if args.label_map is not None:
        custom_map = json.loads(args.label_map.read_text(encoding="utf-8"))

    summary = screen_external_dataset(
        args.external,
        args.reference,
        args.output,
        label_map=custom_map,
        dhash_threshold=args.dhash_threshold,
        drop_grayscale=not args.keep_grayscale,
        drop_extreme_aspect=args.drop_extreme_aspect,
        external_test_per_class=args.external_test_per_class,
        seed=args.seed,
        copy_reference_train=args.copy_reference_train,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
