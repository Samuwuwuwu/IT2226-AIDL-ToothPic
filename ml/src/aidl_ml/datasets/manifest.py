"""Read images from folders, individual files or ZIPs without extracting the archive."""

from __future__ import annotations

import hashlib
import random
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Self

from PIL import Image

from aidl_ml.annotation.schemas import ImageRecord
from aidl_ml.dataset_screen import (
    IMAGE_SUFFIXES,
    compute_dhash,
    hamming_distance,
    resolve_canonical_label,
)

SPLITS = {
    "train": "train", "training": "train", "val": "val", "valid": "val",
    "validation": "val", "test": "test", "external_test": "external_test",
}

def infer_split(parts: tuple[str, ...] | list[str]) -> str | None:
    return next((SPLITS[part.lower()] for part in reversed(parts) if part.lower() in SPLITS), None)


def safe_relative(name: str) -> str:
    """Reject absolute paths and traversal, including Windows paths in ZIPs."""
    path = PurePosixPath(name.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or not path.parts or ":" in path.parts[0]:
        raise ValueError(f"Unsafe relative path: {name!r}")
    return path.as_posix()


def image_identifier(source: str, relative_path: str) -> str:
    digest = hashlib.sha256(f"{source}\0{relative_path}".encode()).hexdigest()
    return "img_" + digest[:24]


class ImageStore:
    """Access the same relative image paths used in the annotation manifest."""

    def __init__(self, path: Path):
        self.path = path
        self.archive: zipfile.ZipFile | None = None
        self.members: dict[str, str] = {}

    def __enter__(self) -> Self:
        if self.path.is_file() and self.path.suffix.lower() == ".zip":
            self.archive = zipfile.ZipFile(self.path)
            try:
                seen = {}
                for item in self.archive.infolist():
                    if item.is_dir():
                        continue
                    name = safe_relative(item.filename)
                    if name in self.members:
                        previous = seen[name]
                        if previous.file_size != item.file_size or previous.CRC != item.CRC:
                            raise ValueError(f"Conflicting duplicate archive path: {name}")
                        with self.archive.open(previous) as first, self.archive.open(item) as second:
                            while True:
                                a, b = first.read(1024 * 1024), second.read(1024 * 1024)
                                if a != b:
                                    raise ValueError(f"Conflicting duplicate archive path: {name}")
                                if not a:
                                    break
                        continue
                    self.members[name] = item.filename
                    seen[name] = item
            except Exception:
                self.archive.close()
                raise
        elif not self.path.exists():
            raise ValueError(f"Input does not exist: {self.path}")
        return self

    def __exit__(self, *args: object) -> None:
        if self.archive:
            self.archive.close()

    def names(self) -> list[str]:
        if self.archive:
            names = self.members.keys()
        elif self.path.is_dir():
            names = (
                p.relative_to(self.path).as_posix() for p in self.path.rglob("*")
                if p.is_file() and p.resolve().is_relative_to(self.path.resolve())
            )
        else:
            names = [self.path.name]
        return sorted(n for n in names if PurePosixPath(n).suffix.lower() in IMAGE_SUFFIXES)

    def open(self, name: str) -> BinaryIO:
        name = safe_relative(name)
        if self.archive:
            return self.archive.open(self.members[name])
        base = self.path if self.path.is_dir() else self.path.parent
        target = (base / name).resolve()
        if not target.is_relative_to(base.resolve()):
            raise ValueError(f"Image is outside input directory: {name}")
        if self.path.is_file() and target != self.path.resolve():
            raise ValueError(f"Image does not match input file: {name}")
        return target.open("rb")

    def image(self, name: str) -> Image.Image:
        # Use stored raster orientation for both model input and exported coordinates.
        with self.open(name) as handle, Image.open(handle) as image:
            return image.convert("RGB")

    def manifest(
        self, source: str, *, label: str | None = None, split: str | None = None
    ) -> list[ImageRecord]:
        records = []
        root_name = self.path.name if self.path.is_dir() else self.path.parent.name
        source_label = label
        if label is not None:
            normalized = resolve_canonical_label(label)
            if normalized is None:
                raise ValueError(f"Unknown image-level label: {label}")
            label = normalized
        if split is not None and split not in SPLITS:
            raise ValueError(f"Unknown split: {split}")
        for name in self.names():
            parents = [root_name, *PurePosixPath(name).parts[:-1]]
            raw_label = next((part for part in reversed(parents) if resolve_canonical_label(part)), None)
            inferred_label = resolve_canonical_label(raw_label) if raw_label else None
            inferred_split = infer_split(parents)
            if label and inferred_label and label != inferred_label:
                raise ValueError(f"Conflicting image label for {name}")
            if split and inferred_split and SPLITS[split] != inferred_split:
                raise ValueError(f"Conflicting source split for {name}")
            try:
                with self.open(name) as handle, Image.open(handle) as image:
                    width, height = image.size
            except (OSError, ValueError) as exc:
                raise ValueError(f"Cannot read image: {name}") from exc
            records.append(ImageRecord(
                image_identifier(source, name), name, source,
                inferred_split or (SPLITS[split] if split else None),
                inferred_label or label, width, height, source_label=raw_label or source_label,
            ))
        if not records:
            raise ValueError(f"No supported images found in {self.path}")
        return records


def sample_records(
    records: list[ImageRecord], limit: int | None, seed: int, *, stratified: bool = False
) -> list[ImageRecord]:
    if limit is not None and limit < 1:
        raise ValueError("Limit must be positive")
    rng = random.Random(seed)
    ordered = sorted(records, key=lambda r: r.relative_path)
    if limit is None:
        return ordered
    if not stratified:
        rng.shuffle(ordered)
        return ordered[:limit]
    groups: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in ordered:
        groups[record.original_label or ""].append(record)
    for group in groups.values():
        rng.shuffle(group)
    keys = sorted(groups)
    rng.shuffle(keys)
    selected = []
    while keys and len(selected) < limit:
        remaining = []
        for key in keys:
            if len(selected) == limit:
                break
            selected.append(groups[key].pop())
            if groups[key]:
                remaining.append(key)
        keys = remaining
    return selected


def screen_duplicates(
    records: list[ImageRecord], store: ImageStore, *, dhash_threshold: int = 6
) -> list[dict[str, object]]:
    """Report exact and dHash neighbours without changing or moving any split."""
    if not 0 <= dhash_threshold <= 64:
        raise ValueError("dHash threshold must be between 0 and 64")
    exact: dict[str, ImageRecord] = {}
    hashes: list[tuple[int, ImageRecord]] = []
    matches = []
    for record in sorted(records, key=lambda r: r.relative_path):
        digest = hashlib.sha256()
        with store.open(record.relative_path) as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
        sha = digest.hexdigest()
        with store.image(record.relative_path) as image:
            dhash = compute_dhash(image)
        match = exact.get(sha)
        kind = "exact"
        if match is None:
            match = next((other for value, other in hashes
                          if hamming_distance(value, dhash) <= dhash_threshold), None)
            kind = "near"
        if match:
            matches.append({"image_id": record.image_id, "matched_image_id": match.image_id,
                            "kind": kind, "source_split": record.source_split,
                            "matched_split": match.source_split})
        exact.setdefault(sha, record)
        hashes.append((dhash, record))
    return matches
