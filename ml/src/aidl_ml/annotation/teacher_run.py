"""Durable, local teacher runs. JSONL is authoritative; checkpoints follow fsynced rows."""

from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from aidl_ml.datasets.manifest import ImageStore


def encoded(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_bytes(path: Path, data: bytes) -> None:
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def run_lock(directory: Path):
    """OS-managed lock releases on process exit, including crashes."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("Another process owns this run directory") from exc
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def build_manifest(store: ImageStore, source: str, smoke: bool = False) -> list[dict]:
    records = store.manifest(source)
    if smoke:
        seen = set()
        records = [r for r in records if not (r.original_label in seen or seen.add(r.original_label))]
    rows = []
    for record in records:
        h = hashlib.sha256()
        with store.open(record.relative_path) as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                h.update(chunk)
        row = asdict(record)
        rows.append({key: row[key] for key in ("image_id", "relative_path", "dataset_source", "source_split",
                    "original_label", "source_label", "width", "height")} | {"sha256": h.hexdigest()})
    if len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate image IDs")
    return rows


def prepare_run(directory: Path, manifest: list[dict], identity: dict, resume: bool) -> None:
    manifest_bytes = encoded(manifest)
    meta = {**identity, "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest()}
    mp, rp = directory / "manifest.json", directory / "run.json"
    if resume:
        if not mp.exists() or not rp.exists() or mp.read_bytes() != manifest_bytes or read_json(rp) != meta:
            raise ValueError("Resume requires identical input, manifest and run configuration")
    else:
        if any(p.name != ".lock" for p in directory.iterdir()):
            raise ValueError("Use a new directory or --resume")
        atomic_bytes(mp, manifest_bytes)
        atomic_bytes(rp, encoded(meta))


def read_stream(directory: Path, stage: str, manifest: list[dict], *, recover: bool = False) -> list[dict]:
    path = directory / f"{stage}.jsonl"
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        if not recover:
            raise ValueError(f"Incomplete {stage} JSONL tail")
        # Only an uncommitted, unterminated final write may be removed.
        end = data.rfind(b"\n") + 1
        with path.open("r+b") as handle:
            handle.truncate(end)
            handle.flush()
            os.fsync(handle.fileno())
        data = data[:end]
    rows = [json.loads(line) for line in data.splitlines()]
    if len(rows) > len(manifest) or any(r.get("image_id") != m["image_id"] or r.get("sha256") != m["sha256"]
                                       for r, m in zip(rows, manifest)):
        raise ValueError(f"{stage} results are not a verified manifest prefix")
    return rows


def run_stage(directory: Path, stage: str, manifest: list[dict], store: ImageStore,
              config: dict, predict: Callable, retryable: Callable[[Exception], bool],
              retries: int = 3, resume: bool = False, delay: Callable = time.sleep,
              with_record: bool = False) -> None:
    config_path = directory / f"{stage}.config.json"
    path = directory / f"{stage}.jsonl"
    checkpoint = directory / f"{stage}.checkpoint.json"
    if config_path.exists():
        if not resume or read_json(config_path) != config:
            raise ValueError(f"{stage} configuration differs or --resume was not supplied")
    else:
        if path.exists() or checkpoint.exists():
            raise ValueError(f"Missing {stage} configuration")
        atomic_bytes(config_path, encoded(config))
    rows = read_stream(directory, stage, manifest, recover=resume)
    # A crash can occur after a durable row and before the checkpoint update.
    if checkpoint.exists():
        cp = read_json(checkpoint)
        count = cp["count"]
        if not 0 <= count <= len(rows) or cp["last_id"] != (rows[count - 1]["image_id"] if count else None):
            raise ValueError(f"Invalid {stage} checkpoint")

    def save_checkpoint(count):
        atomic_bytes(checkpoint, encoded({"count": count, "last_id": manifest[count - 1]["image_id"] if count else None}))

    save_checkpoint(len(rows))
    with path.open("ab") as out:
        for index, record in enumerate(manifest[len(rows):], len(rows)):
            for attempt in range(retries + 1):
                try:
                    with store.image(record["relative_path"]) as image:
                        start = time.perf_counter()
                        result = predict(image, record) if with_record else predict(image)
                        seconds = time.perf_counter() - start
                    break
                except Exception as exc:
                    if attempt == retries or not retryable(exc):
                        raise RuntimeError(f"{stage} failed for {record['image_id']}: {exc}") from exc
                    delay(min(30, 2 ** attempt))
            row = {"image_id": record["image_id"], "sha256": record["sha256"], "seconds": seconds,
                   "attempts": attempt + 1, "result": result}
            out.write(encoded(row))
            out.flush()
            os.fsync(out.fileno())
            save_checkpoint(index + 1)
            if (index + 1) % 25 == 0 or index + 1 == len(manifest):
                print(f"{stage} {index + 1}/{len(manifest)}", flush=True)
