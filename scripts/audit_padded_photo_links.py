"""Check padded copies with the existing photo matcher on temporary rectified previews.

Rectification is used for retrieval and verification only. Source images,
annotations and split assignments are never changed.
"""

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from aidl_ml.datasets.manifest import ImageStore
from audit_dental_dataset_health import OUTPUT as HEALTH, ROOT
from audit_dental_pixel_quality import jsonl, write_json
from audit_dental_split_leakage import describe, verify
from build_dental_registry import verified_transform
from match_dental_photo_families import file_hash
from merge_dental_candidates import write_lines

SIZE = 384


def orient(image, code):
    image = np.rot90(image, code % 4)
    return np.ascontiguousarray(np.fliplr(image) if code >= 4 else image)


def view(raw, kind):
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError("Unreadable image")
    if kind:
        h, w = bgr.shape[:2]
        scale = min(1., 384 / max(h, w))
        bgr = cv2.resize(bgr, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
        lo, hi = bgr.min(axis=2), bgr.max(axis=2)
        mask = (lo >= 238) & ((hi - lo) <= 15) if kind == "white" else hi <= 16
        content = cv2.morphologyEx((~mask).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(content, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            rect = cv2.minAreaRect(max(contours, key=cv2.contourArea))
            points = cv2.boxPoints(rect)
            if min(rect[1]) >= 5:
                # Cyclic ordering preserves orientation. Rotation and reflection
                # variants are searched separately by the retrieval index.
                start = int(np.argmin(points.sum(axis=1)))
                points = np.roll(points, -start, axis=0).astype(np.float32)
                dest = np.float32([[0, 0], [SIZE - 1, 0], [SIZE - 1, SIZE - 1], [0, SIZE - 1]])
                transform = cv2.getPerspectiveTransform(points, dest)
                return cv2.cvtColor(cv2.warpPerspective(bgr, transform, (SIZE, SIZE)), cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def dhash(gray):
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return np.packbits(small[:, :-1] > small[:, 1:]).view(">u8")[0]


def run(root, health, output, kind, top):
    if output.exists():
        raise FileExistsError(output)
    audit = json.loads((health / "run.json").read_text(encoding="utf8"))
    if audit["parent_run_sha256"] != file_hash(root / "run.json"):
        raise ValueError("Health audit belongs to another split")
    if audit["outputs"]["metrics.jsonl"] != file_hash(health / "metrics.jsonl"):
        raise ValueError("Health metrics changed")
    rows = sorted((r for s in ("train", "valid", "test") for r in jsonl(root / f"{s}.jsonl")),
                  key=lambda r: r["image_id"])
    metrics = {r["image_id"]: r for r in jsonl(health / "metrics.jsonl")}
    kinds = ["white" if "rotated_white" in metrics[r["image_id"]]["flags"] else
             "black" if "rotated_black" in metrics[r["image_id"]]["flags"] else None for r in rows]
    queries = [i for i, k in enumerate(kinds) if k and (kind == "all" or k == kind)]
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as tmp, ExitStack() as stack:
        stage = Path(tmp) / "audit"
        stage.mkdir()
        stores = {p: stack.enter_context(ImageStore(Path(p))) for p in sorted({r["image_ref"]["path"] for r in rows})}

        @lru_cache(maxsize=512)
        def image(i):
            row = rows[i]
            ref = row["image_ref"]
            with stores[ref["path"]].open(ref["member"]) as stream:
                raw = stream.read()
            if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                raise ValueError("Source image hash mismatch")
            return view(raw, kinds[i])

        @lru_cache(maxsize=1024)
        def features(i, orientation):
            gray = orient(image(i), orientation)
            points, descriptors = describe(gray)
            return gray, points, descriptors

        hashes = np.array([[dhash(orient(image(i), o)) for o in range(8)] for i in range(len(rows))], dtype=np.uint64)
        results, seen = [], set()
        for i in queries:
            query = image(i)
            qp, qd = describe(query)
            distances = np.bitwise_count(hashes ^ dhash(query))
            best = distances.min(axis=1)
            candidates = np.argsort(best, kind="stable")
            candidates = [j for j in candidates if rows[j]["split_group_id"] != rows[i]["split_group_id"]][:top]
            for j in candidates:
                pair = tuple(sorted((i, j)))
                if pair in seen or best[j] > 22:
                    continue
                seen.add(pair)
                orientation = int(distances[j].argmin())
                target, tp, td = features(j, orientation)
                proof = verify(qp, qd, query, tp, td, target.shape, target)
                if not proof:
                    continue
                ok_a, a = cv2.imencode(".png", query)
                ok_b, b = cv2.imencode(".png", target)
                if not ok_a or not ok_b:
                    raise ValueError("Preview encoding failed")
                fitted = verified_transform(a.tobytes(), b.tobytes(), None)
                if not fitted:
                    continue
                results.append({"a": rows[i]["image_id"], "b": rows[j]["image_id"],
                                "split_a": rows[i]["split"], "split_b": rows[j]["split"],
                                "group_a": rows[i]["split_group_id"], "group_b": rows[j]["split_group_id"],
                                "kind_a": kinds[i], "kind_b": kinds[j], "hash_distance": int(best[j]),
                                "orientation_b": orientation, "orb": proof, "transfer": fitted[1]})
            if len(results) and len(results) % 100 == 0:
                print(f"Checked padded query {i}, matches {len(results)}", flush=True)
        summary = {"images_indexed": len(rows), "padded_queries": len(queries), "kind": kind,
                   "verified_candidate_pairs": len(results),
                   "cross_split_pairs": sum(r["split_a"] != r["split_b"] for r in results),
                   "split_pairs": dict(Counter("/".join(sorted((r["split_a"], r["split_b"]))) for r in results)),
                   "note": "Top candidate retrieval is incomplete. Matches need visual interpretation. "
                           "The original split and images remain unchanged."}
        write_lines(stage / "pairs.jsonl", results)
        write_json(stage / "summary.json", summary)
        write_json(stage / "run.json", {"root_sha256": file_hash(root / "run.json"),
                   "health_sha256": file_hash(health / "run.json"), "script_sha256": file_hash(Path(__file__)),
                   "kind": kind, "top": top, "outputs": {n: file_hash(stage / n) for n in ("pairs.jsonl", "summary.json")}})
        os.replace(stage, output)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--health", type=Path, default=HEALTH)
    p.add_argument("--output", type=Path, default=Path("data/audits/dental_padded_links_v1"))
    p.add_argument("--kind", choices=("white", "black", "all"), default="all")
    p.add_argument("--top", type=int, default=15)
    args = p.parse_args()
    if args.top < 1:
        p.error("top must be positive")
    print(json.dumps(run(args.root, args.health, args.output, args.kind, args.top), indent=2))


if __name__ == "__main__":
    main()
