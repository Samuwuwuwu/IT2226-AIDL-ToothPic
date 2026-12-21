"""Inspect candidate photo links and compare them with original school images."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from audit_dental_split_leakage import describe, verify
from match_dental_photo_families import high_agreement
from aidl_ml.datasets.manifest import ImageStore
from aidl_ml.detection import CLASSES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--school-check-limit", type=int, default=120, help="Use 0 to check all linked school images")
    args = parser.parse_args()
    if args.school_check_limit < 0:
        parser.error("school-check-limit must be nonnegative")
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    registry = Path("data/curated/dental_registry_v1/manifest.jsonl")
    base = Path("data/audits/dental_photo_families_v1")
    rows, school = {}, {}
    with registry.open(encoding="utf8") as stream:
        for r in map(json.loads, stream):
            rows[r["image_id"]] = {"ref": r["image_ref"], "source": r["source"],
                "classes": sorted({a["target"] for a in r["annotations"] if a["target"] in CLASSES
                                   and a["kind"] != "pseudo"}),
                "sources": sorted({e["source"] for e in r["evidence"] if e["source"] != "school"})}
            for e in r["evidence"]:
                if e["source"] == "school":
                    school[e["name"]] = {"id": r["image_id"], "sha256": e["sha256"],
                                         "label": e.get("folder_label", "unknown")}
    groups, group_of = {}, {}
    with (base / "families.jsonl").open(encoding="utf8") as stream:
        for g in map(json.loads, stream):
            groups[g["family_id"]] = g["members"]
            group_of.update({i: g["family_id"] for i in g["members"]})
    pairs = []
    with (base / "queries.jsonl").open(encoding="utf8") as stream:
        for r in map(json.loads, stream):
            pairs.extend(p for p in r["pairs"] if high_agreement(p))

    with ExitStack() as stack:
        stores = {}

        def read(ref):
            path = ref["path"]
            if path not in stores:
                stores[path] = stack.enter_context(ImageStore(Path(path)))
            with stores[path].open(ref["member"]) as stream:
                return stream.read()

        def gray(raw):
            a = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
            if a is None:
                raise ValueError("Unreadable image")
            h, w = a.shape
            return cv2.resize(a, (max(1, round(w * 512 / max(h, w))), max(1, round(h * 512 / max(h, w)))),
                              interpolation=cv2.INTER_AREA) if max(h, w) > 512 else a

        def compare(a, b):
            x, y = gray(a), gray(b)
            py, dy = describe(y)
            best = None
            for query in (x, cv2.flip(x, 1)):
                px, dx = describe(query)
                proof = verify(px, dx, query, py, dy, y.shape, lambda: y)
                if proof and (best is None or proof["correlation"] > best["correlation"]):
                    best = proof
            return best

        original = stack.enter_context(ImageStore(Path("data/dataset.zip")))
        names = original.names()
        if set(names) != set(school):
            raise ValueError("School archive and registry evidence differ")

        school_links, direct, counters = [], [], Counter()
        for name in names:
            member = school[name]
            group = groups[group_of[member["id"]]]
            external = [i for i in group if rows[i]["source"] != "school"]
            has_external = any(rows[i]["sources"] for i in group)
            counters["school_images"] += 1
            counters["with_external_evidence_in_family"] += bool(has_external)
            counters["with_external_canonical_in_family"] += bool(external)
            if external:
                # Directly compare the original school bytes with an external canonical.
                target = min(external, key=lambda i: (i != member["id"], i))
                school_links.append((name, target))
        # A deterministic sample keeps the independent recheck bounded.
        rng = random.Random(42)
        rng.shuffle(school_links)
        selected = school_links[:args.school_check_limit] if args.school_check_limit else school_links
        for name, target in selected:
            with original.open(name) as stream:
                raw = stream.read()
            if hashlib.sha256(raw).hexdigest() != school[name]["sha256"]:
                raise ValueError("School image hash changed")
            other = read(rows[target]["ref"])
            exact = hashlib.sha256(raw).digest() == hashlib.sha256(other).digest()
            proof = {"correlation": 1.0} if exact else compare(raw, other)
            strong = exact or bool(proof and high_agreement(proof))
            counters["school_rechecked"] += 1
            counters["school_exact_bytes"] += exact
            counters["school_recheck_high"] += strong
            if len(direct) < 24:
                direct.append((raw, other, "school original / external", proof))

        buckets = defaultdict(list)
        for p in pairs:
            a, b = rows[p["query"]], rows[p["reference"]]
            for target in set(a["classes"]) | set(b["classes"]):
                buckets[target].append(p)
        sample = []
        for target in CLASSES:
            options = buckets[target][:]
            rng.shuffle(options)
            sample.extend((target, p) for p in options[:6])
        large = [p for p in pairs if len(groups[group_of[p["query"]]]) >= 20]
        rng.shuffle(large)
        sample.extend(("large family", p) for p in large[:12])
        tiles = direct[:24] + [(read(rows[p["query"]]["ref"]), read(rows[p["reference"]]["ref"]),
                                 f'{label} | corr {p["correlation"]:.3f}', p) for label, p in sample]
        try:
            font = ImageFont.truetype("segoeui.ttf", 15)
        except OSError:
            font = ImageFont.load_default(size=15)
        for start in range(0, len(tiles), 12):
            canvas = Image.new("RGB", (1200, 1040), "#172033")
            draw = ImageDraw.Draw(canvas)
            for j, (a, b, label, proof) in enumerate(tiles[start:start + 12]):
                x, y = (j % 3) * 400, (j // 3) * 260
                for col, raw in enumerate((a, b)):
                    import io
                    with Image.open(io.BytesIO(raw)) as image:
                        thumb = ImageOps.contain(image.convert("RGB"), (194, 222))
                    canvas.paste(thumb, (x + col * 200 + (198 - thumb.width) // 2,
                                         y + (222 - thumb.height) // 2))
                score = f'{proof["correlation"]:.3f}' if proof else "no match"
                draw.text((x + 4, y + 226), f"{label} | {score}", font=font, fill="white")
            canvas.save(args.output / f"pairs_{start // 12 + 1:02}.jpg", quality=93)
    summary = {"school": dict(counters), "high_edges": len(pairs), "visual_pairs": len(tiles),
               "note": "School comparisons check images with an external canonical in the candidate "
                       "family. A high geometric match supports a shared photo. Missing matches remain uncertain."}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
