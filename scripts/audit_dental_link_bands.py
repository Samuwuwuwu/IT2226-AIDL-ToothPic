"""Sample photo-match score bands for visual calibration of the grouping rule."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from aidl_ml.datasets.manifest import ImageStore
from audit_dental_filter_bands import rank, wilson
from audit_dental_pixel_quality import font, jsonl, write_json
from match_dental_photo_families import high_agreement

ROOT = Path("data/splits/dental_family_candidate_v2")
AUDIT = Path("data/audits/dental_merged_photo_links_v1")
OUTPUT = Path("data/audits/dental_link_bands_v1")


def band(pair):
    if high_agreement(pair):
        return "accepted"
    if pair["correlation"] >= .95:
        return "high_correlation_other"
    if pair["correlation"] >= .90:
        return "near_correlation"
    return "lower_correlation"


def sample(root, audit, output, per_band, seed):
    if output.exists():
        raise FileExistsError(output)
    rows = {r["image_id"]: r for s in ("train", "valid", "test") for r in jsonl(root / f"{s}.jsonl")}
    pairs = [p for r in jsonl(audit / "queries.jsonl") for p in r["pairs"]]
    pools = defaultdict(list)
    for p in pairs:
        pools[band(p)].append(p)
    chosen, bands = [], {}
    for name, pool in sorted(pools.items()):
        pick = sorted(pool, key=lambda p: rank(seed, name, p["query"] + p["reference"]))[:per_band]
        bands[name] = len(pool)
        chosen.extend(pick)
    chosen.sort(key=lambda p: rank(seed, "display", p["query"] + p["reference"]))
    output.mkdir(parents=True)
    (output / "sheets").mkdir()
    digest = hashlib.sha256((audit / "queries.jsonl").read_bytes()).hexdigest()
    write_json(output / "sample.json", {"seed": seed, "per_band": per_band, "bands": bands,
                                        "pairs": chosen, "query_sha256": digest})
    with ExitStack() as stack:
        stores = {}
        def thumb(ident, flip=False):
            ref = rows[ident]["image_ref"]
            if ref["path"] not in stores:
                stores[ref["path"]] = stack.enter_context(ImageStore(Path(ref["path"])))
            with stores[ref["path"]].open(ref["member"]) as stream, Image.open(stream) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                if flip:
                    im = ImageOps.mirror(im)
                return ImageOps.contain(im, (295, 195))
        for start in range(0, len(chosen), 8):
            page = Image.new("RGB", (1280, 925), "#17283b")
            draw = ImageDraw.Draw(page)
            for pos, pair in enumerate(chosen[start:start + 8]):
                x, y = (pos % 2) * 640, (pos // 2) * 230
                for j, im in enumerate((thumb(pair["reference"]), thumb(pair["query"], pair["flipped"]))):
                    page.paste(im, (x + j * 315 + (315 - im.width) // 2, y + (195 - im.height) // 2))
                draw.text((x + 12, y + 198), f"Pair {start + pos + 1:03}", font=font(16, True), fill="white")
            page.save(output / "sheets" / f"sheet_{start // 8 + 1:02}.jpg", quality=93)
    print(f"Created {len(chosen)} blinded pairs in {output}")


def report(output, labels, destination):
    data = json.loads((output / "sample.json").read_text(encoding="utf8"))
    judgments = json.loads(labels.read_text(encoding="utf8"))
    if "labels_by_pair" in judgments:
        by_pair = judgments["labels_by_pair"]
        judgments = {str(i): by_pair.get(p["query"] + "/" + p["reference"])
                     for i, p in enumerate(data["pairs"], 1)}
    counts = defaultdict(Counter)
    saved = {}
    for i, pair in enumerate(data["pairs"], 1):
        label = judgments.get(str(i))
        if label not in {"same", "different", "unclear"}:
            raise ValueError(f"Missing or invalid judgment for pair {i}")
        counts[band(pair)][label] += 1
        saved[pair["query"] + "/" + pair["reference"]] = label
    result = {name: {"population_pairs": data["bands"][name], "reviewed": sum(c.values()),
                     "labels": dict(c), "same_wilson_95_among_decidable": wilson(c["same"], c["same"] + c["different"])}
              for name, c in counts.items()}
    write_json(destination, {"bands": result, "query_sha256": data["query_sha256"],
                             "note": "Single-observer visual pair judgments. Unclear pairs excluded from intervals. "
                                     "Sampled pairs may share photos and are not independent."})
    write_json(destination.with_name("link_visual_review.json"), {"labels_by_pair": saved,
               "query_sha256": data["query_sha256"]})
    print(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("sample", "report"))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--audit", type=Path, default=AUDIT)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--per-band", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--labels", type=Path)
    p.add_argument("--results", type=Path, default=Path("ml/results/dental_candidate_merge_v1/link_bands.json"))
    args = p.parse_args()
    if args.action == "sample":
        sample(args.root, args.audit, args.output, args.per_band, args.seed)
    elif args.labels:
        report(args.output, args.labels, args.results)
    else:
        p.error("--labels is required for report")


if __name__ == "__main__":
    main()
