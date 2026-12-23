"""Inventory candidate photos and compare them with the frozen v1 export.

This creates an audit only. It never writes to the official export or assigns splits.
Run from the repository root with ml/src and scripts on PYTHONPATH.
"""

import argparse
import collections
import hashlib
import io
import json
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw

sys.path[:0] = ["ml/src", "scripts"]
from aidl_ml.detection import CLASSES
from aidl_ml.detection.dataset_families import Components, group_id
from audit_dental_split_leakage import SIZE, build_tables, describe, verify, votes_for
from audit_roboflow_lesi import Index
from build_dental_registry import verified_transform
from plot_dental_canonical import font

ROOT = Path("data/external/research_candidates")
SONATA = ROOT / "sonata_detection_95a4034"
BMC = ROOT / "oral_mamba_2024"
SCAN = ROOT / "OralScan.v4.yolov8.zip"
CANONICAL = Path("data/detection/dental_canonical")
SONATA_LABELS = {"Caries": "caries", "Calculus": "calculus",
                 "Mouth_Ulcer": "mouth_ulcer", "Tooth_Discoloration": "tooth_discoloration"}
SCAN_LABELS = {"Caries": "caries", "Calculus/Plaque": "calculus_or_plaque",
               "Calculus-Plaque": "calculus_or_plaque",
               "Gingivitis": "gingivitis", "Hypodontia": "hypodontia",
               "Ulcers": "mouth_ulcer", "Tooth Discoloration": "tooth_discoloration",
               "Tooth Discoloration": "tooth_discoloration"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf8")


def write_lines(path, rows):
    with path.open("w", encoding="utf8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")


def source_records(archive):
    """Keep the original label vocabulary and file references in each record."""
    for label in sorted((SONATA / "label").glob("*.json")):
        raw_label = label.read_bytes()
        data = json.loads(raw_label)
        image = SONATA / "image" / Path(data["imagePath"]).name
        names = {shape["label"] for shape in data.get("shapes", [])}
        yield {"id": "sonata/" + label.name, "source": "sonata", "image": str(image),
               "annotation_sha256": digest(raw_label), "source_labels": sorted(names),
               "classes": sorted({SONATA_LABELS[n] for n in names if n in SONATA_LABELS})}

    images = {}
    for image in sorted((BMC / "images").glob("*.jpg")):
        key = image.stem.split("__")[0]
        if key in images and digest(image.read_bytes()) != digest(images[key].read_bytes()):
            raise ValueError(f"Ambiguous BMC image name {key}")
        images.setdefault(key, image)
    for label in sorted((BMC / "labels").glob("*.png")):
        raw_label = label.read_bytes()
        with Image.open(io.BytesIO(raw_label)) as mask:
            codes = sorted(int(c) for c in np.unique(np.asarray(mask)) if c)
        yield {"id": "bmc/" + label.name, "source": "bmc", "image": str(images[label.stem]),
               "annotation_sha256": digest(raw_label), "source_labels": [f"mask_{c}" for c in codes],
               "classes": []}

    if archive is None:
        return
    config = yaml.safe_load(archive.read("data.yaml"))
    names = config["names"]
    if isinstance(names, dict):
        names = [names[i] if i in names else names[str(i)] for i in range(len(names))]
    entries = set(archive.namelist())
    for name in sorted(entries):
        if "/images/" not in name or PurePosixPath(name).suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        label = str(PurePosixPath(name.replace("/images/", "/labels/")).with_suffix(".txt"))
        if label not in entries:
            raise ValueError(f"Missing OralScan label file {label}")
        raw_label = archive.read(label)
        categories = set()
        for line in raw_label.decode("utf-8-sig").splitlines():
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 5 or not 0 <= int(parts[0]) < len(names):
                raise ValueError(f"Invalid detection label in {label}")
            categories.add(names[int(parts[0])])
        yield {"id": "oralscan/" + name, "source": "oralscan", "image": name,
               "annotation_sha256": digest(raw_label), "source_labels": sorted(categories),
               "classes": sorted({SCAN_LABELS[n] for n in categories if n in SCAN_LABELS})}


def image_bytes(row, archive):
    return archive.read(row["image"]) if row["source"] == "oralscan" else Path(row["image"]).read_bytes()


def gray_image(raw):
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("Unreadable image")
    h, w = image.shape
    if max(h, w) > SIZE:
        image = cv2.resize(image, (max(1, round(w * SIZE / max(h, w))),
                                   max(1, round(h * SIZE / max(h, w)))), interpolation=cv2.INTER_AREA)
    return image


def canonical_index():
    provenance = json.loads((CANONICAL / "provenance.json").read_text(encoding="utf8"))
    index = Index()
    for ident, row in provenance.items():
        index.add("v1", ident, Path(row["image_path"]).read_bytes())
    return provenance, index


def link_v1(rows, archive, provenance, index, links):
    for number, row in enumerate(rows, 1):
        raw = image_bytes(row, archive)
        row["image_sha256"] = digest(raw)
        exact = index.exact.get(row["image_sha256"], [])
        match = (exact[0][1], "sha256") if exact else None
        if not match:
            for _, _, ident, transform in index.candidates(raw)[:8]:
                proof = verified_transform(raw, Path(provenance[ident]["image_path"]).read_bytes(), transform)
                if proof:
                    match = ident, proof[1]["method"]
                    break
        if match:
            ident, method = match
            links.append({"a": row["id"], "b": "v1/" + ident, "method": method, "strong": True})
        if number % 1000 == 0:
            print("Compared with v1", number, "/", len(rows), flush=True)


def candidate_links(rows, archive, links, start=0):
    """Use the existing ORB retrieval and verification rules on the candidate pool."""
    images, features = [], []
    exact = {}
    for i, row in enumerate(rows):
        raw = image_bytes(row, archive)
        image = gray_image(raw)
        images.append(image)
        features.append(describe(image))
        sha = row["image_sha256"]
        if sha in exact and i >= start:
            links.append({"a": row["id"], "b": rows[exact[sha]]["id"], "method": "sha256", "strong": True})
        elif sha not in exact:
            exact[sha] = i
    descriptors = np.concatenate([d for _, d in features])
    offsets = np.cumsum([0] + [len(d) for _, d in features])
    bits, tables = build_tables({"descriptors": descriptors, "offsets": offsets})

    def scan(i):
        cv2.setRNGSeed(42)
        image = images[i]
        flipped = cv2.flip(image, 1)
        queries = [(image, features[i]), (flipped, describe(flipped))]
        candidates = []
        for orientation, (_, (_, desc)) in enumerate(queries):
            votes = votes_for(desc, bits, tables, len(rows))
            votes[i:] = 0
            k = min(12, int((votes > 0).sum()))
            if k:
                for j in np.argpartition(votes, -k)[-k:]:
                    candidates.append((float(votes[j]), int(j), orientation))
        found, used = [], set()
        for _, j, orientation in sorted(candidates, reverse=True):
            if j in used:
                continue
            used.add(j)
            query, (points, desc) = queries[orientation]
            proof = verify(points, desc, query, *features[j], images[j].shape, images[j])
            if proof:
                strong = (proof["correlation"] >= .95 and proof["inliers"] >= 35
                          and proof["inlier_fraction"] >= .5)
                found.append({"a": rows[i]["id"], "b": rows[j]["id"], "method": "orb",
                              "strong": strong, "flipped": bool(orientation), **proof})
        return found

    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, found in enumerate(pool.map(scan, range(start, len(rows))), start + 1):
            links.extend(found)
            if i % 1000 == 0:
                print("Checked candidate photos", i, "/", len(rows), flush=True)


def summarize(rows, provenance, links):
    ids = [r["id"] for r in rows] + ["v1/" + ident for ident in provenance]
    strong, related = Components(ids), Components(ids)
    # The frozen split groups also include related variants that are not exact photos.
    v1_split_groups = {}
    for ident, row in provenance.items():
        group = row.get("split_group_id")
        if group:
            related.join("v1/" + ident, v1_split_groups.setdefault(group, "v1/" + ident))
    for edge in links:
        related.join(edge["a"], edge["b"])
        if edge["strong"]:
            strong.join(edge["a"], edge["b"])
    by_id = {r["id"]: r for r in rows}
    direct_v1 = collections.Counter(by_id[e["a"]]["source"] for e in links
                                    if e["b"].startswith("v1/"))
    groups = collections.defaultdict(list)
    for row in rows:
        groups[strong.root(row["id"])].append(row["id"])
    v1_by_group = collections.defaultdict(list)
    for ident, p in provenance.items():
        v1_by_group[strong.root("v1/" + ident)].append((ident, p["split"]))
    related_members = group_members(related, ids)
    source_stats = {}
    for source in ("sonata", "bmc", "oralscan"):
        selected = [r for r in rows if r["source"] == source]
        counts = collections.Counter(c for r in selected for c in r["source_labels"])
        mapped = collections.Counter(c for r in selected for c in r["classes"])
        group_sizes = collections.Counter(strong.root(r["id"]) for r in selected)
        source_stats[source] = {
            "images": len(selected), "source_label_images": counts, "mapped_class_images": mapped,
            "strong_photo_groups": len(group_sizes),
            "groups_without_verified_v1_link": sum(not v1_by_group[g] for g in group_sizes),
            "within_source_extra_images": sum(n - 1 for n in group_sizes.values()),
            "images_directly_matched_to_v1": direct_v1[source],
            "images_linked_to_v1": sum(bool(v1_by_group[strong.root(r["id"])]) for r in selected),
            "images_with_related_v1": sum(any(x.startswith("v1/") for x in
                related_members[related.root(r["id"])]) for r in selected),
        }
    for root, members in groups.items():
        family = group_id("v2photo_", members + ["v1/" + ident for ident, _ in v1_by_group[root]])
        for ident in members:
            row = by_id[ident]
            row["photo_family_id"] = family
            row["v1_matches"] = [{"id": i, "split": s} for i, s in sorted(v1_by_group[root])]
            related_ids = related_members[related.root(ident)]
            row["split_group_id"] = group_id("v2split_", related_ids)
            row["related_v1_splits"] = sorted({provenance[x[3:]]["split"]
                for x in related_ids if x.startswith("v1/")})
    v1_counts = collections.Counter(c for p in provenance.values()
                                    for c in {a["target"] for a in p["source_annotations"]})
    v1_counts["calculus_or_plaque"] = sum(any(a["target"] in ("calculus", "plaque")
        for a in p["source_annotations"]) for p in provenance.values())
    group_classes = {}
    for root, members in groups.items():
        labels = {c for ident in members for c in by_id[ident]["classes"]}
        if labels.intersection(("calculus", "plaque", "calculus_or_plaque")):
            labels.add("calculus_or_plaque")
        group_classes[root] = labels
    new_counts = collections.Counter(c for g, labels in group_classes.items()
                                     if not v1_by_group[g] for c in labels)
    hashes = collections.Counter(r["image_sha256"] for r in rows if "image_sha256" in r)
    conflict_groups = [g for g in groups if len({s for _, s in v1_by_group[g]}) > 1]
    related_conflicts = {r["split_group_id"] for r in rows if len(r["related_v1_splits"]) > 1}
    return {"status": "working candidate inventory; no v2 split or training export",
            "v1_manifest_sha256": digest((CANONICAL / "manifest.jsonl").read_bytes()),
            "v1_images": len(provenance), "v1_class_images": v1_counts,
            "candidate_images": len(rows), "candidate_photo_groups": len(groups),
            "candidate_extra_images": len(rows) - len(groups),
            "candidate_exact_extra_images": sum(n - 1 for n in hashes.values()),
            "candidate_cross_source_groups": sum(len({by_id[i]["source"] for i in m}) > 1 for m in groups.values()),
            "candidate_groups_linked_to_v1": sum(bool(v1_by_group[g]) for g in groups),
            "candidate_groups_without_verified_v1_link": sum(not v1_by_group[g] for g in groups),
            "candidate_images_linked_to_v1": sum(len(m) for g, m in groups.items() if v1_by_group[g]),
            "candidate_images_with_related_v1_split_conflict": sum(len(r["related_v1_splits"]) > 1 for r in rows),
            "strong_groups_with_v1_split_conflict": len(conflict_groups),
            "v1_images_in_strong_split_conflicts": len({i for g in conflict_groups for i, _ in v1_by_group[g]}),
            "related_groups_with_v1_split_conflict": len(related_conflicts),
            "candidate_group_class_images": collections.Counter(c for labels in group_classes.values() for c in labels),
            "candidate_unlinked_group_class_images": new_counts,
            "sources": source_stats,
            "limitations": ["Matches are lower bounds from existing SHA, dHash/SIFT and ORB retrieval.",
                "Strong ORB links use the existing stricter photo threshold; other verified links are retained for split grouping.",
                "BMC mask codes have no confirmed class mapping. OralScan combines calculus and plaque.",
                "Source label counts overlap and include repeated photos. No patient independence is established."]}


def group_members(components, ids):
    result = collections.defaultdict(list)
    for ident in ids:
        result[components.root(ident)].append(ident)
    return result


def plots(report, output, include_duplicates=True):
    title, heading, body, small = font(29, True), font(19, True), font(15), font(13)
    colors = ["#247c86", "#6658a6", "#d59135"]
    canvas = Image.new("RGB", (1450, 960), "#f3f6f8")
    d = ImageDraw.Draw(canvas)
    d.text((30, 18), "ToothPic v1 and v2 candidate class balance", font=title, fill="#142b38")
    d.text((30, 59), "Positive images per source before deduplication. Labels can overlap.", font=body, fill="#435b69")
    sources = ["v1", "sonata", "oralscan"]
    for i, (source, color) in enumerate(zip(sources, colors)):
        x = 32 + i * 190
        d.rectangle((x, 91, x + 13, 104), fill=color)
        d.text((x + 20, 89), source, font=body, fill="#263d49")
    targets = list(CLASSES) + ["calculus_or_plaque"]
    values = {"v1": dict(report["v1_class_images"]),
              "sonata": dict(report["sources"]["sonata"]["mapped_class_images"]),
              "oralscan": dict(report["sources"]["oralscan"]["mapped_class_images"])}
    # A combined label cannot be split into individual conditions.
    maximum = max(v for counts in values.values() for v in counts.values())
    for i, target in enumerate(targets):
        y = 133 + i * 72
        d.text((32, y + 5), target.replace("_", " "), font=body, fill="#263d49")
        for j, (source, color) in enumerate(zip(sources, colors)):
            count = values[source].get(target)
            if count is None:
                continue
            x, yy = 245, y + j * 19
            width = round(580 * count / maximum)
            if width:
                d.rectangle((x, yy, x + width, yy + 13), fill=color)
            d.text((x + width + 6, yy - 2), f"{count:,}", font=small, fill="#263d49")
    d.rounded_rectangle((930, 91, 1415, 708), 14, fill="white")
    d.text((952, 110), "Source-only labels", font=heading, fill="#142b38")
    d.text((952, 139), "OralScan additional classes", font=body, fill="#435b69")
    scan = report["sources"]["oralscan"]["source_label_images"]
    for i, label in enumerate(("Fibroma", "Lesion", "Leukoplakia")):
        d.text((952, 168 + 24 * i), f"{label}: {scan.get(label, 0):,}", font=body, fill="#263d49")
    d.text((952, 261), "BMC mask IDs", font=heading, fill="#142b38")
    d.text((952, 290), "Class legend unconfirmed", font=body, fill="#435b69")
    for i, (label, count) in enumerate(sorted(report["sources"]["bmc"]["source_label_images"].items())):
        d.text((952, 320 + 28 * i), f"{label}: {count:,} images", font=body, fill="#263d49")
    d.text((32, 745), "How to read this", font=heading, fill="#142b38")
    notes = ["OralScan combines calculus and plaque. Sonata provides calculus separately.",
             "The v1 combined row counts the union of calculus and plaque. BMC masks remain unmapped.",
             "Counts are source positives, not verified new photos or clinical prevalence."]
    for i, note in enumerate(notes):
        d.text((32, 779 + 24 * i), note, font=body, fill="#435b69")
    canvas.save(output / "class_balance.png", optimize=True)
    if not include_duplicates:
        return

    canvas = Image.new("RGB", (1200, 540), "#f3f6f8")
    d = ImageDraw.Draw(canvas)
    d.text((30, 18), "v2 candidate photo overlap", font=title, fill="#142b38")
    d.text((30, 60), "Strong photo links use existing verification thresholds. Counts can overlap.", font=body, fill="#435b69")
    for i, source in enumerate(("sonata", "bmc", "oralscan")):
        stats = report["sources"][source]
        y = 108 + i * 115
        d.text((30, y), source, font=heading, fill="#142b38")
        for j, (key, color) in enumerate((("images", "#a3b5c0"), ("images_linked_to_v1", "#247c86"),
                                           ("within_source_extra_images", "#6658a6"))):
            width = round(650 * stats[key] / max(s["images"] for s in report["sources"].values()))
            yy = y + 26 + 22 * j
            d.rectangle((200, yy, 200 + width, yy + 14), fill=color)
            d.text((210 + width, yy - 2), f"{key.replace('_', ' ')}  {stats[key]:,}", font=small, fill="#263d49")
    d.text((30, 465), f"All candidates: {report['candidate_images']:,} images / "
           f"{report['candidate_photo_groups']:,} strong groups / "
           f"{report['candidate_extra_images']:,} extra images within the pool", font=body, fill="#435b69")
    canvas.save(output / "duplicates.png", optimize=True)

    canvas = Image.new("RGB", (1200, 660), "#f3f6f8")
    d = ImageDraw.Draw(canvas)
    d.text((30, 18), "Potential v2 class additions after photo matching", font=title, fill="#142b38")
    d.text((30, 60), "Strong candidate groups without a verified v1 match. BMC masks are unmapped.",
           font=body, fill="#435b69")
    for i, (label, color) in enumerate((("Frozen v1", "#247c86"), ("Unlinked candidates", "#d59135"))):
        x = 30 + i * 230
        d.rectangle((x, 92, x + 13, 105), fill=color)
        d.text((x + 20, 89), label, font=body, fill="#263d49")
    targets = list(CLASSES) + ["calculus_or_plaque"]
    old, new = report["v1_class_images"], report["candidate_unlinked_group_class_images"]
    maximum = max(old.get(c, 0) + new.get(c, 0) for c in targets)
    for i, target in enumerate(targets):
        y = 135 + i * 57
        a, b = old.get(target, 0), new.get(target, 0)
        x, w1, w2 = 230, round(740 * a / maximum), round(740 * b / maximum)
        d.text((30, y), target.replace("_", " "), font=body, fill="#263d49")
        if w1:
            d.rectangle((x, y, x + w1, y + 18), fill="#247c86")
        if w2:
            d.rectangle((x + w1, y, x + w1 + w2, y + 18), fill="#d59135")
        d.text((x + w1 + w2 + 8, y), f"{a:,} + {b:,}", font=small, fill="#263d49")
    d.text((30, 612), "Classes overlap. Unlinked groups can still contain missed duplicates or uncertain labels.",
           font=body, fill="#435b69")
    canvas.save(output / "potential_additions.png", optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/detection/v2_working"))
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--prepare-cache", type=Path, help="Audit Sonata and BMC while OralScan downloads")
    cache.add_argument("--precheck", type=Path, help="Reuse a verified Sonata/BMC audit cache")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    v1_hash = digest((CANONICAL / "manifest.jsonl").read_bytes())
    if args.prepare_cache:
        if args.prepare_cache.exists():
            raise SystemExit("Cache already exists. Preserve it or choose a new path.")
        rows = list(source_records(None))
        provenance, index = canonical_index()
        links = []
        link_v1(rows, None, provenance, index, links)
        candidate_links(rows, None, links)
        args.prepare_cache.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.prepare_cache, {"v1_manifest_sha256": v1_hash, "rows": rows, "links": links})
        return
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit("Output must be empty. Preserve the previous audit before rerunning.")
    args.output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(SCAN) as archive:
        rows = list(source_records(archive))
        provenance, index = canonical_index()
        links, start = [], 0
        if args.precheck:
            saved = json.loads(args.precheck.read_text(encoding="utf8"))
            previous = saved["rows"]
            if saved["v1_manifest_sha256"] != v1_hash or len(previous) > len(rows):
                raise ValueError("Precheck does not match v1 or the candidate pool")
            for row, old in zip(rows, previous):
                if (row["id"] != old["id"] or row["annotation_sha256"] != old["annotation_sha256"]
                        or digest(image_bytes(row, archive)) != old["image_sha256"]):
                    raise ValueError("Precheck input changed: " + row["id"])
                row["image_sha256"] = old["image_sha256"]
            links, start = saved["links"], len(previous)
        link_v1(rows[start:], archive, provenance, index, links)
        candidate_links(rows, archive, links, start)
    report = summarize(rows, provenance, links)
    write_lines(args.output / "manifest.jsonl", rows)
    write_lines(args.output / "links.jsonl", links)
    report["audit_inputs"] = {"oralscan_zip_sha256": file_digest(SCAN),
                              "script_sha256": file_digest(Path(__file__)),
                              "opencv_version": cv2.__version__, "numpy_version": np.__version__}
    report["outputs_sha256"] = {name: file_digest(args.output / name)
                                for name in ("manifest.jsonl", "links.jsonl")}
    write_json(args.output / "summary.json", report)
    plots(report, args.output)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
