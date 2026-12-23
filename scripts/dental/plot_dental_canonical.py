"""Plot the frozen export or compare v1 and v2 candidate photo families."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from aidl_ml.detection import CLASSES
from aidl_ml.detection.data import sha
from aidl_ml.detection.dataset_export import OFFICIAL_ROOT, read_manifest, validate_export

SPLITS = ("train", "valid", "test")
COLORS = ("#247c86", "#e0a43b", "#6658a6")
NAMES = {"tooth_discoloration": "Tooth discoloration", "mouth_ulcer": "Mouth ulcer"}
NEW_SOURCES = {"dentalmodel_v2", "lna_v6"}


def font(size, bold=False):
    for name in (("segoeuib.ttf" if bold else "segoeui.ttf"),
                 ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def plot(root, output):
    validate_export(root, verify_images=False)
    rows = [r for r in read_manifest(root) if r["status"] == "accepted"]
    counts = Counter((split, target) for r in rows for split in (r["split"],)
                     for target in {a["target"] for a in r["annotations"]})
    sources = Counter(r["primary_source"] for r in rows)
    split_counts = Counter(r["split"] for r in rows)
    height = max(730, 230 + len(sources) * 25)
    canvas = Image.new("RGB", (1400, height), "#f3f6f8")
    draw = ImageDraw.Draw(canvas)
    title, heading, body, small = font(31, True), font(21, True), font(16), font(14)
    draw.text((32, 20), "ToothPic | frozen detection dataset", font=title, fill="#142b38")
    draw.text((32, 65), f"{len(rows):,} selected photos  |  " +
              "  /  ".join(f"{s}: {split_counts[s]:,}" for s in SPLITS), font=body, fill="#435b69")
    draw.rounded_rectangle((24, 108, 780, height - 25), 14, fill="white")
    draw.rounded_rectangle((796, 108, 1376, height - 25), 14, fill="white")
    draw.text((44, 127), "Positive images by class", font=heading, fill="#142b38")
    draw.text((44, 158), "An image can contain more than one class.", font=small, fill="#526574")
    for i, (s, color) in enumerate(zip(SPLITS, COLORS)):
        x = 44 + i * 116
        draw.rounded_rectangle((x, 190, x + 14, 204), 3, fill=color)
        draw.text((x + 21, 187), s, font=small, fill="#435b69")
    maximum = max((sum(counts[s, c] for s in SPLITS) for c in CLASSES), default=1) or 1
    for i, c in enumerate(CLASSES):
        y = 235 + i * 62
        draw.text((44, y + 3), NAMES.get(c, c.replace("_", " ").capitalize()), font=body, fill="#263d49")
        x = 225
        for s, color in zip(SPLITS, COLORS):
            width = round(450 * counts[s, c] / maximum)
            if width:
                draw.rectangle((x, y, x + width, y + 25), fill=color)
                x += width
        draw.text((x + 8, y + 3), f"{sum(counts[s, c] for s in SPLITS):,}", font=small, fill="#263d49")
        draw.text((225, y + 29), " / ".join(f"{counts[s, c]:,}" for s in SPLITS),
                  font=small, fill="#526574")
    draw.text((816, 127), "Selected photo sources", font=heading, fill="#142b38")
    draw.text((816, 158), "One primary source per photo. New sources are teal.", font=small, fill="#526574")
    max_source = max(sources.values(), default=1) or 1
    for i, (source, count) in enumerate(sources.most_common()):
        y = 194 + i * 25
        draw.text((816, y), source, font=small, fill="#263d49")
        width = round(190 * count / max_source)
        draw.rectangle((1058, y + 2, 1058 + width, y + 15),
                       fill="#247c86" if source in NEW_SOURCES else "#a3b5c0")
        draw.text((1064 + width, y), f"{count:,}", font=small, fill="#263d49")
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, optimize=True)


def with_combined(labels):
    labels = set(labels)
    if labels.intersection(("calculus", "plaque", "calculus_or_plaque")):
        labels.add("any_calculus_or_plaque")
    return labels


def family_balance(v1_rows, candidates):
    """Compare frozen v1 families with candidate families lacking a v1 link."""
    old = defaultdict(set)
    for row in v1_rows:
        if row["status"] == "accepted":
            old[row["photo_family_id"]].update(a["target"] for a in row["annotations"])

    families = defaultdict(list)
    for row in candidates:
        families[row["photo_family_id"]].append(row)
    without_strong_link = {family: rows for family, rows in families.items()
                           if not any(r["v1_matches"] for r in rows)}
    new = {family: rows for family, rows in without_strong_link.items()
           if not any(r["related_v1_splits"] for r in rows)}
    new_labels = [{c for row in rows for c in row["classes"]} for rows in new.values()]

    sources = {}
    for source in sorted({r["source"] for r in candidates}):
        groups = [[r for r in rows if r["source"] == source] for rows in new.values()]
        groups = [rows for rows in groups if rows]
        sources[source] = {
            "families": len(groups),
            "class_families": dict(Counter(c for rows in groups
                for c in with_combined({c for r in rows for c in r["classes"]}))),
            "source_label_families": dict(Counter(c for rows in groups
                for c in {c for r in rows for c in r["source_labels"]})),
        }
    return {
        "v1_families": len(old), "v2_unlinked_families": len(new),
        "excluded_related_only_families": len(without_strong_link) - len(new),
        "v1_class_families": dict(Counter(c for labels in old.values() for c in with_combined(labels))),
        "v2_class_families": dict(Counter(c for labels in new_labels for c in with_combined(labels))),
        "v2_families_without_mapped_labels": sum(not labels for labels in new_labels),
        "v2_sources": sources,
    }


def plot_family_balance(root, candidate_root):
    validate_export(root, verify_images=False)
    summary = json.loads((candidate_root / "summary.json").read_text(encoding="utf8"))
    v1_manifest = root / "manifest.jsonl"
    candidate_manifest = candidate_root / "manifest.jsonl"
    if (sha(v1_manifest) != summary["v1_manifest_sha256"]
            or sha(candidate_manifest) != summary["outputs_sha256"]["manifest.jsonl"]):
        raise ValueError("Family audit inputs do not match the saved hashes")
    with candidate_manifest.open(encoding="utf8") as stream:
        report = family_balance(read_manifest(root), list(map(json.loads, stream)))
    if (report["v2_unlinked_families"] + report["excluded_related_only_families"]
            != summary["candidate_groups_without_verified_v1_link"]):
        raise ValueError("Unlinked family count does not match the audit")
    report["input_sha256"] = {"v1_manifest": sha(v1_manifest), "candidate_manifest": sha(candidate_manifest)}
    report["note"] = ("V2 excludes candidate photo families with strong or broader related links to v1. "
                      "BMC code mappings are inferred. Combined calculus/plaque is not assigned to either class.")
    (candidate_root / "family_balance.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf8")

    targets = list(CLASSES) + ["any_calculus_or_plaque"]
    title, heading, body, small = font(29, True), font(19, True), font(15), font(13)
    colors = ("#247c86", "#e0a43b", "#6658a6")
    old, new = report["v1_class_families"], report["v2_class_families"]
    canvas = Image.new("RGB", (1240, 685), "#f3f6f8")
    d = ImageDraw.Draw(canvas)
    d.text((30, 18), "ToothPic class balance by photo family", font=title, fill="#142b38")
    d.text((30, 58), f"V1: {report['v1_families']:,} families   |   "
           f"V2 only: {report['v2_unlinked_families']:,} families with no known v1 link",
           font=body, fill="#435b69")
    for i, label in enumerate(("Frozen v1", "V2 unlinked")):
        x = 30 + i * 165
        d.rectangle((x, 92, x + 13, 105), fill=colors[i])
        d.text((x + 20, 89), label, font=body, fill="#263d49")
    maximum = max(max(old.get(c, 0), new.get(c, 0)) for c in targets) or 1
    for i, c in enumerate(targets):
        y = 132 + i * 63
        label = "any calculus or plaque" if c == "any_calculus_or_plaque" else c.replace("_", " ")
        d.text((30, y + 9), label, font=body, fill="#263d49")
        for j, counts in enumerate((old, new)):
            n = counts.get(c, 0)
            width = round(730 * n / maximum)
            if width:
                d.rectangle((230, y + j * 21, 230 + width, y + j * 21 + 15), fill=colors[j])
            d.text((237 + width, y + j * 21 - 2), f"{n:,}", font=small, fill="#263d49")
    d.text((30, 645), "Classes overlap. Combined calculus/plaque counts once in the any row only.",
           font=small, fill="#435b69")
    canvas.save(candidate_root / "family_balance.png", optimize=True)

    sources = report["v2_sources"]
    canvas = Image.new("RGB", (1450, 990), "#f3f6f8")
    d = ImageDraw.Draw(canvas)
    d.text((30, 18), "V2 photo families by source and class", font=title, fill="#142b38")
    d.text((30, 58), "Only families with no known v1 link. A family can appear in several sources.",
           font=body, fill="#435b69")
    series = [(source, sources.get(source, {}).get("class_families", {}))
              for source in ("sonata", "oralscan", "bmc")]
    for i, (label, _) in enumerate(series):
        x = 30 + i * 155
        d.rectangle((x, 92, x + 13, 105), fill=colors[i])
        d.text((x + 20, 89), label, font=body, fill="#263d49")
    maximum = max(counts.get(c, 0) for _, counts in series for c in targets) or 1
    for i, c in enumerate(targets):
        y = 137 + i * 82
        label = "any calculus or plaque" if c == "any_calculus_or_plaque" else c.replace("_", " ")
        d.text((30, y + 8), label, font=body, fill="#263d49")
        for j, (_, counts) in enumerate(series):
            n = counts.get(c, 0)
            width = round(580 * n / maximum)
            if width:
                d.rectangle((230, y + j * 20, 230 + width, y + j * 20 + 14), fill=colors[j])
            d.text((237 + width, y + j * 20 - 2), f"{n:,}", font=small, fill="#263d49")
    d.rounded_rectangle((930, 110, 1415, 805), 14, fill="white")
    y = 132
    for source in ("sonata", "bmc", "oralscan"):
        if source not in sources:
            continue
        stats = sources[source]
        d.text((952, y), source, font=heading, fill="#142b38")
        d.text((952, y + 27), f"{stats['families']:,} unlinked families", font=body, fill="#435b69")
        y += 60
        if source == "bmc":
            d.text((952, y), "Mask codes mapped by spatial agreement", font=body, fill="#435b69")
            y += 24
            labels = {f"{code} -> {target}": stats["source_label_families"].get(code, 0)
                      for code, target in (("mask_1", "gingivitis"), ("mask_2", "calculus"),
                                           ("mask_3", "caries"), ("mask_4", "caries"))}
        else:
            labels = {k: v for k, v in stats["source_label_families"].items()
                      if k in ("Fibroma", "Lesion", "Leukoplakia")}
        for label, count in sorted(labels.items()):
            d.text((965, y), f"{label}: {count:,}", font=body, fill="#263d49")
            y += 24
        y += 18
    d.text((30, 930), "OralScan combines calculus/plaque. BMC labels are inferred and need source confirmation.",
           font=body, fill="#435b69")
    canvas.save(candidate_root / "family_source_balance.png", optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OFFICIAL_ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--family-candidates", type=Path, help="Write family comparison plots into this audit directory")
    args = parser.parse_args()
    if args.family_candidates:
        if args.output:
            parser.error("--output cannot be used with --family-candidates")
        plot_family_balance(args.root, args.family_candidates)
    else:
        plot(args.root, args.output or Path("ml/results/dental_canonical_distribution.png"))
