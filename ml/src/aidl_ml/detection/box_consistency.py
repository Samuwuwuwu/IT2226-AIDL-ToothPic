"""Measure exported boxes and aligned source evidence without changing labels."""

from collections import Counter, defaultdict
from itertools import combinations
from math import ceil, floor, sqrt

from aidl_ml.detection.coarse_repair import repair_restored_coarse
from aidl_ml.detection.data import yolo_line
from aidl_ml.detection.family_merge import box_area, fraction_inside, merge_family_refined, same_region
from aidl_ml.detection.quality_view import deduplicate
from aidl_ml.detection.review import iou

SPLITS = ("train", "valid", "test")
MEASURES = ("width", "height", "area", "sqrt_area", "aspect", "short_px", "boxes_per_image")


def quantiles(values):
    """Linear percentiles, including the endpoints."""
    if not values:
        return {}
    values = sorted(values)

    def at(q):
        pos = (len(values) - 1) * q
        lo, hi = floor(pos), ceil(pos)
        return values[lo] + (values[hi] - values[lo]) * (pos - lo)

    return {name: round(at(q), 6) for name, q in
            (("min", 0), ("p10", .1), ("p25", .25), ("p50", .5),
             ("p75", .75), ("p90", .9), ("max", 1))}


def valid_box(box):
    return (isinstance(box, (list, tuple)) and len(box) == 4
            and 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)


def original_evidence(row):
    """Recover linked source boxes once, including unresolved variants."""
    groups = defaultdict(dict)

    def add(a):
        if not isinstance(a, dict) or not valid_box(a.get("box")):
            return
        if a.get("kind") == "pseudo" or a.get("source") in (None, "school", "school_pseudo"):
            return
        image = a.get("source_image") or a.get("annotation_ref") or ""
        index = a.get("source_box_index", tuple(a["box"]))
        groups[a["target"], a["source"], image][index] = a

    def visit(annotation):
        for a in annotation.get("merged_from", [annotation]):
            add(a)
        for a in annotation.get("related_evidence", []):
            for original in a.get("merged_from", [a]):
                add(original)
        for a in annotation.get("deduplicated_targets", []):
            visit(a)

    for annotation in row["annotations"]:
        visit(annotation)
    for item in row.get("unresolved", []):
        if item.get("reason") == "unmatched_variant":
            add(item.get("annotation"))
    return groups


def preferred_source_image(row):
    selected = row["decisions"][-1].get("node") if row.get("decisions") else None
    return next((m["name"] for m in row["members"] if m["node"] == selected), None)


def source_representatives(row, groups):
    """Choose one projected image per source and class, as the refined merge does."""
    chosen = {}
    preferred_name = preferred_source_image(row)
    for (target, source, name), boxes in sorted(groups.items()):
        key = target, source
        rank = (not (source == row["primary_source"] and name == preferred_name), -len(boxes), name)
        if key not in chosen or rank < chosen[key][0]:
            chosen[key] = rank, [a["box"] for a in boxes.values()]
    return {key: boxes for key, (_, boxes) in chosen.items()}


def replay_refined(row, groups):
    """Dry-run the existing merge on recoverable source evidence for this photo.

    The comparison is geometric. It never writes labels or changes the split.
    """
    images = defaultdict(list)
    for (_, source, name), boxes in sorted(groups.items()):
        images[source, name].extend(boxes.items())
    evidence, anchors = [], []
    preferred_name = preferred_source_image(row)
    for (source, name), records in sorted(images.items()):
        projected = [a for _, a in sorted(records, key=lambda item: str(item[0]).zfill(12))]
        evidence.append({"source": source, "name": name, "projected": projected})
        if source == row["primary_source"] and name == preferred_name:
            anchors.extend({"target": a["target"], "source": source, "source_image": name} for a in projected)
    rebuilt, _, _ = merge_family_refined(evidence, anchors)
    rebuilt, _ = deduplicate(rebuilt)
    before = Counter(yolo_line(a["target"], a["box"]) for a in row["annotations"] if a.get("kind") != "pseudo")
    after = Counter(yolo_line(a["target"], a["box"]) for a in rebuilt)
    return before - after, after - before


def contained_children(outer, others):
    """Use the existing refined merge's size and containment thresholds."""
    return [b for b in others if box_area(b) <= .65 * box_area(outer)
            and fraction_inside(b, outer) >= .85]


def broad_covers_separate(outer, others):
    inside = contained_children(outer, others)
    return any(not same_region(a, b, .15, .25)
               for i, a in enumerate(inside) for b in inside[i + 1:])


def compare_sources(left, right):
    """Match candidate boxes once per side using the existing region rule."""
    candidates = sorted(((iou(a, b), i, j) for i, a in enumerate(left)
                         for j, b in enumerate(right) if same_region(a, b)), reverse=True)
    used_left, used_right, matches = set(), set(), []
    for overlap, i, j in candidates:
        if i in used_left or j in used_right:
            continue
        used_left.add(i)
        used_right.add(j)
        ratio = max(box_area(left[i]), box_area(right[j])) / min(box_area(left[i]), box_area(right[j]))
        matches.append((overlap, ratio))
    return {"matches": matches,
            "left_broad": sum(broad_covers_separate(a, right) for a in left),
            "right_broad": sum(broad_covers_separate(b, left) for b in right)}


class BoxCollector:
    def __init__(self):
        self.boxes = defaultdict(list)
        self.image_counts = defaultdict(Counter)
        self.pairs = {}
        self.totals = Counter()
        self.replay = defaultdict(Counter)
        self.labels = defaultdict(Counter)
        self.geometry = defaultdict(Counter)
        self.repair_preview = Counter()
        self.preprocessing = defaultdict(Counter)

    def add_boxes(self, view, split, target, source, image_id, boxes, width, height):
        for group_split in (split, "all"):
            for group_source in (source, "ALL"):
                key = view, group_split, target, group_source
                self.image_counts[key][image_id] += len(boxes)
                for x1, y1, x2, y2 in boxes:
                    w, h = x2 - x1, y2 - y1
                    aspect = max(w * width / (h * height), h * height / (w * width))
                    self.boxes[key].append((w, h, w * h, sqrt(w * h), aspect,
                                            min(w * width, h * height) * 640 / max(width, height)))

    def add(self, row):
        if row["status"] != "accepted":
            return
        split, ident = row["split"], row["image_id"]
        width, height = row["metrics"]["width"], row["metrics"]["height"]
        exported = defaultdict(list)
        for a in row["annotations"]:
            if not valid_box(a.get("box")):
                raise ValueError("Invalid exported box")
            exported[a["target"], a["source"]].append(a["box"])
        self.totals[split + "_images"] += 1
        self.totals[split + "_boxes"] += sum(map(len, exported.values()))
        pre_key = split, row["primary_source"], row["originality"]
        self.preprocessing[pre_key]["photos"] += 1
        for target in {target for target, _ in exported}:
            self.preprocessing[pre_key][target] += 1
        if split == "train":
            _, removed = repair_restored_coarse(row["annotations"])
            self.repair_preview["images_changed"] += bool(removed)
            self.repair_preview.update(removed)
        for (target, source), boxes in exported.items():
            self.add_boxes("export", split, target, source, ident, boxes, width, height)
        by_target = defaultdict(list)
        for (target, _), boxes in exported.items():
            by_target[target].extend(boxes)
        for target, boxes in by_target.items():
            self.add_boxes("photo_primary", split, target, row["primary_source"], ident, boxes, width, height)

        groups = original_evidence(row)
        labels = Counter((target, source, a.get("original_label", ""), a.get("kind", ""), a.get("mapping", ""))
                         for (target, source, _), boxes in groups.items() for a in boxes.values())
        for key, count in labels.items():
            for group_split in (split, "all"):
                self.labels[(group_split, *key)].update(images=1, boxes=count)
        evidence = source_representatives(row, groups)
        before, after = replay_refined(row, groups)
        for group_split in (split, "all"):
            entry = self.replay[group_split]
            entry["images"] += 1
            entry["changed_images"] += bool(before or after)
            for label, n in before.items():
                entry["removed/" + label.split()[0]] += n
            for label, n in after.items():
                entry["added/" + label.split()[0]] += n
        for (target, source), boxes in evidence.items():
            self.add_boxes("source_representative", split, target, source, ident, boxes, width, height)
        by_class = defaultdict(dict)
        for (target, source), boxes in evidence.items():
            by_class[target][source] = boxes
        for target, sources in by_class.items():
            output_boxes = {yolo_line(target, a["box"]) for a in row["annotations"]
                            if a["target"] == target and a.get("kind") != "pseudo"}
            for source, boxes in sources.items():
                other_sources = [values for name, values in sources.items() if name != source]
                counts = Counter()
                for box in boxes:
                    multi = any(broad_covers_separate(box, others) for others in other_sources)
                    single = any(contained_children(box, others) for others in other_sources)
                    category = "multi" if multi else "single" if single else "no_contained"
                    counts[category + "_source_boxes"] += 1
                    if yolo_line(target, box) in output_boxes:
                        counts[category + "_exact_export"] += 1
                counts["source_boxes"] += len(boxes)
                for group_split in (split, "all"):
                    self.geometry[group_split, target, source].update(counts)
            for left, right in combinations(sorted(sources), 2):
                comparison = compare_sources(sources[left], sources[right])
                for group_split in (split, "all"):
                    key = group_split, target, left, right
                    entry = self.pairs.setdefault(key, {"images": 0, "left_broad": 0, "right_broad": 0,
                                                        "iou": [], "area_ratio": []})
                    entry["images"] += 1
                    entry["left_broad"] += comparison["left_broad"]
                    entry["right_broad"] += comparison["right_broad"]
                    for overlap, ratio in comparison["matches"]:
                        entry["iou"].append(overlap)
                        entry["area_ratio"].append(ratio)

    def box_rows(self):
        for key, boxes in sorted(self.boxes.items()):
            view, split, target, source = key
            counts = list(self.image_counts[key].values())
            row = {"view": view, "split": split, "class": target, "source": source,
                   "images": len(counts), "boxes": len(boxes),
                   "short_under_4px": sum(b[5] < 4 for b in boxes)}
            for measure, values in zip(MEASURES, (*zip(*boxes), counts)):
                row.update({measure + "_" + k: v for k, v in quantiles(values).items()})
            yield row

    def pair_rows(self):
        for (split, target, left, right), entry in sorted(self.pairs.items()):
            row = {"split": split, "class": target, "left_source": left, "right_source": right,
                   "shared_images": entry["images"], "matched_pairs": len(entry["iou"]),
                   "left_broad_multi": entry["left_broad"], "right_broad_multi": entry["right_broad"]}
            for measure in ("iou", "area_ratio"):
                values = quantiles(entry[measure])
                row.update({measure + "_" + k: values.get(k, "") for k in
                            ("min", "p10", "p25", "p50", "p75", "p90", "max")})
            yield row

    def geometry_rows(self):
        fields = ("source_boxes", "multi_source_boxes", "multi_exact_export",
                  "single_source_boxes", "single_exact_export",
                  "no_contained_source_boxes", "no_contained_exact_export")
        for (split, target, source), counts in sorted(self.geometry.items()):
            yield {"split": split, "class": target, "source": source,
                   **{field: counts[field] for field in fields}}

    def preprocessing_rows(self, classes):
        for (split, source, originality), counts in sorted(self.preprocessing.items()):
            yield {"split": split, "photo_source": source, "originality": originality,
                   "photos": counts["photos"], **{c: counts[c] for c in classes}}
