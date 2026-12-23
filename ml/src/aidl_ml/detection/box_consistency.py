"""Measure exported boxes and aligned source evidence without changing labels."""

from collections import Counter, defaultdict
from itertools import combinations
from math import ceil, floor, sqrt

from aidl_ml.detection import CLASSES
from aidl_ml.detection.coarse_repair import repair_restored_coarse
from aidl_ml.detection.data import SOURCE_SCOPES, yolo_line
from aidl_ml.detection.family_merge import box_area, fraction_inside, merge_family_refined, same_region, union_box
from aidl_ml.detection.quality_view import deduplicate
from aidl_ml.detection.review import iou


def source_box_evidence(annotation):
    """One projected box per recorded source for the same merged target."""
    sources = {}
    for item in annotation.get("merged_from", []):
        source = item.get("source")
        if (source not in (None, "school", "school_pseudo") and item.get("kind") != "pseudo"
                and item.get("target") == annotation["target"]):
            sources.setdefault(source, item["box"])
    return list(sources.items())


def box_medoid(boxes):
    """Choose the recorded box with the greatest total IoU to the others."""
    return max(boxes, key=lambda b: sum(iou(b, other) for other in boxes))


def source_box_medoid(annotation):
    evidence = source_box_evidence(annotation)
    if len(evidence) < 3:
        return None
    selected = box_medoid([box for _, box in evidence])
    return next((source, box) for source, box in evidence if box is selected)


def geometry_holdout(rows):
    """Compare box aggregation with each recorded source held out in turn."""
    scores, changes = defaultdict(list), defaultdict(list)
    for row in rows:
        if row.get("status") != "accepted" or row.get("split") != "train":
            continue
        for a in row["annotations"]:
            evidence = source_box_evidence(a)
            if len(evidence) < 3:
                continue
            boxes = [box for _, box in evidence]
            medoid = box_medoid(boxes)
            changes[a["target"]].append((iou(a["box"], medoid), box_area(a["box"]) / box_area(medoid)))
            for i, held in enumerate(boxes):
                others = boxes[:i] + boxes[i + 1:]
                current = others[0]
                for box in others[1:]:
                    if iou(current, box) >= .5:
                        current = union_box(current, box)
                scores[a["target"]].append((iou(current, held), iou(box_medoid(others), held)))
    return {c: {"targets": len(changes[c]), "source_holdouts": len(scores[c]),
                "current_mean_iou": sum(x for x, _ in scores[c]) / len(scores[c]) if scores[c] else None,
                "medoid_mean_iou": sum(y for _, y in scores[c]) / len(scores[c]) if scores[c] else None,
                "export_medoid_iou_below_0_9": sum(x < .9 for x, _ in changes[c]),
                "median_export_to_medoid_area": quantiles([y for _, y in changes[c]]).get("p50")}
            for c in CLASSES}


def source_scope_gaps(rows):
    """Count classes another source records on the same training photo."""
    totals, missing, by_source = Counter(), Counter(), Counter()
    for row in rows:
        if row.get("status") != "accepted" or row.get("split") != "train":
            continue
        observed = defaultdict(set)
        for a in row["annotations"]:
            for e in [*a.get("merged_from", []), *a.get("related_evidence", [])]:
                source = e.get("source")
                if source in SOURCE_SCOPES and e.get("kind") != "pseudo":
                    observed[source].add(e["target"])
        if len(observed) < 2:
            continue
        all_classes = set().union(*observed.values())
        for source, classes in observed.items():
            for target in all_classes & set(SOURCE_SCOPES[source]):
                totals[target] += 1
                if target not in classes:
                    missing[target] += 1
                    by_source[source, target] += 1
    return {"classes": {c: {"in_scope_comparisons": totals[c], "missing_in_source": missing[c]} for c in CLASSES},
            "source_gaps": [{"source": s, "class": c, "count": n} for (s, c), n in by_source.most_common()]}


def augmentation_retention(rows, size=640, trials=32, seed=42):
    """Estimate box retention under the training affine transform and YOLO filter."""
    import numpy as np
    from ultralytics.data.augment import RandomPerspective

    boxes, classes = [], []
    for row in rows:
        if row.get("status") != "accepted" or row.get("split") != "train":
            continue
        w, h = row["metrics"]["width"], row["metrics"]["height"]
        ratio = size / max(w, h)
        offset = np.array([(size - w * ratio) / 2, (size - h * ratio) / 2] * 2)
        for a in row["annotations"]:
            boxes.append(np.array(a["box"]) * np.array([w, h, w, h]) * ratio + offset)
            classes.append(a["target"])
    if not boxes:
        return {}
    boxes, classes = np.asarray(boxes), np.asarray(classes)
    short = np.minimum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    results = {}
    for amount in (.5, .2):
        rng = np.random.default_rng(seed)  # Use the same draws for both scale ranges.
        kept, tiny = np.zeros(len(boxes)), np.zeros(len(boxes))
        for _ in range(trials):
            u = rng.uniform(-1, 1, (3, len(boxes)))
            scale = (1 + amount * u[0])[:, None]
            shift = np.stack([size * .1 * u[1], size * .1 * u[2]] * 2, axis=1)
            out = np.clip((boxes - size / 2) * scale + size / 2 + shift, 0, size)
            ok = RandomPerspective.box_candidates((boxes * scale).T, out.T)
            kept += ok
            tiny += ok & (np.minimum(out[:, 2] - out[:, 0], out[:, 3] - out[:, 1]) < 8)
        results[str(amount)] = {c: {
            "boxes": int((classes == c).sum()), "small_under_16": int(((classes == c) & (short < 16)).sum()),
            "drop_rate": float(1 - kept[classes == c].mean() / trials),
            "small_drop_rate": float(1 - kept[(classes == c) & (short < 16)].mean() / trials)
                if ((classes == c) & (short < 16)).any() else None,
            "retained_under_8_rate": float(tiny[classes == c].mean() / trials),
        } for c in CLASSES if (classes == c).any()}
    return results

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
