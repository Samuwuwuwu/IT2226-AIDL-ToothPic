"""Build the dental manifest from source and training-only teacher evidence."""

from collections import Counter, defaultdict
from copy import deepcopy

from aidl_ml.detection import CLASSES
from aidl_ml.detection.dataset_families import group_id, photo_graph
from aidl_ml.detection.dataset_quality import originality, quality_decision, representative_rank
from aidl_ml.detection.family_merge import merge_family_refined, same_region
from aidl_ml.detection.quality import inspect_boxes
from aidl_ml.detection.quality_view import deduplicate

HOLDOUT_ORIGINS = {"source_native", "source_unaugmented"}
SOURCE_OWNERS = {
    "caries": ("sonata",),
    "calculus": ("sonata",),
    "hypodontia": ("dental_dataset", "lna_v6", "hypodontia"),
    "mouth_ulcer": ("lesi", "oraltrid", "autooral"),
    "tooth_discoloration": ("oral_diseases_2", "sonata"),
    "gingivitis": ("gingivitisseg", "lesi"),
    "plaque": (),
}


def choose_source_evidence(evidence, policy=None):
    """Choose one allowed annotation source per class and photo family."""
    if policy is None:
        return evidence
    selected_source = {}
    for target, sources in policy.items():
        present = {e["source"] for e in evidence if any(a["target"] == target for a in e["projected"])}
        selected_source[target] = next((source for source in sources if source in present), None)
    result = []
    for e in evidence:
        boxes = [a for a in e["projected"] if selected_source.get(a["target"]) == e["source"]]
        if boxes:
            result.append({**e, "projected": boxes})
    return result


def attach_school_pseudo(source_boxes, pseudo_boxes):
    """Link unambiguous teacher matches and keep distinct training targets."""
    result = deepcopy(source_boxes)
    teachers, _ = deduplicate([{**a, "merged_from": [a], "related_evidence": []} for a in pseudo_boxes])
    links = [[i for i, a in enumerate(result) if a["target"] == teacher["target"]
              and same_region(a["box"], teacher["box"])] for teacher in teachers]
    incoming = Counter(i for matches in links for i in matches)
    for teacher, matches in zip(teachers, links):
        if len(matches) == 1 and incoming[matches[0]] == 1:
            result[matches[0]].setdefault("related_evidence", []).append(teacher)
        else:
            result.append({**teacher, "kind": "pseudo"})
    return result


def build_records(inputs, allocate, seed=42, progress=print):
    source_policy = SOURCE_OWNERS if getattr(inputs, "v2_policy", False) else None
    exact, links, split_only = inputs.graph_edges()
    photos, splits = photo_graph(inputs.nodes, exact, inputs.pairs(), links, split_only)
    split_of = {ident: group_id("split_", members) for members in splits for ident in members}
    records = []
    for number, members in enumerate(photos, 1):
        if number % 1000 == 0:
            progress(f"Preparing {number}/{len(photos)} photo families")
        nodes = [inputs.nodes[i] for i in members]
        photo_id = group_id("photo_", members)
        evidence_refs = [{"node": n["id"], "sha256": n["sha256"], "source": n["source"],
                          "name": n["name"], "ref": n["ref"]} for n in nodes]
        base = {"photo_family_id": photo_id, "split_group_id": split_of[members[0]],
                "members": evidence_refs, "supervision": "source_positive_only",
                "source_memberships": [{"node": n["id"], "source": e["source"], "name": e["name"],
                    "split": e.get("split"), "sha256": e.get("sha256")}
                    for n in nodes for e in n["evidence"]]}
        has_allowed_source_box = any(
            e["source"] in source_policy.get(a["target"], ())
            for n in nodes for e in n["evidence"] for a in (e.get("projected") or [])) if source_policy else any(
            a["target"] in CLASSES and ((e["source"] == "school") == (a.get("kind") == "pseudo"))
            for n in nodes for e in n["evidence"] for a in (e.get("projected") or []))
        has_normal_control = bool(source_policy) and any(n.get("normal_control") for n in nodes)
        if not has_allowed_source_box and not has_normal_control:
            records.append({**base, "status": "excluded", "reason": "no_projectable_source_boxes"})
            continue

        candidate_nodes = [n for n in nodes if n.get("normal_control")] if not has_allowed_source_box else nodes
        ranked = sorted(({**n, "originality": originality(n["name"], n["source"], inputs.declarations),
                          "quality_reasons": []} for n in nodes), key=representative_rank)
        if has_normal_control and not has_allowed_source_box:
            ranked = sorted(({**n, "originality": originality(n["name"], n["source"], inputs.declarations),
                              "quality_reasons": []} for n in candidate_nodes), key=representative_rank)
        decisions, selected = [], None
        for candidate in ranked:
            if not candidate["selectable"]:
                continue
            ident = candidate["id"]
            metrics, spatial, color, recorded = inputs.assess(ident)
            if metrics is None:
                decisions.append({"node": ident, "quality_reasons": ["decode_failed"]})
                continue
            origin = originality(candidate["name"], candidate["source"], inputs.declarations, spatial)
            reasons = quality_decision(metrics, color, ["recorded_severe_media"] if recorded else [])
            decisions.append({"node": ident, "originality": origin, "quality_reasons": reasons,
                              "recorded_evidence": recorded})
            if reasons or origin == "transformed":
                continue
            selected = {**candidate, "originality": origin, "metrics": metrics,
                        "spatial": spatial, "color": color}
            break
        if selected is None:
            records.append({**base, "status": "excluded", "reason": "no_suitable_photo",
                            "decisions": decisions})
            continue

        evidence, unresolved, pseudo = inputs.projected_evidence(members, selected["id"])
        evidence = choose_source_evidence(evidence, source_policy)
        is_normal = has_normal_control and not has_allowed_source_box
        if is_normal:
            pseudo = []
        anchors = [{**a, "source": e["source"], "source_image": e["name"]}
                   for e in evidence for a in e["projected"]
                   if e["name"] == selected["name"] and e["source"] == selected["source"]]
        boxes, merge_stats, variants = merge_family_refined(evidence, anchors)
        boxes, duplicates = deduplicate(boxes)
        unresolved.extend({"reason": "unmatched_variant", "annotation": a} for a in variants)
        flags = inspect_boxes(boxes or pseudo, (selected["metrics"]["width"], selected["metrics"]["height"]))
        critical = [f for f in flags if f["severity"] == "critical"]
        classes = sorted({a["target"] for a in boxes})
        row = {**base, "image_id": "img_" + selected["sha256"], "sha256": selected["sha256"],
               "image_ref": selected["ref"], "primary_source": selected["source"],
               "originality": selected["originality"], "metrics": selected["metrics"],
               "decisions": decisions, "annotations": boxes, "pseudo_annotations": pseudo, "unresolved": unresolved,
               "merge_stats": dict(merge_stats), "deduplicated": dict(duplicates),
               "annotation_flags": flags, "coverage_assumed": classes,
               "unknown_classes": sorted(set(CLASSES) - set(classes)),
               "normal_control": is_normal, "image_labels": {"normal": is_normal}}
        if not (boxes or pseudo) and not is_normal or critical:
            row.update(status="excluded", reason="critical_annotation_conflict" if critical else "no_merged_boxes")
        else:
            if is_normal:
                row["coverage_assumed"] = list(CLASSES)
                row["unknown_classes"] = []
                row["supervision"] = "normal_all_zero_control"
            row["status"] = "accepted"
        records.append(row)
    assign_splits(records, allocate, seed)
    return records


def assign_splits(records, allocate, seed):
    """Use the existing pooled allocator, keeping unverified originals out of holdouts."""
    groups = defaultdict(list)
    for r in records:
        if r["status"] == "accepted":
            groups[r["split_group_id"]].append(r)
    def source_boxes(row):
        boxes = deepcopy([a for a in row["annotations"] if a.get("kind") != "pseudo"])
        for a in boxes:
            if "related_evidence" in a:
                a["related_evidence"] = [e for e in a["related_evidence"] if e.get("source") != "school_pseudo"]
        return boxes

    units = [{"image_id": ident, "primary_source": min(r["primary_source"] for r in rows),
              "normal_control": (all(r.get("normal_control") for r in rows)
                                 and not any(source_boxes(r) for r in rows)),
              "annotations": [a for r in rows for a in (source_boxes(r) or r.get("pseudo_annotations", []))]}
             for ident, rows in sorted(groups.items())]
    allocate(units, seed)
    eligible = {ident for ident, rows in groups.items()
                if all(r["originality"] in HOLDOUT_ORIGINS
                       and (source_boxes(r) or r.get("normal_control")) for r in rows)}
    # Swap eligible training groups into holdouts where possible. Keep the
    # allocator's group counts and prefer the same class stratum.
    from aidl_ml.detection.dataset_families import group_id
    by_id = {u["image_id"]: u for u in units}
    targets = {i: {a["target"] for a in u["annotations"]} for i, u in by_id.items()}
    for ident in sorted(by_id):
        unit = by_id[ident]
        if unit["split"] == "train" or ident in eligible:
            continue
        replacements = [i for i in eligible if by_id[i]["split"] == "train"]
        if replacements:
            other = min(replacements, key=lambda i: (targets[i] != targets[ident],
                        by_id[i]["primary_source"] != unit["primary_source"],
                        group_id(f"{seed}_", [i])))
            by_id[other]["split"], unit["split"] = unit["split"], "train"
        else:
            unit["split"] = "train"
    for ident, rows in groups.items():
        split = by_id[ident]["split"]
        for row in rows:
            row["group_split"] = split
            source = source_boxes(row)
            if split != "train" and row["originality"] not in HOLDOUT_ORIGINS:
                row.update(status="excluded", reason="unverified_original_in_holdout", split=None)
            else:
                row["split"] = split
                pseudo = row.get("pseudo_annotations", []) if split == "train" else []
                row["annotations"] = attach_school_pseudo(source, pseudo) if pseudo else source
                classes = sorted({a["target"] for a in row["annotations"]})
                row["coverage_assumed"] = list(CLASSES) if row.get("normal_control") else classes
                row["unknown_classes"] = [] if row.get("normal_control") else sorted(set(CLASSES) - set(classes))
                row["image_labels"] = {"normal": bool(row.get("normal_control"))}
                row["supervision"] = (("source_and_pseudo" if source else "school_pseudo_only") if pseudo
                                       else "normal_all_zero_control" if row.get("normal_control")
                                       else "source_positive_only")
    validate_splits(records)


def validate_splits(records):
    groups, images = {}, set()
    for row in records:
        if row["status"] != "accepted":
            continue
        ident, group, split = row["image_id"], row["split_group_id"], row["split"]
        if ident in images or groups.setdefault(group, split) != split:
            raise ValueError("Duplicate image or cross-split photo group")
        if split not in {"train", "valid", "test"}:
            raise ValueError("Invalid split")
        if split != "train" and row["originality"] not in HOLDOUT_ORIGINS:
            raise ValueError("Unverified original in holdout")
        if split != "train" and any(a.get("kind") == "pseudo" for a in row["annotations"]):
            raise ValueError("Teacher labels cannot enter holdouts")
        images.add(ident)
    return True


def summarize(records):
    counts = Counter((r["status"], r.get("reason", r.get("split", ""))) for r in records)
    classes = Counter((r["split"], a["target"]) for r in records if r["status"] == "accepted"
                      for a in r["annotations"])
    return {"records": len(records), "counts": {"/".join(k): v for k, v in sorted(counts.items())},
            "boxes": {"/".join(k): v for k, v in sorted(classes.items())}}
