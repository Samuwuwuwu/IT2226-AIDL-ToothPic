"""Source-specific supervision for the dental localization pilots.

These are training views. The canonical annotations and their provenance stay intact.
"""

from aidl_ml.detection import CLASSES

LOCAL_CLASSES = ("caries", "calculus", "mouth_ulcer")

# Sources with candidate local boxes. This is a working hypothesis from the
# source sheets, and does not certify the clinical correctness of a box.
LOCAL_SOURCES = {
    "caries": {"hibogi", "kaggle", "lesi", "ods", "oral_diseases", "oral_diseases_2",
               "dentalmodel_v2", "lna_v6", "yolo_dental"},
    "calculus": {"lesi", "focused_calculus", "teeth_calculus", "oral_diseases_2", "lna_v6"},
    "mouth_ulcer": {"autooral", "oraltrid", "kaggle", "lesi", "oral_diseases",
                    "oral_diseases_2", "dentalmodel_v2", "oral_detector"},
}


def supervision_role(evidence):
    """Return the role of one source annotation in the proposed view."""
    target, source = evidence["target"], evidence.get("source")
    if target not in CLASSES:
        raise ValueError(f"Unknown target {target}")
    if evidence.get("mapping") == "combined_label_as_calculus" or (
            source == "dental_dataset" and target == "calculus"):
        return "ambiguous"
    if source in ("school", "school_pseudo") or evidence.get("kind") == "pseudo":
        return "image"
    if source in LOCAL_SOURCES.get(target, set()):
        return "local"
    if target in ("calculus", "caries", "mouth_ulcer", "gingivitis", "plaque", "tooth_discoloration"):
        return "coarse"
    return "image"


def same_target_evidence(annotation):
    """Use the selected annotation and aligned supporting source records."""
    return [annotation, *(a for a in annotation.get("merged_from", [])
                           if a.get("target") == annotation["target"])]


def image_supervision(annotations):
    """Keep supported positives and mask combined-only labels as unknown."""
    positive, ambiguous = set(), set()
    for annotation in annotations:
        evidence = same_target_evidence(annotation)
        if any(supervision_role(a) != "ambiguous" for a in evidence):
            positive.add(annotation["target"])
        else:
            ambiguous.add(annotation["target"])
    return positive, ambiguous - positive


def local_annotations(annotations):
    """Return local source boxes, or None if a known local target is ambiguous/coarse.

    Excluding the whole photo avoids teaching a known omitted local box as background.
    Nonlocal classes remain available to the image classifier.
    """
    selected = []
    for annotation in annotations:
        if annotation["target"] not in LOCAL_CLASSES:
            continue
        candidates = [a for a in same_target_evidence(annotation) if supervision_role(a) == "local"]
        if not candidates:
            return None
        # Prefer the aligned source box closest to the chosen canonical box.
        from aidl_ml.detection.review import iou

        selected.append(max(candidates, key=lambda a: iou(a["box"], annotation["box"])))
    return selected
