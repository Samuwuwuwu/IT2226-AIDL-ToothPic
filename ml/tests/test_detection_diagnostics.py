from aidl_ml.detection.diagnostics import audit_coverage, match_boxes, select_examples


def test_matching_uses_class_and_one_to_one_iou():
    box = [0.1, 0.1, 0.5, 0.5]
    annotations = [{"target": "caries", "box": box}, {"target": "calculus", "box": box}]
    predictions = [{"target": "caries", "box": box}, {"target": "caries", "box": box},
                   {"target": "plaque", "box": box}]
    matches, extra, missed = match_boxes(annotations, predictions)
    assert len(matches) == 1
    assert len(extra) == 2
    assert missed == [1]


def test_coverage_marks_missing_labels_as_unknown():
    rows = [{"sources": ["lesi"], "ignored_regions": [], "source_annotations": [
        {"target": "caries", "source": "lesi", "kind": "source_yolo", "box": [0, 0, 1, 1]}]}]
    audit = audit_coverage(rows)
    assert audit["sources"]["lesi"]["classes"]["calculus"]["in_scope_without_reference"] == 1
    assert audit["sources"]["lesi"]["classes"]["plaque"]["assumed_scope_images"] == 0


def test_examples_are_distinct_and_prefer_source_diversity():
    items = [{"image_id": str(i), "class": "caries", "outcome": "TP", "index": 0,
              "source": source} for i, source in enumerate(["a", "a", "b", "c"])]
    selected = select_examples(items, 3, 42)
    assert len({item["source"] for item in selected}) == 3
    assert selected == select_examples(items, 3, 42)
