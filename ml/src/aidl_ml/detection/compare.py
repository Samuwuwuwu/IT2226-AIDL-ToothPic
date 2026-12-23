"""Compare validation evaluations without opening test data."""

import argparse
import json
from pathlib import Path

from aidl_ml.detection import CLASSES


def compare(paths):
    reports = {}
    population = None
    for path in paths:
        report = json.loads(path.read_text(encoding="utf8"))
        if report["split"] != "val":
            raise ValueError("Model selection requires validation results")
        identity = (report.get("manifest_sha256"), report.get("dataset_sha256"))
        if not all(identity) or (population is not None and identity != population):
            raise ValueError("Validation reports must use the same frozen dataset")
        population = identity
        if path.parent.name in reports:
            raise ValueError("Duplicate report name")
        matrix = report.get("confusion_matrix", [])
        confusions = []
        if len(matrix) == len(CLASSES) + 1:
            for predicted, row in enumerate(matrix[:-1]):
                for actual, count in enumerate(row[:-1]):
                    if predicted != actual and count:
                        confusions.append({"reference": CLASSES[actual],
                                           "prediction": CLASSES[predicted], "count": int(count)})
        reports[path.parent.name] = {"checkpoint_sha256": report["checkpoint_sha256"],
            "imgsz": report.get("imgsz"), "manifest_sha256": identity[0],
            "overall": report["overall"], "image_level": report.get("image_level"),
            "image_level_closed_world_proxy": report.get("image_level_closed_world_proxy"),
            "sources": report.get("sources", {}),
            "class_confusions": sorted(confusions, key=lambda x: -x["count"])}
    return reports


def compact(reports):
    """Keep the scores needed for a small, class-level comparison."""
    result = {}
    for name, report in reports.items():
        box, image, proxy = report["overall"], report["image_level"], report["image_level_closed_world_proxy"]
        classes = {}
        for cls, values in box["classes"].items():
            p, r = values.get("precision", 0), values.get("recall", 0)
            f1 = values.get("f1", 2 * p * r / (p + r) if p + r else 0.0)
            row = {k: values[k] for k in ("ap50", "ap50_95", "reference_boxes") if k in values}
            row["f1"] = f1
            if image:
                row.update(image_recall=image["classes"][cls]["recall"],
                           positive_images=image["classes"][cls]["positive_images"])
            if proxy:
                row["image_proxy_f1"] = proxy["classes"][cls]["f1"]
            classes[cls] = row
        macro_f1 = box.get("macro_f1", sum(c["f1"] for c in classes.values()) / len(classes) if classes else 0.0)
        result[name] = {"checkpoint_sha256": report["checkpoint_sha256"],
                        "manifest_sha256": report["manifest_sha256"], "imgsz": report["imgsz"],
                        "box": {"map50": box["map50"], "map50_95": box["map50_95"], "macro_f1": macro_f1},
                        "image_recall": image["micro"]["recall"] if image else None,
                        "image_proxy_f1": proxy["micro"]["f1"] if proxy else None, "classes": classes}
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reports", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--compact", action="store_true", help="Keep aggregate and per-class scores only")
    args = p.parse_args()
    result = compare(args.reports)
    if args.compact:
        result = compact(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
