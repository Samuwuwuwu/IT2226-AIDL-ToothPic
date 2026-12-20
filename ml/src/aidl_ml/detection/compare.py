"""Compare validation evaluations without opening test data."""

import argparse
import json
from pathlib import Path

from aidl_ml.detection import CLASSES


def compare(paths):
    reports = {}
    for path in paths:
        report = json.loads(path.read_text(encoding="utf8"))
        if report["split"] != "val":
            raise ValueError("Model selection requires validation results")
        matrix = report.get("confusion_matrix", [])
        confusions = []
        if len(matrix) == len(CLASSES) + 1:
            for predicted, row in enumerate(matrix[:-1]):
                for actual, count in enumerate(row[:-1]):
                    if predicted != actual and count:
                        confusions.append({"reference": CLASSES[actual],
                                           "prediction": CLASSES[predicted], "count": int(count)})
        reports[path.parent.name] = {"checkpoint_sha256": report["checkpoint_sha256"],
            "overall": report["overall"], "sources": report.get("sources", {}),
            "class_confusions": sorted(confusions, key=lambda x: -x["count"])}
    return reports


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reports", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = compare(args.reports)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
