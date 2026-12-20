"""Export annotation records to COCO or Ultralytics YOLO format."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.annotation.prompts import Labels
from aidl_ml.annotation.schemas import load_annotations
from aidl_ml.datasets.coco import export_coco
from aidl_ml.datasets.manifest import ImageStore
from aidl_ml.datasets.yolo import export_yolo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="ToothPic annotation JSON")
    parser.add_argument("--format", choices=["coco", "yolo"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--images", type=Path, help="Original image root or ZIP, required for YOLO")
    parser.add_argument("--include-proposed", action="store_true",
                        help="Explicitly export unreviewed proposals for inspection")
    args = parser.parse_args()
    if args.output.exists() and (args.format == "coco" or any(args.output.iterdir())):
        parser.error("Output must be new or empty")
    if args.format == "yolo" and not args.images:
        parser.error("--images is required for YOLO export")
    try:
        records = load_annotations(args.input)
        labels = Labels.load(ROOT / "ml/configs/labels.yaml")
        if args.format == "coco":
            export_coco(args.output, records, labels, reviewed_only=not args.include_proposed)
        else:
            with ImageStore(args.images) as store:
                counts = export_yolo(args.output, records, labels, store,
                                     include_proposed=args.include_proposed)
            print(f"Exported by source split: {counts}")
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
