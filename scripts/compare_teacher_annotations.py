"""Compare teacher proposals or evaluate against explicitly reviewed references."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.annotation.evaluation import compare
from aidl_ml.annotation.schemas import load_annotations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--other", type=Path, required=True)
    parser.add_argument("--reference", action="store_true", help="Other contains completed reference reviews")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 0 < args.iou <= 1:
        parser.error("--iou must be greater than 0 and at most 1")
    try:
        result = compare(load_annotations(args.predictions), load_annotations(args.other),
                         iou_threshold=args.iou, reviewed_reference=args.reference)
        text = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.output:
            if args.output.exists():
                parser.error("Output already exists")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
        else:
            print(text, end="")
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
