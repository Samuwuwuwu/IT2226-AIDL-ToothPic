"""Import external COCO annotations with an explicit category mapping."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.annotation.prompts import Labels, read_yaml
from aidl_ml.annotation.schemas import save_annotations
from aidl_ml.datasets.coco import import_coco
from aidl_ml.datasets.manifest import SPLITS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="COCO JSON")
    parser.add_argument("--output", type=Path, required=True, help="New annotation JSON")
    parser.add_argument("--source", required=True)
    parser.add_argument("--category-map", type=Path, required=True, help="YAML category name to class or null")
    parser.add_argument("--source-split", choices=sorted(SPLITS))
    parser.add_argument("--reference-accepted", action="store_true",
                        help="Explicitly declare the mapped reference annotations complete and verified")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    try:
        records = import_coco(
            args.input, args.source, Labels.load(ROOT / "ml/configs/labels.yaml"),
            read_yaml(args.category_map), split=SPLITS.get(args.source_split),
            accept_imported=args.reference_accepted,
        )
        save_annotations(args.output, records)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Imported {len(records)} images to {args.output}")


if __name__ == "__main__":
    main()
