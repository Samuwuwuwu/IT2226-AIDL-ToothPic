"""Re-run the existing registry audit for one newly integrated dental source."""

import argparse
from pathlib import Path

import audit_roboflow_candidates as audit
from dental_dataset_inputs import NEW_SOURCES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=NEW_SOURCES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.output.exists():
        parser.error("output must be a new directory")
    archive = NEW_SOURCES[args.source]["archive"]
    audit.ARCHIVES = {args.source: archive.name}
    args.archives = archive.parent
    args.results = args.limit = args.start = args.stop = None
    args.resume = False
    audit.run(args)


if __name__ == "__main__":
    main()
