"""Combine verified candidate query ranges and build the audit's local evidence."""

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import numpy as np

from aidl_ml.datasets.manifest import ImageStore
from audit_roboflow_candidates import (
    ARCHIVES, CACHE, REGISTRY, ROOT, Union, agreement, digest, draw_charts, load_lines,
    project_boxes, read_export, summarize, write_json, write_sheets,
)


def read_parts(parts, count):
    results, provenance, common = [], [], None
    for directory, start, stop in parts:
        directory, start, stop = Path(directory), int(start), int(stop)
        if start != len(results) or stop <= start:
            raise ValueError("Query ranges must be contiguous and ordered")
        config = json.loads((directory / "run_config.json").read_text(encoding="utf8"))
        if "query_range" in config:
            configured_start, configured_stop = config["query_range"]
            if start != configured_start or stop > configured_stop:
                raise ValueError("Shard range differs from its configuration")
        inputs = {k: config[k] for k in ("registry_sha256", "feature_metadata", "archive_sha256", "limit")}
        if common is not None and inputs != common:
            raise ValueError("Shard inputs differ")
        common = inputs
        h = hashlib.sha256()
        with (directory / "query_results.jsonl").open("rb") as stream:
            for i in range(start, stop):
                line = stream.readline()
                row = json.loads(line)
                if row["candidate_index"] != i:
                    raise ValueError("Shard checkpoint has a missing or repeated query")
                h.update(line)
                results.append(row)
        provenance.append({"directory": str(directory), "range": [start, stop],
                           "checkpoint_sha256": h.hexdigest(), "config": config})
    if len(results) != count:
        raise ValueError(f"Expected {count} queries, got {len(results)}")
    return results, provenance, common


def make_index(sheets):
    from html import escape

    cards = []
    for source in ARCHIVES:
        files = sorted(sheets.glob(f"{source}_*.jpg"))
        links = " ".join(f'<a href="sheets/{p.name}">{escape(p.stem)}</a>' for p in files)
        cards.append(f"<li><strong>{escape(source)}</strong> {links}</li>")
    return """<!doctype html><meta charset="utf-8"><title>Roboflow candidate review</title>
<style>body{font:16px system-ui;max-width:1000px;margin:2rem auto;padding:0 1rem;line-height:1.6}
li{margin:1rem 0}a{margin-right:.4rem}</style><h1>Roboflow candidate review</h1>
<p>Numbered pages show source boxes. Pair pages show matched photos side by side in their original orientations.
Colors follow caries red, calculus amber, hypodontia purple, ulcer cyan, discoloration green,
gingivitis pink and plaque blue. Samples are stratified for inspection and are not prevalence estimates.</p>
<ul>""" + "\n".join(cards) + "</ul>\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", nargs=3, action="append", required=True, metavar=("DIRECTORY", "START", "STOP"))
    parser.add_argument("--archives", type=Path, default=ROOT / "archives")
    parser.add_argument("--output", type=Path, default=Path("data/audits/roboflow_candidate_final_v3"))
    parser.add_argument("--results", type=Path, default=Path("ml/results/roboflow_candidate_audit_v3"))
    args = parser.parse_args()
    if (args.output / "matches.jsonl").exists() or (args.results / "source_inventory.json").exists():
        parser.error("Output already exists, choose a new directory")
    args.output.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        archives, candidates, inventory = {}, [], {}
        for source, name in ARCHIVES.items():
            path = args.archives / name
            archive = stack.enter_context(zipfile.ZipFile(path))
            archives[source] = archive
            rows, info = read_export(source, archive)
            inventory[source] = {**info, "archive_sha256": digest(path), "archive_bytes": path.stat().st_size,
                                 "images_scanned": len(rows)}
            candidates.extend(rows)
        results, provenance, common = read_parts(args.part, len(candidates))
        if common["limit"] is not None or common["registry_sha256"] != digest(REGISTRY):
            raise ValueError("Registry differs or a pilot shard was supplied")
        if common["archive_sha256"] != {s: v["archive_sha256"] for s, v in inventory.items()}:
            raise ValueError("Archives differ from the query shards")
        if common["feature_metadata"] != json.loads((CACHE / "features.json").read_text(encoding="utf8")):
            raise ValueError("Feature metadata differs from the query shards")
        old = sorted(load_lines(REGISTRY), key=lambda r: r["image_id"])
        stores = {ref: stack.enter_context(ImageStore(Path(ref)))
                  for ref in sorted({r["image_ref"]["path"] for r in old})}

        @lru_cache(maxsize=256)
        def raw_image(index):
            if index >= len(old):
                row = candidates[index - len(old)]
                return archives[row["source"]].read(row["member"])
            ref = old[index]["image_ref"]
            with stores[ref["path"]].open(ref["member"]) as stream:
                return stream.read()

        for i, row in enumerate(candidates):
            row["sha256"] = hashlib.sha256(raw_image(len(old) + i)).hexdigest()
            ref = results[i]["registry"]
            if ref and ref["transform"]:
                projected = project_boxes(row["boxes"], np.asarray(ref["transform"]))
                results[i]["agreement"] = agreement(projected or [], old[ref["index"]]["annotations"])
        groups = Union(len(candidates))
        for result in results:
            for link in result["candidate_links"]:
                groups.join(result["candidate_index"], link["index"])
        report = summarize(old, candidates, results, groups, inventory, None)
        with (args.output / "matches.jsonl").open("w", encoding="utf8") as out:
            for row, result in zip(candidates, results):
                out.write(json.dumps({"source": row["source"], "member": row["member"], "sha256": row["sha256"],
                                      "boxes": row["boxes"], **result}, separators=(",", ":")) + "\n")
        write_sheets(args.output, old, candidates, results, raw_image, groups)
        (args.output / "index.html").write_text(make_index(args.output / "sheets"), encoding="utf8")
        sources = {}
        for source, item in report["sources"].items():
            item = {k: v for k, v in item.items() if k != "swap_coverage"}
            item["registry_image_records_linked"] = item.pop("registry_families_linked")
            sources[source] = item
        totals = dict(report["totals"])
        totals["registry_image_records"] = totals.pop("registry_families")
        write_json(args.results / "source_inventory.json", {"sources": sources, "totals": totals,
            "method": "Registry links cover all registry image records, including inactive ones. "
                      "Candidate group counts are heuristic and can overlap across sources."})
        write_json(args.results / "reproducibility.json", {
            "parts": provenance, "finalizer_sha256": digest(Path(__file__)),
            "parser_sha256": digest(Path(__file__).with_name("audit_roboflow_candidates.py")),
            "note": "Image matching was computed independently of labels. Finalization reparses YOLO polygons "
                    "as bounding boxes and recomputes box agreement using saved image transforms."})
        with tempfile.TemporaryDirectory() as temp:
            draw_charts(Path(temp), report)
            shutil.copyfile(Path(temp) / "registry_overlap.png", args.results / "registry_overlap.png")
    print(f"Finalized {len(candidates)} candidates in {args.output}")


if __name__ == "__main__":
    main()
