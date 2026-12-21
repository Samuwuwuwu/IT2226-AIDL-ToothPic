"""Adapters for the existing, frozen registry and candidate audit outputs."""

import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from aidl_ml.datasets.manifest import ImageStore
from aidl_ml.detection import CLASSES
from audit_dental_dataset_health import image_metrics
from audit_dental_pixel_quality import measure
from audit_dental_split_leakage import describe
from audit_roboflow_candidates import ARCHIVES, ROOT, gray, read_export, strong, verify_alignment
from build_dental_registry import canonical_class, project_boxes
from filter_dental_augmentations import preview
from match_dental_photo_families import file_hash

REGISTRY = Path("data/curated/dental_registry_v1/manifest.jsonl")
FAMILIES = Path("data/audits/dental_photo_families_v1/families.jsonl")
QUERIES = FAMILIES.with_name("queries.jsonl")
MATCHES = Path("data/audits/roboflow_candidate_final_v3/matches.jsonl")
PIXELS = Path("data/audits/dental_pixel_quality_v1/metrics.jsonl")
DECLARATIONS = Path("ml/results/detection_media_audit_v1/source_transforms.json")
REVIEW = Path("ml/results/dental_candidate_merge_v1/visual_review.json")
COLOR_REVIEW = Path("ml/results/dental_augmentation_filter_v1/visual_judgments.json")
REPRO = Path("ml/results/roboflow_candidate_audit_v3/reproducibility.json")
HEALTH = Path("data/audits/dental_dataset_health_v1/metrics.jsonl")
COLORS = Path("data/audits/dental_augmentation_screen_v3/metrics.jsonl")
TRIAGE = Path("ml/results/detection_media_audit_v1/visual_triage.json")
SAMPLE = Path("ml/runs/detection/media_audit_v1/sample.json")


def jsonl(path):
    with path.open(encoding="utf8") as stream:
        yield from map(json.loads, stream)


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


class Inputs:
    def __init__(self, stack):
        self.stack = stack
        self.stores = {}
        self.transforms = {}
        self.registry = sorted(jsonl(REGISTRY), key=lambda row: row["image_id"])
        self.candidates = list(jsonl(MATCHES))
        if any(r["candidate_index"] != i for i, r in enumerate(self.candidates)):
            raise ValueError("Candidate indices are incomplete or reordered")
        self.nodes = {}
        for r in self.registry:
            for evidence in r["evidence"]:
                for key in ("original", "projected"):
                    for annotation in evidence.get(key) or []:
                        if annotation["target"].startswith("extra:"):
                            target, basis = canonical_class(annotation["original_label"])
                            if basis != "source_mapping" and target in CLASSES:
                                annotation["original_target"] = annotation["target"]
                                annotation["target"], annotation["mapping"] = target, basis
            self.nodes[r["image_id"]] = {
                "id": r["image_id"], "sha256": r["sha256"], "ref": r["image_ref"],
                "source": r["source"], "name": r["name"], "evidence": r["evidence"],
                "selectable": True,
            }
        # The saved match index discarded unknown labels. Re-read the pinned
        # archives to recover labels covered by the current class policy.
        import zipfile
        recovered = {}
        for source, filename in ARCHIVES.items():
            with zipfile.ZipFile(ROOT / "archives" / filename) as archive:
                records, _ = read_export(source, archive)
            recovered.update({(source, row["member"]): row["boxes"] for row in records})
        self.candidate_ids = []
        for r in self.candidates:
            key = (r["source"], r["member"])
            if key not in recovered:
                raise ValueError(f"Candidate missing from pinned archive: {key}")
            r["boxes"] = recovered[key]
            key = hashlib.sha256(f'{r["source"]}\n{r["member"]}\n{r["sha256"]}'.encode()).hexdigest()
            ident = "candidate_" + key
            if ident in self.nodes:
                raise ValueError("Duplicate candidate identity")
            self.candidate_ids.append(ident)
            boxes = [{"target": a["target"], "original_label": a["label"], "box": a["box"],
                      "kind": a["kind"], "annotation_ref": r["member"],
                      "mapping": canonical_class(a["label"])[1]}
                     for a in r["boxes"] if a["target"] in CLASSES]
            self.nodes[ident] = {
                "id": ident, "sha256": r["sha256"], "source": r["source"], "name": r["member"],
                "ref": {"type": "zip", "path": (ROOT / "archives" / ARCHIVES[r["source"]]).as_posix(),
                        "member": r["member"]},
                "selectable": True,
                "evidence": [{"source": r["source"], "name": r["member"], "projected": boxes,
                              "original": boxes, "split": r["member"].split("/")[0],
                              "sha256": r["sha256"]}],
            }
        self.pixels = {r["sha256"]: r["metrics"] for r in jsonl(PIXELS) if "metrics" in r}
        self.spatial = {r["image_id"].removeprefix("img_"): r["spatial"] for r in jsonl(HEALTH)}
        self.colors = {r["image_id"].removeprefix("img_"): r["metrics"] for r in jsonl(COLORS)}
        self.declarations = {s: d.get("published_preprocessing", [])
                             for s, d in read_json(DECLARATIONS)["sources"].items()}
        for source, filename in ARCHIVES.items():
            import zipfile
            with zipfile.ZipFile(ROOT / "archives" / filename) as archive:
                for name in archive.namelist():
                    if name.endswith("README.roboflow.txt"):
                        lines = archive.read(name).decode("utf8", "replace").splitlines()
                        start = next((i for i, line in enumerate(lines)
                                      if "The following pre-processing" in line
                                      or "The following augmentation" in line
                                      or "No image augmentation" in line), len(lines))
                        self.declarations[source] = [line.strip() for line in lines[start:]
                                                     if line.strip().startswith("*")
                                                     or "augmentation" in line.lower()]
                        break
        self.visual = {}
        for path, severe in ((REVIEW, "severe"), (COLOR_REVIEW, "fried")):
            for ident, label in read_json(path)["labels_by_image_id"].items():
                if label == severe:
                    self.visual.setdefault(ident.removeprefix("img_"), []).append(path.as_posix())
        if TRIAGE.exists() and SAMPLE.exists():
            selection = read_json(SAMPLE)["selection"]
            for source, flags in read_json(TRIAGE)["observations"].items():
                for flag in ("R", "D", "N"):
                    for position in flags.get(flag, []):
                        ident = selection[source][position - 1]["id"]
                        self.visual.setdefault(ident.removeprefix("img_"), []).append(
                            TRIAGE.as_posix() + "#" + flag)

    def raw(self, ident):
        return self._raw(ident)

    @lru_cache(maxsize=64)
    def _raw(self, ident):
        node = self.nodes[ident]
        ref = node["ref"]
        if ref["path"] not in self.stores:
            self.stores[ref["path"]] = self.stack.enter_context(ImageStore(Path(ref["path"])))
        with self.stores[ref["path"]].open(ref["member"]) as stream:
            raw = stream.read()
        if hashlib.sha256(raw).hexdigest() != node["sha256"]:
            raise ValueError(f"Image hash mismatch: {ident}")
        return raw

    def graph_edges(self):
        exact, candidates, seen = [], [], {}
        registry_ids = {r["image_id"] for r in self.registry}
        covered = set()
        for family in jsonl(FAMILIES):
            members = family["members"]
            if not members or any(i not in registry_ids or i in covered for i in members):
                raise ValueError("Invalid saved photo family")
            covered.update(members)
            candidates.extend((members[0], i) for i in members[1:])
        if covered != registry_ids:
            raise ValueError("Saved photo families do not cover the registry")
        for r in self.registry:
            for digest in [r["sha256"], *(e["sha256"] for e in r["evidence"])]:
                if digest in seen:
                    exact.append((r["image_id"], seen[digest]))
                else:
                    seen[digest] = r["image_id"]
        for i, r in enumerate(self.candidates):
            ident = self.candidate_ids[i]
            if r["sha256"] in seen:
                exact.append((ident, seen[r["sha256"]]))
            else:
                seen[r["sha256"]] = ident
            if r["registry"] is not None:
                reference = self.registry[r["registry"]["index"]]["image_id"]
                candidates.append((ident, reference))
                if r["registry"]["transform"] is not None:
                    transform = np.asarray(r["registry"]["transform"])
                    self.transforms[ident, reference] = transform
                    self.transforms[reference, ident] = np.linalg.inv(transform)
            candidates.extend((ident, self.candidate_ids[link["index"]]) for link in r["candidate_links"])
        return exact, candidates

    def pairs(self):
        expected = [r["image_id"] for r in self.registry]
        count = 0
        for count, row in enumerate(jsonl(QUERIES), 1):
            if count > len(expected) or row["id"] != expected[count - 1]:
                raise ValueError("Photo query results do not match the registry")
            yield from row["pairs"]
        if count != len(expected):
            raise ValueError("Photo query results are incomplete")

    def assess(self, ident):
        node = self.nodes[ident]
        raw = self.raw(ident)
        try:
            with Image.open(io.BytesIO(raw)) as image:
                if image.format == "JPEG" and not raw.endswith(b"\xff\xd9"):
                    return None, None, None, []
                image.verify()
            metrics = self.pixels.get(node["sha256"]) or measure(raw)
            spatial = self.spatial.get(node["sha256"]) or image_metrics(raw)
            color = self.colors.get(node["sha256"])
            if color is None and metrics["high_saturation_fraction"] >= .04:
                color = preview(raw)
        except (ValueError, OSError, cv2.error):
            return None, None, None, []
        return metrics, spatial, color, self.visual.get(node["sha256"], [])

    def transform(self, source, target):
        if self.nodes[source]["sha256"] == self.nodes[target]["sha256"]:
            return np.eye(3)
        if (source, target) in self.transforms:
            return self.transforms[source, target]
        raw_a, raw_b = self.raw(source), self.raw(target)
        try:
            a, b = gray(raw_a), gray(raw_b)
        except (ValueError, cv2.error):
            return None
        bp, bd = describe(b)
        cv2.setRNGSeed(42)
        for flipped in (False, True):
            image = cv2.flip(a, 1) if flipped else a
            ap, ad = describe(image)
            proof = verify_alignment(ap, ad, image, bp, bd, b.shape, lambda: b, flipped)
            if strong(proof):
                return np.asarray(proof["transform"])
        return None

    def projected_evidence(self, members, selected):
        evidence, unresolved, pseudo = [], [], []
        for ident in members:
            node = self.nodes[ident]
            for e in node["evidence"]:
                if (e["source"] != "school" and e.get("projected") is None
                        and any(a["target"] in CLASSES and a.get("kind") != "pseudo"
                                for a in (e.get("original") or []))):
                    unresolved.append({"source": e["source"], "name": e["name"], "node": ident,
                                       "reason": "unprojected_source", "annotations": e["original"]})
            active = [(e, [a for a in (e.get("projected") or []) if a["target"] in CLASSES
                            and ((e["source"] == "school") == (a.get("kind") == "pseudo"))])
                      for e in node["evidence"]]
            active = [(e, boxes) for e, boxes in active if boxes]
            if not active:
                continue
            transform = self.transform(ident, selected)
            for e, boxes in active:
                projected = project_boxes(boxes, transform) if transform is not None else None
                if projected is None:
                    unresolved.append({"source": e["source"], "name": e["name"],
                                       "node": ident, "reason": "unverified_or_clipped_transform",
                                       "annotations": boxes})
                else:
                    if e["source"] == "school":
                        pseudo.extend({**a, "source": "school_pseudo", "source_image": e["name"]}
                                      for a in projected)
                    else:
                        evidence.append({"source": e["source"], "name": e["name"], "projected": projected})
        return evidence, unresolved, pseudo

    def fingerprints(self):
        paths = [REGISTRY, FAMILIES, QUERIES, MATCHES, PIXELS, HEALTH, COLORS, DECLARATIONS,
                 REVIEW, COLOR_REVIEW, REPRO, *(p for p in (TRIAGE, SAMPLE) if p.exists())]
        paths.extend(ROOT / "archives" / name for name in ARCHIVES.values())
        hashes = {path.as_posix(): file_hash(path) for path in paths}
        config = read_json(REPRO)["parts"][0]["config"]
        if config["feature_metadata"]["registry_sha256"] != hashes[REGISTRY.as_posix()]:
            raise ValueError("Candidate matches belong to a different registry")
        for source, expected in config["archive_sha256"].items():
            path = ROOT / "archives" / ARCHIVES[source]
            if hashes[path.as_posix()] != expected:
                raise ValueError(f"Candidate archive changed: {source}")
        family_run = read_json(FAMILIES.with_name("run.json"))
        if family_run["registry_sha256"] != hashes[REGISTRY.as_posix()]:
            raise ValueError("Photo matches belong to a different registry")
        return hashes
