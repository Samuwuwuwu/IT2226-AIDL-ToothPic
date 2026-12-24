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
NEW_SOURCES = {
    "dentalmodel_v2": {
        "archive": Path("data/external/roboflow/DentalModel.v2i.yolov8.zip"),
        "audit": Path("data/audits/dentalmodel_v2_candidate_audit"),
    },
    "lna_v6": {
        "archive": Path("data/external/roboflow/Dental_Data_LnA.v6i.coco-segmentation.zip"),
        "audit": Path("data/audits/lna_v6_candidate_audit"),
    },
}
CROSS_AUDIT = Path("data/audits/dental_new_source_links_v1")
V2_INVENTORY = Path("data/detection/v2_working/manifest.jsonl")
HEALTHY_ROWS = Path("ml/runs/shortcut_study_v1/rows.json")
SONATA_LABELS = {"Caries": "caries", "Calculus": "calculus",
                 "Mouth_Ulcer": "mouth_ulcer", "Tooth_Discoloration": "tooth_discoloration"}


def candidate_archive(source):
    return NEW_SOURCES[source]["archive"] if source in NEW_SOURCES else ROOT / "archives" / ARCHIVES[source]


def candidate_matches():
    """Combine independently indexed audits without changing their saved indices."""
    rows = []
    paths = [MATCHES, *(s["audit"] / "matches.jsonl" for s in NEW_SOURCES.values())]
    for path in paths:
        offset = len(rows)
        for i, row in enumerate(jsonl(path)):
            if row["candidate_index"] != i:
                raise ValueError(f"Candidate indices are incomplete or reordered: {path}")
            row["candidate_index"] += offset
            for link in row["candidate_links"]:
                link["index"] += offset
            rows.append(row)
    if len({(r["source"], r["member"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate candidate identity")
    return rows


def jsonl(path):
    with path.open(encoding="utf8") as stream:
        yield from map(json.loads, stream)


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


class Inputs:
    def __init__(self, stack, v2_policy=False):
        self.stack = stack
        self.v2_policy = v2_policy
        self.stores = {}
        self.transforms = {}
        self.registry = sorted(jsonl(REGISTRY), key=lambda row: row["image_id"])
        self.candidates = candidate_matches()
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
                "source": "school_normal" if v2_policy and r.get("school_normal_label_only") else r["source"],
                "name": r["name"], "evidence": r["evidence"],
                "selectable": True, "normal_control": bool(r.get("school_normal_label_only")),
            }
        # The saved match index discarded unknown labels. Re-read the pinned
        # archives to recover labels covered by the current class policy.
        import zipfile
        recovered = {}
        sources = sorted({r["source"] for r in self.candidates})
        for source in sources:
            with zipfile.ZipFile(candidate_archive(source)) as archive:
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
                      "mapping": ("source_alias" if r["source"] == "lna_v6" and a["label"] == "discoloration"
                                  else canonical_class(a["label"])[1])}
                     for a in r["boxes"] if a["target"] in CLASSES]
            self.nodes[ident] = {
                "id": ident, "sha256": r["sha256"], "source": r["source"], "name": r["member"],
                "ref": {"type": "zip", "path": candidate_archive(r["source"]).as_posix(),
                        "member": r["member"]},
                "selectable": True,
                "evidence": [{"source": r["source"], "name": r["member"], "projected": boxes,
                              "original": boxes, "split": r["member"].split("/")[0],
                              "sha256": r["sha256"]}],
            }
        self.v2_sonata_rows = []
        self.normal_groups = {}
        if v2_policy:
            self._add_sonata()
            self._add_healthy_controls()
        self.pixels = {r["sha256"]: r["metrics"] for r in jsonl(PIXELS) if "metrics" in r}
        self.spatial = {r["image_id"].removeprefix("img_"): r["spatial"] for r in jsonl(HEALTH)}
        self.colors = {r["image_id"].removeprefix("img_"): r["metrics"] for r in jsonl(COLORS)}
        self.declarations = {s: d.get("published_preprocessing", [])
                             for s, d in read_json(DECLARATIONS)["sources"].items()}
        for source in sources:
            import zipfile
            with zipfile.ZipFile(candidate_archive(source)) as archive:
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
        if ref.get("type") == "file":
            raw = Path(ref["path"]).read_bytes()
        else:
            if ref["path"] not in self.stores:
                self.stores[ref["path"]] = self.stack.enter_context(ImageStore(Path(ref["path"])))
            with self.stores[ref["path"]].open(ref["member"]) as stream:
                raw = stream.read()
        if hashlib.sha256(raw).hexdigest() != node["sha256"]:
            raise ValueError(f"Image hash mismatch: {ident}")
        return raw

    def _add_sonata(self):
        """Load Sonata native boxes and the already-built V2 family links."""
        seen = set()
        by_photo, by_split = {}, {}
        for row in jsonl(V2_INVENTORY):
            if row["source"] != "sonata":
                continue
            image_path = Path(row["image"])
            label_path = Path("data/external/research_candidates/sonata_detection_95a4034/label") / Path(row["id"]).name
            annotation_raw = label_path.read_bytes()
            if hashlib.sha256(annotation_raw).hexdigest() != row["annotation_sha256"]:
                raise ValueError(f"Sonata annotation hash mismatch: {label_path}")
            data = json.loads(annotation_raw)
            boxes = []
            for shape in data.get("shapes", []):
                target = SONATA_LABELS.get(shape.get("label"))
                points = shape.get("points") or []
                if target not in CLASSES or len(points) < 2:
                    continue
                xs, ys = zip(*points)
                width, height = data["imageWidth"], data["imageHeight"]
                lo_x, hi_x = max(0., min(xs) / width), min(1., max(xs) / width)
                lo_y, hi_y = max(0., min(ys) / height), min(1., max(ys) / height)
                if hi_x <= lo_x or hi_y <= lo_y:
                    continue
                boxes.append({"target": target, "original_label": shape["label"],
                              "box": [lo_x, lo_y, hi_x, hi_y], "kind": "source_labelme",
                              "mapping": "source_mapping", "annotation_ref": label_path.as_posix()})
            ident = "sonata_" + row["image_sha256"]
            if ident in seen:
                continue
            seen.add(ident)
            raw = image_path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["image_sha256"]:
                raise ValueError(f"Sonata image hash mismatch: {row['id']}")
            name = image_path.name
            evidence = {"source": "sonata", "name": name, "split": None,
                        "sha256": row["image_sha256"], "original": boxes, "projected": boxes}
            self.nodes[ident] = {"id": ident, "sha256": row["image_sha256"], "ref":
                {"type": "file", "path": image_path.as_posix()}, "source": "sonata",
                "name": name, "evidence": [evidence], "selectable": True, "normal_control": False}
            self.v2_sonata_rows.append({**row, "node_id": ident})
            by_photo.setdefault(row["photo_family_id"], []).append(ident)
            by_split.setdefault(row["split_group_id"], []).append(ident)
        self.sonata_photo_groups = list(by_photo.values())
        self.sonata_split_groups = list(by_split.values())

    def _add_healthy_controls(self):
        """Use the already-deduplicated healthy MIO images as all-zero controls."""
        metadata = read_json(HEALTHY_ROWS)
        rows = metadata["rows"][metadata["canonical_count"]:]
        groups = {}
        seen = set()
        self.mio_archive_paths = set()
        for row in rows:
            if row.get("source") != "mio" or row.get("label") != "healthy":
                continue
            ident = "mio_healthy_" + row["sha256"]
            if ident in seen:
                continue
            seen.add(ident)
            self.mio_archive_paths.add(row["archive"])
            ref = {"type": "zip", "path": row["archive"], "member": row["member"]}
            self.nodes[ident] = {"id": ident, "sha256": row["sha256"], "ref": ref,
                "source": "mio_healthy", "name": row["member"], "evidence": [],
                "selectable": True, "normal_control": True}
            groups.setdefault(row["group"], []).append(ident)
        self.normal_groups = groups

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
        by_key = {(r["source"], r["member"]): self.candidate_ids[i] for i, r in enumerate(self.candidates)}
        for link in jsonl(CROSS_AUDIT / "links.jsonl"):
            a = by_key[link["source"], link["member"]]
            b = by_key[link["reference_source"], link["reference_member"]]
            candidates.append((a, b))
            transform = np.asarray(link["transform"])
            self.transforms[a, b] = transform
            self.transforms[b, a] = np.linalg.inv(transform)
        split_only = []
        if self.v2_policy:
            sonata_by_id = {r["id"]: r["node_id"] for r in self.v2_sonata_rows}
            registry_ids = {r["image_id"] for r in self.registry}
            for row in self.v2_sonata_rows:
                ident = row["node_id"]
                for match in row.get("v1_matches", []):
                    if match["id"] in registry_ids:
                        candidates.append((ident, match["id"]))
            for members in self.sonata_photo_groups:
                candidates.extend((members[0], ident) for ident in members[1:])
            for members in self.sonata_split_groups:
                split_only.extend((members[0], ident) for ident in members[1:])
            for members in self.normal_groups.values():
                split_only.extend((members[0], ident) for ident in members[1:])
            known_nodes = registry_ids | set(self.candidate_ids)
            for ident, node in sorted(self.nodes.items()):
                if ident in known_nodes:
                    continue
                digest = node["sha256"]
                if digest in seen:
                    exact.append((ident, seen[digest]))
                else:
                    seen[digest] = ident
        return exact, candidates, split_only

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
        if self.v2_policy:
            paths.extend((V2_INVENTORY, HEALTHY_ROWS))
            paths.extend(Path(path) for path in self.mio_archive_paths)
        paths.extend(candidate_archive(source) for source in ARCHIVES)
        paths.extend(p for source in NEW_SOURCES.values() for p in
                     (source["archive"], source["audit"] / "matches.jsonl", source["audit"] / "run_config.json"))
        paths.extend((CROSS_AUDIT / "links.jsonl", CROSS_AUDIT / "config.json"))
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
        cross = read_json(CROSS_AUDIT / "config.json")
        if cross["links_sha256"] != hashes[(CROSS_AUDIT / "links.jsonl").as_posix()]:
            raise ValueError("New source links changed")
        for path, expected in cross["input_sha256"].items():
            if hashes.get(path) != expected:
                raise ValueError(f"New source link input changed: {path}")
        for path, expected in cross["code_sha256"].items():
            if file_hash(Path(path)) != expected:
                raise ValueError(f"New source link code changed: {path}")
        for source, spec in NEW_SOURCES.items():
            config = read_json(spec["audit"] / "run_config.json")
            if (config["feature_metadata"]["registry_sha256"] != hashes[REGISTRY.as_posix()]
                    or config["archive_sha256"].get(source) != hashes[spec["archive"].as_posix()]):
                raise ValueError(f"Candidate audit does not match its source or registry: {source}")
        return hashes
