import json
import tempfile
import unittest
from pathlib import Path

from build_dental_splits import (
    EXCLUDED_TARGETS, TARGETS, assign_families, build, normalize_split, prepare_families,
    read_families, sampling_plans, sqrt_quotas, verify,
)


def registry_row(i, source="hibogi", split="train", target="caries", extra=()):
    image_id = f"img_{i:03}"
    evidence = [{"source": source, "name": image_id, "split": split, "sha256": f"hash_{i}"}, *extra]
    annotations = [] if target is None else [{
        "source": source, "source_image": image_id, "target": target,
        "box": [.1, .2, .4, .5], "kind": "source_yolo",
    }]
    return {"image_id": image_id, "sha256": f"hash_{i}",
            "image_ref": {"type": "zip", "path": "unused.zip", "member": image_id},
            "evidence": evidence, "annotations": annotations}


def write_registry(path, rows):
    path.mkdir()
    (path / "manifest.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class DentalSplitTests(unittest.TestCase):
    def test_holdouts_win_and_unsplit_groups_are_deterministic(self):
        rows = [registry_row(i) for i in range(30)]
        rows[0]["evidence"].append(
            {"source": "lesi", "name": "copy", "split": "test", "sha256": "copy_hash"})
        rows[1]["evidence"].append(
            {"source": "lesi", "name": "copy2", "split": "val", "sha256": "copy_hash2"})
        with tempfile.TemporaryDirectory() as folder:
            registry = Path(folder) / "registry"
            write_registry(registry, rows)
            first = assign_families(read_families(registry), 42)
            second = assign_families(read_families(registry), 42)
            self.assertEqual(first, second)
            self.assertEqual(first[0]["split"], "test")
            self.assertEqual(first[1]["split"], "valid")
            self.assertEqual({r["split"] for r in first}, {"train", "valid", "test"})
        self.assertEqual(normalize_split("validation"), "valid")
        with self.assertRaises(ValueError):
            normalize_split("mystery")

    def test_pseudo_is_separate_and_unlabelled_never_becomes_negative(self):
        rows = [registry_row(0, "school", None), registry_row(1, target=None)]
        rows[0]["annotations"][0]["source"] = "school_pseudo"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_registry(root / "registry", rows)
            result = build(root / "registry", root / "out", 42)
            self.assertEqual(result["splits"]["train"]["pseudo_only"], 1)
            self.assertEqual(result["splits"]["train"]["no_selected_targets"], 1)
            self.assertEqual(result["sampling"]["full_merged"]["families"], 0)
            self.assertEqual(verify(root / "registry", root / "out"), 2)

    def test_exact_hash_cannot_cross_families(self):
        rows = [registry_row(0), registry_row(1)]
        rows[1]["evidence"][0]["sha256"] = rows[0]["evidence"][0]["sha256"]
        with tempfile.TemporaryDirectory() as folder:
            registry = Path(folder) / "registry"
            write_registry(registry, rows)
            with self.assertRaisesRegex(ValueError, "Exact image hash"):
                read_families(registry)

    def test_build_verify_and_detect_tampering(self):
        rows = [registry_row(i, "hibogi" if i % 2 else "lesi",
                             target="caries" if i % 3 else "calculus") for i in range(60)]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_registry(root / "registry", rows)
            build(root / "registry", root / "out", 42)
            self.assertEqual(verify(root / "registry", root / "out"), 60)
            with self.assertRaises(FileExistsError):
                build(root / "registry", root / "out", 42)
            (root / "out" / "train.jsonl").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verify(root / "registry", root / "out")

    def test_sampling_is_equal_budget_without_replacement(self):
        families = [{"image_id": str(i), "primary_source": "hibogi" if i < 20 else "lesi",
                     "annotations": [{"target": "caries" if i < 20 else "calculus"}]}
                    for i in range(25)]
        plans = sampling_plans(families, 42)
        self.assertEqual(len({len(plan) for plan in plans.values()}), 1)
        for plan in plans.values():
            self.assertEqual(len(plan), len({r["image_id"] for r in plan}))
        self.assertEqual(sum(sqrt_quotas({"a": 20, "b": 5}, 12).values()), 12)
        with self.assertRaises(ValueError):
            sqrt_quotas({"a": 2}, 3)

    def test_removed_targets_preserve_splits_and_are_never_positive(self):
        rows = [registry_row(0, target="erythroplakia"), registry_row(1)]
        rows[1]["annotations"].append({**rows[1]["annotations"][0], "target": "leukoplakia"})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_registry(root / "registry", rows)
            original = assign_families(read_families(root / "registry"), 42)
            scoped = prepare_families(root / "registry", 42)
            self.assertEqual([f["split"] for f in original], [f["split"] for f in scoped])
            self.assertTrue(set(TARGETS).isdisjoint(EXCLUDED_TARGETS))
            self.assertFalse(scoped[0]["annotations"])
            self.assertTrue(scoped[0]["ignored_annotations"])
            self.assertEqual([a["target"] for a in scoped[1]["annotations"]], ["caries"])
            result = build(root / "registry", root / "out", 42)
            self.assertEqual(result["splits"]["train"]["out_of_scope_only"], 1)
            record = json.loads((root / "out" / "train.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(record["ignored_regions"][0]["reason"], "out_of_scope")
            self.assertEqual(verify(root / "registry", root / "out"), 2)


if __name__ == "__main__":
    unittest.main()
