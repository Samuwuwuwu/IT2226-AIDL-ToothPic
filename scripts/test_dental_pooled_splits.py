import json
import tempfile
import unittest
from pathlib import Path

from build_dental_pooled_splits import assign_pooled, build, stratified_counts, verify
from build_dental_splits import allocate_counts
from test_dental_splits import registry_row, write_registry


class PooledSplitTests(unittest.TestCase):
    def test_stratification_has_exact_global_totals(self):
        sizes = {("source", str(i)): n for i, n in enumerate((1, 1, 2, 3, 8, 19, 37, 80))}
        counts = stratified_counts(sizes)
        self.assertEqual([sum(c[i] for c in counts.values()) for i in range(3)],
                         allocate_counts(sum(sizes.values())))
        self.assertTrue(all(sum(counts[k]) == n for k, n in sizes.items()))

    def test_source_test_can_enter_training_and_assignments_are_stable(self):
        def families():
            return [{"image_id": str(i), "primary_source": "hibogi",
                     "annotations": [{"target": "caries"}], "pseudo_annotations": [],
                     "memberships": {"hibogi": ["test"]}} for i in range(100)]
        a = assign_pooled(families(), 42)
        b = assign_pooled(families(), 42)
        self.assertEqual(a, b)
        self.assertEqual([sum(f["split"] == s for f in a) for s in ("train", "valid", "test")],
                         [80, 10, 10])

    def test_build_verify_and_exclusions(self):
        rows = [registry_row(i, split="test" if i % 2 else "train") for i in range(30)]
        rows += [registry_row(30, target="lichen_planus"), registry_row(31, "school", None)]
        rows[-1]["annotations"][0]["source"] = "school_pseudo"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_registry(root / "registry", rows)
            summary = build(root / "registry", root / "out", 42)
            self.assertEqual(verify(root / "registry", root / "out"), 30)
            self.assertEqual(summary["pseudo_train_families"], 1)
            self.assertEqual(summary["unused_families"], 1)
            self.assertEqual(summary["splits"]["train"]["families"], 24)
            with (root / "out" / "train.jsonl").open(encoding="utf-8") as stream:
                self.assertTrue(all(a["target"] == "caries" for r in map(json.loads, stream)
                                    for a in r["annotations"]))
            (root / "out" / "test.jsonl").write_text("bad", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verify(root / "registry", root / "out")


if __name__ == "__main__":
    unittest.main()
