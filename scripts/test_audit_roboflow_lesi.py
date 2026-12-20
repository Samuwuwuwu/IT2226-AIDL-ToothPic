import unittest

from audit_roboflow_lesi import box_line, parse_polygons, summarize_lineages
from audit_roboflow_focused import group_rows
from audit_roboflow_detection import group_rows as detection_groups, mapped_name, parse_boxes


class LesiAuditTests(unittest.TestCase):
    def test_polygon_to_box(self):
        polygons, invalid = parse_polygons("1 0.1 0.2 0.5 0.2 0.5 0.8 0.1 0.8")
        self.assertEqual(invalid, [])
        self.assertEqual(box_line(*polygons[0]), "1 0.30000000 0.50000000 0.40000000 0.60000000")

    def test_invalid_geometry_is_reported(self):
        polygons, invalid = parse_polygons("0 0 0 1 1\n7 0 0 1 0 1 1\n0 0 0 nan 0 1 1\n0 0 0 0 0 0 0")
        self.assertEqual(polygons, [])
        self.assertEqual(invalid, [1, 2, 3, 4])

    def test_single_class_export_rejects_other_classes(self):
        polygons, invalid = parse_polygons("0 0 0 1 0 1 1\n1 0 0 1 0 1 1", 1)
        self.assertEqual(len(polygons), 1)
        self.assertEqual(invalid, [2])

    def test_focused_groups_include_augmented_and_visual_copies(self):
        rows = [
            {"image": "a", "source_stem": "one", "sha256": "x", "internal_matches": []},
            {"image": "b", "source_stem": "one", "sha256": "y", "internal_matches": []},
            {"image": "c", "source_stem": "two", "sha256": "z", "internal_matches": ["b"]},
        ]
        self.assertEqual(len(group_rows(rows)), 1)

    def test_mixed_detection_and_polygon_labels(self):
        boxes, invalid = parse_boxes("0 .5 .5 .2 .4\n0 .1 .2 .5 .2 .5 .8 .1 .8\n0 nan .5 .1 .1", 1)
        self.assertEqual(invalid, [3])
        self.assertEqual(len(boxes), 2)
        for actual, expected in zip(boxes[1], (0, .3, .5, .4, .6)):
            self.assertAlmostEqual(actual, expected)

    def test_rounding_is_clipped_without_accepting_large_errors(self):
        boxes, invalid = parse_boxes("0 .5 .5 1.0001 1\n0 .5 .5 1.1 1", 1)
        self.assertEqual(boxes, [(0, .5, .5, 1., 1.)])
        self.assertEqual(invalid, [2])

    def test_missing_tooth_maps_to_hypodontia(self):
        self.assertEqual(mapped_name("hypodotia"), "hypodontia")
        self.assertEqual(mapped_name("tooth_discolation"), "tooth_discoloration")
        self.assertEqual(mapped_name("missing tooth"), "hypodontia")
        self.assertEqual(mapped_name("missing teeth"), "hypodontia")

    def test_detection_groups_link_copies_across_splits(self):
        rows = [
            {"image": "a", "sha256": "x", "internal_matches": []},
            {"image": "b", "sha256": "x", "internal_matches": []},
            {"image": "c", "sha256": "y", "internal_matches": ["b"]},
            {"image": "d", "sha256": "z", "internal_matches": []},
        ]
        self.assertEqual(sorted(sorted(r["image"] for r in g) for g in detection_groups(rows)),
                         [["a", "b", "c"], ["d"]])

    def test_cross_split_groups_do_not_count_as_train_only(self):
        rows = [
            {"image": "a", "sha256": "x", "split": "train", "classes": [0],
             "exact_matches": [], "strong_candidates": []},
            {"image": "b", "sha256": "x", "split": "test", "classes": [0],
             "exact_matches": [], "strong_candidates": []},
            {"image": "c", "sha256": "y", "split": "train", "classes": [1],
             "exact_matches": [["school", "s"]], "strong_candidates": []},
        ]
        result = summarize_lineages(rows)
        self.assertEqual(result["candidate_lineages"], 2)
        self.assertEqual(result["cross_split_lineages"], 1)
        self.assertEqual(result["classes"]["Calculus"]["train_only"], 0)
        self.assertEqual(result["classes"]["Caries"]["train_only_no_reference_match"], 0)
        self.assertEqual(result["classes"]["Caries"]["train_only_no_annotated_reference_match"], 1)


if __name__ == "__main__":
    unittest.main()
