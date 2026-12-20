import unittest

from audit_dental_registry import analyze as analyze_registry, percentile, split_name
from audit_school_confidence import analyze as analyze_confidence


class DentalAuditTests(unittest.TestCase):
    def test_registry_counts_conflicts_and_pseudo_separately(self):
        box = {"target": "caries", "source": "school_pseudo", "box": [.1, .1, .3, .3]}
        evidence = [
            {"source": "hibogi", "split": "train", "projected": []},
            {"source": "hibogi", "split": "test", "projected": []},
        ]
        result = analyze_registry([{"annotations": [box, box], "evidence": evidence}])
        self.assertEqual(result["selected_families"]["caries"], 1)
        self.assertEqual(result["selected_boxes"]["caries"], 2)
        self.assertEqual(result["selected_pseudo_families"]["caries"], 1)
        self.assertEqual(result["train_test_conflict_families"], 1)
        self.assertEqual(result["within_source_split_conflict_families"]["hibogi"], 1)
        self.assertEqual(split_name("val"), "valid")
        self.assertEqual(percentile([0, 1], .5), .5)

    def test_confidence_checks_decision_indices(self):
        row = {
            "image_id": "example",
            "qwen": {"result": {"status": "usable"}},
            "toothvlm": {"result": [{"canonical_class": "caries", "score": .9}]},
            "pseudo_decisions": [{"proposal_index": 0, "accepted": False, "reasons": ["media_screen"]}],
        }
        result = analyze_confidence([row])
        self.assertEqual(result["classes"]["caries"]["rejected"]["count"], 1)
        self.assertEqual(result["rejected_at_or_above_0_8"]["caries"], 1)
        row["pseudo_decisions"][0]["proposal_index"] = 2
        with self.assertRaises(ValueError):
            analyze_confidence([row])


if __name__ == "__main__":
    unittest.main()
