import io
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

from build_dental_registry import (
    IDENTITY, annotation, canonical_class, cleanup_originals, mask_annotations, project_boxes,
    save_chart, select_annotations, verified_transform,
)


def evidence(source, name, *boxes):
    return {"source": source, "name": name, "projected": list(boxes)}


class DentalRegistryTests(unittest.TestCase):
    def test_missing_tooth_is_a_canonical_alias(self):
        self.assertEqual(canonical_class("missing tooth"), ("hypodontia", "canonical_alias"))
        self.assertEqual(canonical_class("missing teeth"), ("hypodontia", "canonical_alias"))
        self.assertEqual(canonical_class("hypodotia"), ("hypodontia", "source_mapping"))
        self.assertNotEqual(canonical_class("calculustooth stain")[0], "calculus")

    def test_downloaded_annotations_replace_pseudo(self):
        a = annotation("Caries", (.1, .2, .4, .5), "pseudo", "teacher")
        b = annotation("Caries", (.2, .3, .5, .6), "source_yolo", "labels")
        result = select_annotations([evidence("school", "a", a), evidence("kaggle", "b", b)])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["source"], "kaggle")
        self.assertEqual(result[0]["box"], b["box"])

    def test_hypodontia_and_missing_tooth_use_source_priority(self):
        alias = annotation("missing tooth", (.1, .1, .2, .2), "source_yolo", "a")
        direct = annotation("hypodontia", (.2, .2, .3, .3), "source_yolo", "b")
        result = select_annotations([evidence("dental_dataset", "a", alias),
                                     evidence("hypodontia", "b", direct)])
        self.assertEqual(result[0]["source"], "dental_dataset")
        self.assertEqual(result[0]["target"], "hypodontia")

    def test_projection_rejects_clipped_boxes(self):
        a = annotation("Caries", (.1, .1, .3, .3), "source_yolo", "labels")
        np.testing.assert_allclose(project_boxes([a], IDENTITY)[0]["box"], a["box"], atol=1e-7)
        shifted = IDENTITY.copy()
        shifted[0, 2] = -.2
        self.assertIsNone(project_boxes([a], shifted))

    def test_verified_flip_projects_coordinates(self):
        pixels = np.random.default_rng(42).integers(0, 256, (128, 128, 3), dtype=np.uint8)
        image = Image.fromarray(pixels)
        def encode(im):
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            return buf.getvalue()
        fitted = verified_transform(encode(image), encode(image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)),
                                    Image.Transpose.FLIP_LEFT_RIGHT)
        self.assertIsNotNone(fitted)
        a = annotation("Caries", (.1, .2, .3, .4), "source_yolo", "labels")
        projected = project_boxes([a], fitted[0])[0]["box"]
        np.testing.assert_allclose(projected, [.7, .2, .9, .4], atol=1e-6)

    def test_mask_components_are_separate_boxes(self):
        pixels = np.zeros((100, 100), dtype=np.uint8)
        pixels[10:20, 10:20] = 255
        pixels[60:75, 60:80] = 255
        buf = io.BytesIO()
        Image.fromarray(pixels).save(buf, format="PNG")
        boxes = mask_annotations(buf.getvalue(), "Calculus", "mask.png")
        self.assertEqual(len(boxes), 2)
        self.assertEqual(boxes[0]["target"], "calculus")
        buf = io.BytesIO()
        Image.fromarray((pixels > 0).astype(np.uint8)).save(buf, format="PNG")
        self.assertEqual(len(mask_annotations(buf.getvalue(), "Gingivitis", "mask.png")), 2)

    def test_chart_and_limited_cleanup_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            save_chart(path / "chart.svg", {"caries": {"kaggle": 5}, "normal_label_only": {"school_label": 2}})
            self.assertTrue(ET.parse(path / "chart.svg").getroot().tag.endswith("svg"))
            (path / "complete.json").write_text(json.dumps({"limited": True}), encoding="utf-8")
            with self.assertRaises(ValueError):
                cleanup_originals(path)


if __name__ == "__main__":
    unittest.main()
