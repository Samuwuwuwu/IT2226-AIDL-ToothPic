import csv
import json
import tempfile
import unittest
from pathlib import Path

from aidl_ml.dataset_screen import (
    CANONICAL_CLASSES,
    hamming_distance,
    normalize_label,
    resolve_canonical_label,
    screen_external_dataset,
    sha256_file,
)

try:
    from PIL import Image, ImageDraw
except ImportError:  # pragma: no cover
    Image = None
    ImageDraw = None


def _make_patterned_rgb(path: Path, seed_offset: int, size: tuple[int, int] = (128, 128)) -> None:
    """Create a distinct colorful synthetic image with strong gradient/edges for dHash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, (40 + (seed_offset * 37) % 180, 90, 140))
    draw = ImageDraw.Draw(img)
    w, h = size
    for i in range(0, w, 16):
        color = (
            (i * 3 + seed_offset * 53) % 255,
            (255 - i * 2 + seed_offset * 19) % 255,
            (120 + i + seed_offset * 71) % 255,
        )
        draw.rectangle([i, (i + seed_offset * 11) % h, min(w - 1, i + 12), h - 1], fill=color)
    draw.ellipse([w // 4, h // 5, (3 * w) // 4, (4 * h) // 5], outline=(255, 220, 40), width=4)
    img.save(path, format="JPEG", quality=92)


def _make_grayscale_xray_like(path: Path, size: tuple[int, int] = (128, 128)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("L", size, 30)
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 108, 108], fill=180, outline=240, width=3)
    img.convert("RGB").save(path, format="PNG")


class DatasetScreenPurePythonTests(unittest.TestCase):
    def test_normalize_and_resolve_labels(self) -> None:
        for cls in CANONICAL_CLASSES:
            self.assertEqual(resolve_canonical_label(cls), cls)
        self.assertEqual(normalize_label("  Tooth-Discoloration  "), "tooth_discoloration")
        self.assertEqual(resolve_canonical_label("Dental Caries"), "caries")
        self.assertEqual(resolve_canonical_label("Mouth Ulcer"), "mouth_ulcer")
        self.assertEqual(resolve_canonical_label("Missing Tooth"), "hypodontia")
        self.assertEqual(resolve_canonical_label("Missing Teeth"), "hypodontia")
        self.assertEqual(resolve_canonical_label("tartar"), "calculus")
        self.assertIsNone(resolve_canonical_label("gingivitis"))
        self.assertEqual(
            resolve_canonical_label("custom_decay", label_map={"Custom Decay": "caries"}),
            "caries",
        )
        with self.assertRaises(ValueError):
            resolve_canonical_label("anything", label_map={"anything": "gingivitis"})

    def test_sha256_and_hamming_distance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.bin"
            p.write_bytes(b"toothpic-test")
            digest = sha256_file(p)
            self.assertEqual(len(digest), 64)
            self.assertEqual(digest, sha256_file(p))
        self.assertEqual(hamming_distance(0b1010, 0b1010), 0)
        self.assertEqual(hamming_distance(0b1010, 0b0110), 2)

    def test_refuses_overwriting_reference_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ext = root / "ext"
            ref = root / "ref"
            ext.mkdir()
            (ref / "test").mkdir(parents=True)
            with self.assertRaises(ValueError):
                screen_external_dataset(ext, ref, ref)
            with self.assertRaises(ValueError):
                screen_external_dataset(ext, ref, ref / "test" / "caries")


@unittest.skipIf(Image is None, "Pillow not installed")
class DatasetScreenImageTests(unittest.TestCase):
    def test_screen_drops_dups_grayscale_corrupt_unmapped_and_keeps_novel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = root / "ref"
            ext = root / "ext"
            out = root / "out"

            ref_train_img = ref / "train" / "calculus" / "ref_calc.jpg"
            ref_val_img = ref / "val" / "caries" / "ref_val_caries.jpg"
            ref_test_img = ref / "test" / "mouth_ulcer" / "ref_test_ulcer.jpg"
            _make_patterned_rgb(ref_train_img, seed_offset=1)
            _make_patterned_rgb(ref_val_img, seed_offset=5)
            _make_patterned_rgb(ref_test_img, seed_offset=9)

            # 1. Exact duplicate of ref/test image
            (ext / "oral_ulcer").mkdir(parents=True)
            (ext / "oral_ulcer" / "dup_exact.jpg").write_bytes(ref_test_img.read_bytes())

            # 2. Near-duplicate of ref/val image (resized + re-encoded)
            (ext / "cavity").mkdir(parents=True)
            with Image.open(ref_val_img) as val_im:
                val_im.resize((96, 96)).save(ext / "cavity" / "near_dup.jpg", format="JPEG", quality=80)

            # 3. Genuine novel colorful caries image
            _make_patterned_rgb(ext / "cavity" / "novel_caries.jpg", seed_offset=23)

            # 4. Exact duplicate within external itself ("dental_caries" sorts after "cavity")
            (ext / "dental_caries").mkdir(parents=True)
            (ext / "dental_caries" / "novel_dup_ext.jpg").write_bytes(
                (ext / "cavity" / "novel_caries.jpg").read_bytes()
            )

            # 5. Suspected grayscale / X-ray
            _make_grayscale_xray_like(ext / "cavity" / "xray_like.png")

            # 6. Corrupt image
            (ext / "cavity" / "corrupt.jpg").write_bytes(b"not-a-valid-image")

            # 7. Unrelated class folder
            _make_patterned_rgb(ext / "gingivitis" / "g1.jpg", seed_offset=31)

            summary = screen_external_dataset(ext, ref, out)
            self.assertEqual(summary["kept_train_by_class"], {"caries": 1})

            kept_files = list((out / "train" / "caries").glob("*.jpg"))
            self.assertEqual(len(kept_files), 1)
            self.assertTrue(kept_files[0].name.endswith("novel_caries.jpg"))

            # Verify reference val/test were never touched
            self.assertTrue(ref_val_img.exists())
            self.assertTrue(ref_test_img.exists())

            with (out / "screen_report.csv").open(encoding="utf-8") as handle:
                statuses = {row["source_relpath"]: row["status"] for row in csv.DictReader(handle)}

            self.assertEqual(statuses["oral_ulcer/dup_exact.jpg"], "dropped_exact_dup_ref")
            self.assertEqual(statuses["cavity/near_dup.jpg"], "dropped_near_dup_ref")
            self.assertEqual(statuses["cavity/novel_caries.jpg"], "kept_train")
            self.assertEqual(statuses["dental_caries/novel_dup_ext.jpg"], "dropped_exact_dup_ext")
            self.assertEqual(statuses["cavity/xray_like.png"], "dropped_suspected_grayscale_or_xray")
            self.assertEqual(statuses["cavity/corrupt.jpg"], "dropped_corrupt")
            self.assertEqual(statuses["gingivitis/g1.jpg"], "dropped_unmapped_class")

    def test_external_test_holdout_and_copy_reference_train(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = root / "ref"
            ext = root / "ext"
            out = root / "out"

            _make_patterned_rgb(ref / "train" / "caries" / "orig_caries.jpg", seed_offset=1)
            _make_patterned_rgb(ref / "val" / "caries" / "val_caries.jpg", seed_offset=2)
            _make_patterned_rgb(ref / "test" / "caries" / "test_caries.jpg", seed_offset=3)

            for idx in range(6):
                _make_patterned_rgb(ext / "caries" / f"new_{idx}.jpg", seed_offset=20 + idx * 13)

            summary = screen_external_dataset(
                ext,
                ref,
                out,
                external_test_per_class=2,
                seed=42,
                copy_reference_train=True,
            )
            self.assertEqual(summary["kept_external_test_by_class"], {"caries": 2})
            self.assertEqual(summary["kept_train_by_class"], {"caries": 4})
            self.assertEqual(summary["copied_reference_train_by_class"], {"caries": 1})
            self.assertTrue((out / "train" / "caries" / "orig_caries.jpg").exists())
            self.assertEqual(len(list((out / "external_test" / "caries").glob("*.jpg"))), 2)
            self.assertEqual(len(list((out / "train" / "caries").glob("*.jpg"))), 5)
            self.assertTrue((out / "screen_summary.json").exists())
            loaded = json.loads((out / "screen_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded["kept_train_by_class"], {"caries": 4})


if __name__ == "__main__":
    unittest.main()
