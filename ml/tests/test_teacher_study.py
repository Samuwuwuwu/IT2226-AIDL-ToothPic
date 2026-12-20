"""Exercise local study tools using synthetic images and proposals."""

import json
import subprocess
import sys
from pathlib import Path

from aidl_ml.annotation.schemas import Finding, ImageRecord, save_annotations
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def test_study_metrics_and_review_sheets(tmp_path):
    source = tmp_path / "images"
    (source / "caries").mkdir(parents=True)
    with Image.new("RGB", (100, 80), "white") as image:
        image.save(source / "caries/a.png")
    record = ImageRecord("img_a", "caries/a.png", "school", None, "caries", 100, 80,
                         findings=[Finding("calculus", (0, 0, 90, 70), 0.8),
                                   Finding("caries", (10, 10, 20, 20), 0.5)])
    annotations = tmp_path / "annotations.json"
    save_annotations(annotations, [record])
    raw = tmp_path / "raw_predictions.json"
    raw.write_text(json.dumps([{"image_id": "img_a", "phrase": "unknown",
                                "canonical_class": None, "box": [0, 0, 100, 80]}]))
    metrics = tmp_path / "metrics.json"
    subprocess.run([sys.executable, str(ROOT / "scripts/analyze_teacher_study.py"),
                    "--run", f"test={annotations}", "--output", str(metrics)], check=True)
    result = json.loads(metrics.read_text())["runs"]["test"]
    assert result["weak_label_hits"] == 1
    assert result["top_scored_weak_label"]["matching_images"] == 0
    assert result["raw_predictions"]["mapped_phrases"] == 0
    assert result["raw_predictions"]["boxes_covering_at_least_half_image"] == 1

    review = tmp_path / "review"
    subprocess.run([sys.executable, str(ROOT / "scripts/make_teacher_review.py"),
                    "--images", str(source), "--run", f"test={annotations}",
                    "--raw-run", f"raw={raw}", "--output", str(review)], check=True)
    assert (review / "sheet_01.png").exists()
    assert json.loads((review / "index.json").read_text())[0]["image_id"] == "img_a"

    other = tmp_path / "other/annotations.json"
    record.image_id = "img_b"
    save_annotations(other, [record])
    mismatch = subprocess.run([sys.executable, str(ROOT / "scripts/analyze_teacher_study.py"),
                               "--run", f"test={annotations}", "--run", f"other={other}",
                               "--output", str(tmp_path / "invalid.json")], check=False, capture_output=True)
    assert mismatch.returncode != 0
    assert not (tmp_path / "invalid.json").exists()


def test_visual_audit_and_caption_sheets(tmp_path):
    source = tmp_path / "images"
    (source / "caries").mkdir(parents=True)
    with Image.new("RGB", (100, 80), "white") as image:
        image.save(source / "caries/a.png")
    record = ImageRecord("img_a", "caries/a.png", "school", None, "caries", 100, 80,
                         findings=[Finding("caries", (10, 10, 20, 20), 0.5)])
    annotations = tmp_path / "annotations.json"
    save_annotations(annotations, [record])
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps([{"image_id": "img_a", "phrase": "caries", "box": [10, 10, 20, 20]}]))
    captions = tmp_path / "captions.json"
    captions.write_text(json.dumps({"results": [
        {"image_id": "img_a", "probe": "caption_ulcer",
         "predictions": [{"phrase": "a small pale spot", "box": [10, 10, 20, 20]}]},
        {"image_id": "img_a", "probe": "caption_tooth", "predictions": []},
    ]}))
    audit = tmp_path / "audit"
    subprocess.run([sys.executable, str(ROOT / "scripts/create_visual_audit.py"),
                    "--images", str(source), "--dino", str(annotations),
                    "--florence-guided", str(annotations), "--florence-raw", str(raw),
                    "--output", str(audit)], check=True)
    assert (audit / "index.html").exists()
    assert (audit / "01_crops.png").exists()
    sheets = tmp_path / "captions"
    command = [sys.executable, str(ROOT / "scripts/make_caption_contact_sheets.py"),
               "--images", str(source), "--reference", str(annotations),
               "--captions", str(captions), "--output", str(sheets)]
    subprocess.run(command, check=True)
    assert (sheets / "index.html").exists()
    with Image.open(sheets / "01.png") as image:
        assert image.size == (1440, 370)
    assert subprocess.run(command, check=False, capture_output=True).returncode != 0
