"""Offline tests using synthetic images and mocked teacher outputs."""

import json
import zipfile
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from aidl_ml.annotation.evaluation import box_iou, compare
from aidl_ml.annotation.filtering import Prediction, filter_predictions
from aidl_ml.annotation.florence2 import Florence2Teacher
from aidl_ml.annotation.grounding_dino import GroundingDinoTeacher
from aidl_ml.annotation.pipeline import annotate
from aidl_ml.annotation.prompts import Labels
from aidl_ml.annotation.schemas import (
    Finding,
    ImageRecord,
    TeacherRun,
    clip_xyxy,
    load_annotations,
    save_annotations,
    xywh_to_xyxy,
    xyxy_to_xywh,
)
from aidl_ml.annotation.tiling import corner_tiles, offset_finding, suppress_overlaps
from aidl_ml.datasets.coco import export_coco, import_coco
from aidl_ml.datasets.manifest import (
    ImageStore,
    safe_relative,
    sample_records,
    screen_duplicates,
)
from aidl_ml.datasets.yolo import export_yolo
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def labels():
    return Labels.load(ROOT / "ml/configs/labels.yaml")


def image_bytes():
    buffer = BytesIO()
    Image.new("RGB", (100, 80), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def record():
    return ImageRecord("img_1", "train/caries/a.png", "school", "train", "caries", 100, 80)


def test_coordinates_and_invalid_predictions(labels):
    assert clip_xyxy((-5, 10, 110, 90), 100, 80) == (0, 10, 100, 80)
    assert clip_xyxy((0, 0, float("nan"), 3), 100, 80) is None
    assert clip_xyxy((5, 5, 2, 6), 100, 80) is None
    assert clip_xyxy([], 100, 80) is None
    assert xywh_to_xyxy((10, 20, 30, 40)) == (10, 20, 40, 60)
    assert xyxy_to_xywh((10, 20, 40, 60)) == (10, 20, 30, 40)
    findings, counts = filter_predictions([
        Prediction("Dental Caries .", (-1, 0, 20, 30), 0.7),
        Prediction("caries near tooth", (1, 1, 5, 5), 0.8),
        Prediction("tartar", (10, 10, 9, 15), 0.5),
        Prediction("tartar", (1, 1, 3, 3), float("inf")),
    ], labels, 100, 80)
    assert [f.finding_class for f in findings] == ["caries"]
    assert counts == {"unknown_phrase": 1, "invalid_box_or_score": 2}
    assert filter_predictions([], labels, 100, 80)[0] == []


def test_labels_and_serialization(tmp_path, labels):
    assert labels.resolve(" Dental Caries . ") == "caries"
    assert labels.resolve("caries and ulcer") is None
    assert labels.queries("class-guided", "normal", "combined") == []
    assert labels.queries("class-guided", "hypodontia", "combined") == []
    assert len(labels.queries("open", "caries", "per-class")) == 4
    im = record()
    im.findings = [Finding("caries", (1, 2, 20, 30), 0.6)]
    im.teacher = TeacherRun("model", "main", "abc", "open", ["caries ."], {"device": "cpu"})
    path = tmp_path / "annotations.json"
    save_annotations(path, [im])
    assert load_annotations(path) == [im]
    im.review_complete = True
    save_annotations(path, [im])
    with pytest.raises(ValueError, match="completed review"):
        load_annotations(path)
    with pytest.raises(ValueError, match="Image identifier"):
        ImageRecord("../escape", "a.png", "school", None, None, 10, 10)


def test_zip_manifest_preserves_splits_and_ignores_documents(tmp_path):
    path = tmp_path / "dataset.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("train/Caries/a.png", image_bytes())
        archive.writestr("val/Normal/b.png", image_bytes())
        archive.writestr("test/Mouth ulcer/c.png", image_bytes())
        archive.writestr("notes.pdf", b"not an image")
    with ImageStore(path) as store:
        rows = store.manifest("school")
        assert {(r.source_split, r.original_label) for r in rows} == {
            ("train", "caries"), ("val", "normal"), ("test", "mouth_ulcer"),
        }
        assert all(r.dataset_source == "school" and (r.width, r.height) == (100, 80) for r in rows)
        assert {r.source_label for r in rows} == {"Caries", "Normal", "Mouth ulcer"}
        assert sample_records(rows, 2, 42, stratified=True) == sample_records(rows, 2, 42, stratified=True)
    for name in ("../x.png", "/absolute.png", r"C:\x.png", r"folder\..\x.png"):
        with pytest.raises(ValueError):
            safe_relative(name)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("../unsafe.png", image_bytes())
    with pytest.raises(ValueError, match="Unsafe"), ImageStore(path):
        pass


def test_zip_accepts_identical_duplicate_members_and_rejects_conflicts(tmp_path):
    path = tmp_path / "duplicates.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("data.yaml", b"names: [caries]")
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr("data.yaml", b"names: [caries]")
        archive.writestr("image.png", image_bytes())
    with ImageStore(path) as store, store.open("data.yaml") as member:
        assert member.read() == b"names: [caries]"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("image.png", b"first")
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr("image.png", b"other")
    with pytest.raises(ValueError, match="Conflicting duplicate"), ImageStore(path):
        pass


def test_coco_import_export_and_yolo_review_guard(tmp_path, labels):
    coco = {
        "images": [{"id": 7, "file_name": "train/caries/a.png", "width": 100, "height": 80}],
        "categories": [{"id": 0, "name": "D0"}, {"id": 5, "name": "D5"}],
        "annotations": [{"image_id": 7, "category_id": 5, "bbox": [10, 20, 30, 15]}],
    }
    path = tmp_path / "coco.json"
    path.write_text(json.dumps(coco))
    with pytest.raises(ValueError, match="Unmapped"):
        import_coco(path, "hibogi", labels, {})
    rows = import_coco(path, "hibogi", labels, {"D0": None, "D5": "caries"}, split="train")
    assert rows[0].findings[0].box == (10, 20, 40, 35)
    assert rows[0].findings[0].status == "proposed"
    assert rows[0].findings[0].origin == "imported"
    export_coco(tmp_path / "out.json", rows, labels)
    out = json.loads((tmp_path / "out.json").read_text())
    assert out["annotations"][0]["bbox"] == [10, 20, 30, 15]
    assert out["annotations"][0]["attributes"]["status"] == "proposed"
    source = tmp_path / "images"
    (source / "train/caries").mkdir(parents=True)
    (source / "train/caries/a.png").write_bytes(image_bytes())
    with ImageStore(source) as store:
        assert export_yolo(tmp_path / "unreviewed", rows, labels, store) == {}
        rows[0].findings[0].status = "accepted"
        rows[0].review_complete = True
        assert export_yolo(tmp_path / "reviewed", rows, labels, store) == {"train": 1}
    line = next((tmp_path / "reviewed/labels/train").glob("*.txt")).read_text().split()
    assert line[0] == str(labels.names.index("caries"))
    assert list(map(float, line[1:])) == pytest.approx([0.25, 0.34375, 0.3, 0.1875])
    exported = next((tmp_path / "reviewed/images/train").glob("*.png"))
    with Image.open(exported) as image:
        assert image.size == (100, 80) and not image.getexif()
    assert not (tmp_path / "reviewed/dataset.yaml").exists()


def test_coco_preserves_mixed_splits_and_rejects_conflicts(tmp_path, labels):
    data = {
        "images": [
            {"id": 1, "file_name": "train/a.png", "width": 100, "height": 80,
             "source_split": "training", "original_label": "Caries"},
            {"id": 2, "file_name": "val/b.png", "width": 100, "height": 80, "split": "val"},
        ],
        "categories": [{"id": 1, "name": "caries"}], "annotations": [],
    }
    path = tmp_path / "mixed.json"
    path.write_text(json.dumps(data))
    images = import_coco(path, "external", labels, {})
    assert [im.source_split for im in images] == ["train", "val"]
    assert images[0].original_label == "caries" and images[0].source_label == "Caries"
    with pytest.raises(ValueError, match="Conflicting"):
        import_coco(path, "external", labels, {}, split="train")


class FakeTeacher:
    batch_size = 2

    def metadata(self, mode, queries):
        return TeacherRun("fake", "v1", "v1", mode, queries, {})

    def synchronize(self):
        pass

    def reset_peak_memory(self):
        pass

    def memory_observation(self):
        return None

    def predict(self, images, query):
        return [[Prediction("dental caries", (1, 2, 20, 30), 0.6)] for _ in images]


def test_pipeline_guided_open_and_empty_predictions(tmp_path, labels):
    source = tmp_path / "source"
    for label in ("normal", "calculus"):
        (source / label).mkdir(parents=True)
        (source / label / "a.png").write_bytes(image_bytes())
    with ImageStore(source) as store:
        records = store.manifest("school")
        guided, _ = annotate(records, store, FakeTeacher(), labels, mode="class-guided")
        opened, summary = annotate(records, store, FakeTeacher(), labels, mode="open")
    assert sum(bool(r.skipped_reason) for r in guided) == 1
    assert all(r.findings[0].finding_class == "caries" for r in opened)
    assert summary["label_disagreement_images"] == 2
    assert all(not r.review_complete for r in opened)


def test_pipeline_raw_predictions_preserve_filtered_phrases(tmp_path, labels):
    folder = tmp_path / "caries"
    folder.mkdir()
    (folder / "a.png").write_bytes(image_bytes())

    class RawTeacher(FakeTeacher):
        def predict(self, images, query):
            return [[Prediction("dental caries", (-5, 2, 20, 30), 0.6),
                     Prediction("unmapped phrase", (2, 2, 10, 10), float("inf")),
                     Prediction("tartar", (9, 2, 3, 10))] for _ in images]

    raw = []
    with ImageStore(tmp_path) as store:
        annotated, summary = annotate(store.manifest("school"), store, RawTeacher(), labels,
                                      mode="class-guided", raw_predictions=raw)
    assert len(annotated[0].findings) == 1
    assert summary["filtered_predictions"] == {"unknown_phrase": 1, "invalid_box_or_score": 1}
    assert [item["canonical_class"] for item in raw] == ["caries", None, "calculus"]
    assert raw[0]["box"] == (0, 2, 20, 30)
    assert raw[1]["confidence"] is None
    assert raw[2]["box"] is None
    json.dumps(raw, allow_nan=False)


def test_crop_coordinates_and_classwise_suppression():
    assert corner_tiles(100, 80, 0.7) == [
        (0, 0, 70, 56), (30, 0, 100, 56), (0, 24, 70, 80), (30, 24, 100, 80),
    ]
    assert corner_tiles(100, 80, 1) == [(0, 0, 100, 80)]
    with pytest.raises(ValueError):
        corner_tiles(100, 80, 0.4)
    low = offset_finding(Finding("caries", (0, 0, 20, 20), 0.4), 30, 24)
    high = Finding("caries", (30, 24, 50, 44), 0.8)
    other = Finding("calculus", (30, 24, 50, 44), 0.7)
    assert low.box == high.box
    assert suppress_overlaps([low, high, other], 0.5) == [high, other]
    with pytest.raises(ValueError):
        suppress_overlaps([low], 0)


class Tensor:
    def __init__(self, value):
        self.value = value

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.value


def test_dino_adapter_mocked_smoke():
    teacher = GroundingDinoTeacher.__new__(GroundingDinoTeacher)
    teacher.torch = SimpleNamespace(inference_mode=nullcontext)
    teacher.autocast_context = nullcontext
    teacher.box_threshold, teacher.text_threshold = 0.25, 0.2
    teacher.prepare_inputs = lambda inputs: inputs
    teacher.model = lambda **kwargs: "outputs"

    class Processor:
        def __call__(self, **kwargs):
            return {"input_ids": [1]}

        def post_process_grounded_object_detection(self, outputs, **kwargs):
            assert outputs == "outputs"
            assert kwargs["target_sizes"] == [(80, 100)]
            return [{"text_labels": ["caries"], "boxes": Tensor([[1, 2, 20, 30]]),
                     "scores": Tensor([0.75])}]

    teacher.processor = Processor()
    result = teacher.predict([Image.new("RGB", (100, 80))], "caries .")
    assert result == [[Prediction("caries", [1, 2, 20, 30], 0.75)]]
    assert teacher.predict([], "caries .") == []


@pytest.mark.parametrize("task,phrase_key", [
    ("<OPEN_VOCABULARY_DETECTION>", "bboxes_labels"),
    ("<CAPTION_TO_PHRASE_GROUNDING>", "labels"),
])
def test_florence_adapter_mocked_smoke(task, phrase_key):
    teacher = Florence2Teacher.__new__(Florence2Teacher)
    teacher.torch = SimpleNamespace(inference_mode=nullcontext)
    teacher.autocast_context = nullcontext
    teacher.task, teacher.max_new_tokens, teacher.num_beams = task, 32, 1
    teacher.prepare_inputs = lambda inputs: inputs

    class Processor:
        def __call__(self, **kwargs):
            assert kwargs["text"] == [task + "dental caries"]
            return {"input_ids": [1]}

        def batch_decode(self, tokens, **kwargs):
            assert tokens == "tokens"
            return ["decoded"]

        def post_process_generation(self, text, **kwargs):
            assert kwargs["image_size"] == (100, 80)
            return {task: {"bboxes": [[1, 2, 20, 30]], phrase_key: ["dental caries"]}}

    def generate(**kwargs):
        assert kwargs["use_cache"] is False
        return "tokens"

    teacher.processor, teacher.model = Processor(), SimpleNamespace(generate=generate)
    assert teacher.predict([Image.new("RGB", (100, 80))], "dental caries .") == [
        [Prediction("dental caries", [1, 2, 20, 30], None)]
    ]
    assert teacher.predict([], "caries .") == []


def test_florence_od_does_not_claim_class_guidance(labels):
    teacher = Florence2Teacher.__new__(Florence2Teacher)
    teacher.task = "<OD>"
    assert teacher.render_prompt("dental caries .") == "<OD>"
    with pytest.raises(ValueError, match="requires open mode"):
        annotate([record()], None, teacher, labels, mode="class-guided")


def test_duplicate_screen_reports_cross_split_without_moving_files(tmp_path):
    for split in ("train", "test"):
        folder = tmp_path / split / "caries"
        folder.mkdir(parents=True)
        (folder / "a.png").write_bytes(image_bytes())
    with ImageStore(tmp_path) as store:
        records = store.manifest("school")
        matches = screen_duplicates(records, store)
    assert len(matches) == 1
    assert matches[0]["kind"] == "exact"
    assert {matches[0]["source_split"], matches[0]["matched_split"]} == {"train", "test"}
    assert (tmp_path / "train/caries/a.png").exists()
    assert (tmp_path / "test/caries/a.png").exists()


def test_reference_matching_requires_completed_review():
    pred = record()
    pred.findings = [Finding("caries", (0, 0, 10, 10), 0.8), Finding("caries", (0, 0, 9, 9), 0.6)]
    ref = record()
    ref.findings = [Finding("caries", (0, 0, 10, 10), status="accepted", origin="imported")]
    assert box_iou(pred.findings[0].box, ref.findings[0].box) == 1
    assert compare([pred], [ref], iou_threshold=0.5, reviewed_reference=True)["compared_images"] == 0
    ref.review_complete = True
    result = compare([pred], [ref], iou_threshold=0.5, reviewed_reference=True)
    assert result["by_class"]["caries"]["precision"] == 0.5
    assert result["by_class"]["caries"]["recall"] == 1
