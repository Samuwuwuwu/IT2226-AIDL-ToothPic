import json
import sys
import zipfile
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from aidl_ml.annotation.pseudo_labels import (
    augment_predictions, select_labels, uncertain_indices, validate_policy,
)
from aidl_ml.annotation.teacher_review import build_review
from aidl_ml.annotation.teacher_run import (
    build_manifest, prepare_run, read_stream, run_lock, run_stage,
)
from aidl_ml.datasets.manifest import ImageStore
from run_school_teacher_resilient import classify_with_recovery, recover_truncated_reason

ROOT = Path(__file__).resolve().parents[2]
POLICY = json.loads((ROOT / "ml/configs/annotation/school_pseudo_policy.json").read_text())
MEDIA = {"status": "usable", "visible_anatomy": ["teeth"], "issues": ["none"], "reason": "Photo"}
BOX = {"canonical_class": "caries", "phrase": "caries", "box": [10, 10, 40, 40], "score": 0.62}


def archive(tmp_path):
    import io
    data = io.BytesIO()
    Image.new("RGB", (100, 100), "white").save(data, "PNG")
    path = tmp_path / "dataset.zip"
    with zipfile.ZipFile(path, "w") as z:
        for label in ("normal", "caries", "hypodontia"):
            z.writestr(f"oral dataset/{label}/1.png", data.getvalue())
        z.writestr("notes.txt", "ignored")
    return path


def test_manifest_integrity_and_resume_validation(tmp_path):
    path = archive(tmp_path)
    with ImageStore(path) as store, run_lock(tmp_path / "run"):
        rows = build_manifest(store, "school")
        assert rows == build_manifest(store, "school")
        assert len(rows) == 3 and len({r["image_id"] for r in rows}) == 3
        assert {r["original_label"] for r in rows} == {"normal", "caries", "hypodontia"}
        assert all(r["source_label"] and len(r["sha256"]) == 64 for r in rows)
        prepare_run(tmp_path / "run", rows, {"scope": "full"}, False)
        prepare_run(tmp_path / "run", rows, {"scope": "full"}, True)
        with pytest.raises(ValueError):
            prepare_run(tmp_path / "run", rows, {"scope": "smoke"}, True)
        with pytest.raises(ValueError):
            prepare_run(tmp_path / "run", list(reversed(rows)), {"scope": "full"}, True)


def test_resume_torn_tail_retries_and_config(tmp_path):
    with ImageStore(archive(tmp_path)) as store:
        rows = build_manifest(store, "school")
        out = tmp_path / "run"
        out.mkdir()
        calls = []
        def fail(image):
            calls.append(1)
            if len(calls) == 2:
                raise ValueError("stop")
            return []
        with pytest.raises(RuntimeError):
            run_stage(out, "toothvlm", rows, store, {"v": 1}, fail, lambda e: False)
        with (out / "toothvlm.jsonl").open("ab") as handle:
            handle.write(b'{"partial":')
        with pytest.raises(ValueError):
            run_stage(out, "toothvlm", rows, store, {"v": 2}, lambda im: [], lambda e: False, resume=True)
        attempts = []
        def retry(image):
            attempts.append(1)
            if len(attempts) == 1:
                raise TimeoutError()
            return []
        run_stage(out, "toothvlm", rows, store, {"v": 1}, retry, lambda e: isinstance(e, TimeoutError),
                  resume=True, delay=lambda _: None)
        results = read_stream(out, "toothvlm", rows)
        assert len(results) == 3 and results[1]["attempts"] == 2
        assert json.loads((out / "toothvlm.checkpoint.json").read_text())["count"] == 3


def test_pseudo_policy_geometry_media_and_consistency():
    policy = validate_policy(POLICY)
    assert uncertain_indices([BOX], 100, 100, policy) == [0]
    augmented = {"flip": [BOX], "lighting": [BOX]}
    assert select_labels([BOX], MEDIA, augmented, 100, 100, policy)[0]["accepted"]
    assert "consistency_failed" in select_labels([BOX], MEDIA, {"flip": [BOX]}, 100, 100, policy)[0]["reasons"]
    assert "media_screen" in select_labels([BOX], {**MEDIA, "issues": ["illustration"]}, augmented,
                                          100, 100, policy)[0]["reasons"]
    assert "invalid_geometry" in select_labels([{**BOX, "box": [-1, 0, 20, 20]}], MEDIA, augmented,
                                              100, 100, policy)[0]["reasons"]
    decisions = select_labels([BOX, BOX], MEDIA, {"flip": [BOX, BOX], "lighting": [BOX, BOX]}, 100, 100, policy)
    assert sum(d["accepted"] for d in decisions) == 1
    with Image.new("RGB", (100, 100)) as image:
        result = augment_predictions(image, lambda im: [BOX], policy)
    assert result["flip"][0]["box"] == [60, 10, 90, 40]


def test_offline_pipeline_smoke(tmp_path):
    out = tmp_path / "run"
    with ImageStore(archive(tmp_path)) as store, run_lock(out):
        rows = build_manifest(store, "school")
        prepare_run(out, rows, {"pseudo_policy": POLICY}, False)
        for stage, result in (("qwen", MEDIA), ("toothvlm", [BOX]),
                              ("consistency", {"flip": [BOX], "lighting": [BOX]})):
            run_stage(out, stage, rows, store, {"test": True}, lambda im, r=result: r, lambda e: False)
        build_review(out, rows, store)
        build_review(out, rows, store)
    assert (out / "final/index.html").exists()
    joined = [json.loads(s) for s in (out / "final/joined.jsonl").read_text().splitlines()]
    assert len(joined) == 3 and all(not r["review_complete"] for r in joined)
    assert len((out / "final/pseudo_labels.jsonl").read_text().splitlines()) == 3


def test_qwen_format_recovery():
    class FakeQwen:
        MEDIA_PROMPT = "test"
        MEDIA_SCHEMA = {}
        budgets = []

        @staticmethod
        def image_payload(image):
            return "image"

        @classmethod
        def request_json(cls, endpoint, payload):
            cls.budgets.append(payload["options"]["num_predict"])
            return {"response": '{"status":' if len(cls.budgets) == 1 else json.dumps(MEDIA)}

        @staticmethod
        def validate_result(result, schema):
            return result

    result = classify_with_recovery(FakeQwen, None, "test")
    assert FakeQwen.budgets == [180, 512]
    assert result["status"] == "usable" and result["format_attempts"] == 2


def test_truncated_reason_is_never_usable():
    import screen_school_oral_regions as qwen
    response = '{"status":"usable","visible_anatomy":["teeth"],"issues":["none"],"reason":"unfinished'
    recovered = recover_truncated_reason(qwen, response)
    assert recovered["status"] == "uncertain" and recovered["reported_status"] == "usable"
    assert recovered["raw_response"] == response
    assert recover_truncated_reason(qwen, '{"status":"usable","reason":"unfinished') is None
    assert recover_truncated_reason(qwen, response.replace("teeth", "unknown")) is None
