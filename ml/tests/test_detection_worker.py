import io
from types import SimpleNamespace

from PIL import Image

from aidl_ml.detection import worker


class FakeBoxes:
    cls = SimpleNamespace(tolist=lambda: [1])
    conf = SimpleNamespace(tolist=lambda: [0.8])
    xyxyn = SimpleNamespace(tolist=lambda: [[0.1, 0.2, 0.4, 0.6]])


def test_worker_maps_six_class_v2_1_output_by_checkpoint_names(monkeypatch, tmp_path):
    import ultralytics
    from aidl_ml.detection import checkpoint_provenance

    class FakeYolo:
        names = {0: "caries", 1: "gingivitis"}

        def __init__(self, _checkpoint):
            pass

        def predict(self, *_args, **_kwargs):
            return [SimpleNamespace(boxes=FakeBoxes())]

    monkeypatch.setattr(checkpoint_provenance, "verify_checkpoint", lambda _path: {"policy": "test"})
    monkeypatch.setattr(ultralytics, "YOLO", FakeYolo)
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"fixture")
    image_buffer = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(image_buffer, format="PNG")

    result = worker.predict(image_buffer.getvalue(), checkpoint)

    assert result["findings"] == [{
        "class_name": "gingivitis",
        "confidence": 0.8,
        "box": [0.1, 0.2, 0.4, 0.6],
    }]


def test_worker_rejects_checkpoint_names_outside_canonical_order(monkeypatch, tmp_path):
    import ultralytics
    from aidl_ml.detection import checkpoint_provenance

    class FakeYolo:
        names = {0: "gingivitis", 1: "caries"}

        def __init__(self, _checkpoint):
            pass

    monkeypatch.setattr(checkpoint_provenance, "verify_checkpoint", lambda _path: {"policy": "test"})
    monkeypatch.setattr(ultralytics, "YOLO", FakeYolo)
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"fixture")
    image_buffer = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(image_buffer, format="PNG")

    import pytest
    with pytest.raises(RuntimeError, match="class mapping"):
        worker.predict(image_buffer.getvalue(), checkpoint)
