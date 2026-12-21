import json

import pytest

from aidl_ml.detection.checkpoint_provenance import (
    official_lock, record_checkpoint, sidecar_path, verify_checkpoint,
)
from aidl_ml.detection.dataset_export import portable_provenance_sha256, validate_frozen_contract


def test_frozen_contract_covers_labels_and_ignores_local_paths():
    provenance = {"img_1": {"image_path": "C:/one.jpg", "image_file": "one.jpg",
                            "split": "train", "source_annotations": [{"target": "caries"}]}}
    export = {"policy": "dental-canonical-v1", "seed": 42, "classes": ["caries"],
              "files_sha256": {"manifest.jsonl": "a", "leakage_links.jsonl": "b"}}
    records = [{"status": "accepted", "split": "train"}]
    lock = {"policy": export["policy"], "seed": 42, "classes": ["caries"], "splits": {"train": 1},
            "manifest_sha256": "a", "leakage_links_sha256": "b",
            "portable_provenance_sha256": portable_provenance_sha256(provenance)}
    provenance["img_1"]["image_path"] = "/other/one.jpg"
    validate_frozen_contract(export, provenance, records, lock)
    provenance["img_1"]["source_annotations"][0]["target"] = "plaque"
    with pytest.raises(ValueError, match="frozen lock"):
        validate_frozen_contract(export, provenance, records, lock)


def test_checkpoint_requires_official_manifest_and_matching_weights(tmp_path):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"fixture")
    with pytest.raises(ValueError, match="official"):
        record_checkpoint(checkpoint, "old")
    with pytest.raises(FileNotFoundError):
        verify_checkpoint(checkpoint)
    record = record_checkpoint(checkpoint, official_lock()["manifest_sha256"])
    assert verify_checkpoint(checkpoint) == record
    assert json.loads(sidecar_path(checkpoint).read_text())["checkpoint_sha256"] == record["checkpoint_sha256"]
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="provenance"):
        verify_checkpoint(checkpoint)
