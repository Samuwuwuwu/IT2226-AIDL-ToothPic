"""Keep Scan checkpoints tied to the official frozen dental dataset."""

import json
from pathlib import Path

from aidl_ml.detection.data import sha
from aidl_ml.detection.dataset_export import OFFICIAL_LOCK, POLICY


def official_lock():
    return json.loads(OFFICIAL_LOCK.read_text(encoding="utf8"))


def sidecar_path(checkpoint):
    return Path(checkpoint).with_suffix(".provenance.json")


def record_checkpoint(checkpoint, manifest_sha256):
    checkpoint = Path(checkpoint)
    if manifest_sha256 != official_lock()["manifest_sha256"]:
        raise ValueError("Checkpoint was not trained on the official dental manifest")
    record = {"policy": POLICY, "manifest_sha256": manifest_sha256,
              "checkpoint_sha256": sha(checkpoint)}
    sidecar_path(checkpoint).write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    return record


def verify_checkpoint(checkpoint):
    checkpoint = Path(checkpoint)
    record = json.loads(sidecar_path(checkpoint).read_text(encoding="utf8"))
    if (record.get("policy") != POLICY or record.get("manifest_sha256") != official_lock()["manifest_sha256"]
            or record.get("checkpoint_sha256") != sha(checkpoint)):
        raise ValueError("Checkpoint does not match the official dental dataset provenance")
    return record
