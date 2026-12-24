"""Keep Scan checkpoints tied to the official frozen dental dataset."""

import json
from pathlib import Path

from aidl_ml.detection.data import sha
from aidl_ml.detection.dataset_export import (
    OFFICIAL_LOCK,
    OFFICIAL_V2_LOCK,
    POLICY,
    V2_POLICY,
)


def official_lock(policy=POLICY):
    path = {POLICY: OFFICIAL_LOCK, V2_POLICY: OFFICIAL_V2_LOCK}.get(policy)
    if path is None:
        raise ValueError(f"Unsupported dental checkpoint policy: {policy}")
    return json.loads(path.read_text(encoding="utf8"))


def sidecar_path(checkpoint):
    return Path(checkpoint).with_suffix(".provenance.json")


def record_checkpoint(checkpoint, manifest_sha256):
    checkpoint = Path(checkpoint)
    policy = next((p for p in (POLICY, V2_POLICY)
                   if manifest_sha256 == official_lock(p)["manifest_sha256"]), None)
    if policy is None:
        raise ValueError("Checkpoint was not trained on the official dental manifest")
    record = {"policy": policy, "manifest_sha256": manifest_sha256,
              "checkpoint_sha256": sha(checkpoint)}
    sidecar_path(checkpoint).write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    return record


def verify_checkpoint(checkpoint):
    checkpoint = Path(checkpoint)
    record = json.loads(sidecar_path(checkpoint).read_text(encoding="utf8"))
    policy = record.get("policy")
    if (policy not in {POLICY, V2_POLICY}
            or record.get("manifest_sha256") != official_lock(policy)["manifest_sha256"]
            or record.get("checkpoint_sha256") != sha(checkpoint)):
        raise ValueError("Checkpoint does not match the official dental dataset provenance")
    return record
