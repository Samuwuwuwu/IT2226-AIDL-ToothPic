"""Keep Scan checkpoints tied to the official frozen dental dataset."""

import json
from pathlib import Path

from aidl_ml.detection.data import sha
from aidl_ml.detection.dataset_export import (
    OFFICIAL_LOCK,
    OFFICIAL_V2_LOCK,
    OFFICIAL_V2_ROOT,
    OFFICIAL_V2_1_ROOT,
    POLICY,
    V2_POLICY,
    portable_provenance_sha256,
    validate_export,
)

V2_1_POLICY = "dental-canonical-v2-derived"


def official_lock(policy=POLICY):
    path = {POLICY: OFFICIAL_LOCK, V2_POLICY: OFFICIAL_V2_LOCK,
            V2_1_POLICY: OFFICIAL_V2_1_ROOT / "dataset_lock.json"}.get(policy)
    if path is None:
        raise ValueError(f"Unsupported dental checkpoint policy: {policy}")
    return json.loads(path.read_text(encoding="utf8"))


def sidecar_path(checkpoint):
    return Path(checkpoint).with_suffix(".provenance.json")


def record_checkpoint(checkpoint, manifest_sha256):
    checkpoint = Path(checkpoint)
    policy = next((p for p in (POLICY, V2_POLICY, V2_1_POLICY)
                   if manifest_sha256 == official_lock(p)["manifest_sha256"]), None)
    if policy is None:
        raise ValueError("Checkpoint was not trained on the official dental manifest")
    record = {"policy": policy, "manifest_sha256": manifest_sha256,
              "checkpoint_sha256": sha(checkpoint)}
    if policy == V2_1_POLICY:
        export = json.loads((OFFICIAL_V2_1_ROOT / "export.json").read_text(encoding="utf8"))
        record["derived_from"] = export.get("derived_from")
    sidecar_path(checkpoint).write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    return record


def verify_checkpoint(checkpoint):
    checkpoint = Path(checkpoint)
    record = json.loads(sidecar_path(checkpoint).read_text(encoding="utf8"))
    policy = record.get("policy")
    if policy == V2_1_POLICY:
        _verify_v2_1_lock()
        export = json.loads((OFFICIAL_V2_1_ROOT / "export.json").read_text(encoding="utf8"))
        dataset_ok = record.get("derived_from") == export.get("derived_from")
    else:
        dataset_ok = policy in {POLICY, V2_POLICY}
    if (not dataset_ok
            or record.get("manifest_sha256") != official_lock(policy)["manifest_sha256"]
            or record.get("checkpoint_sha256") != sha(checkpoint)):
        raise ValueError("Checkpoint does not match the official dental dataset provenance")
    return record


def _verify_v2_1_lock():
    """Verify that the local pseudo-free V2.1 export still matches its lock."""
    root = OFFICIAL_V2_1_ROOT.resolve()
    export = json.loads((root / "export.json").read_text(encoding="utf8"))
    if (Path(str(export.get("derived_from", ""))).resolve() != OFFICIAL_V2_ROOT.resolve()
            or export.get("dataset_version") != "2.1"
            or export.get("include_pseudo") is not False):
        raise ValueError("V2.1 export identity or pseudo-label policy changed")
    checked = validate_export(root, verify_images=True)
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf8"))
    lock = official_lock(V2_1_POLICY)
    split_counts = {name: count for name, count in checked["splits"].items()}
    if (checked["manifest_sha256"] != lock.get("manifest_sha256")
            or portable_provenance_sha256(provenance) != lock.get("portable_provenance_sha256")
            or split_counts != lock.get("split_images")
            or any(annotation.get("source") == "school_pseudo"
                   for row in provenance.values()
                   for annotation in row.get("source_annotations", []))):
        raise ValueError("V2.1 dataset does not match its recorded lock")
    return checked
