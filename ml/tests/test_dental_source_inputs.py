import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "dental"))
from verify_dental_source_inputs import audit_inputs, sha256  # noqa: E402


def test_source_input_checker_reports_missing_and_changed_inputs(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    good = root / "data" / "one.zip"
    good.parent.mkdir()
    good.write_bytes(b"dataset")
    export = root / "export.json"
    export.write_text(json.dumps({
        "dataset_version": "2",
        "files_sha256": {"manifest.jsonl": "manifest-hash"},
        "input_sha256": {
            "data/one.zip": sha256(good),
            "data/missing.zip": "b" * 64,
        },
    }))

    result = audit_inputs(export, root)

    assert result["counts"] == {"verified": 1, "missing": 1, "hash_mismatch": 0, "invalid_path": 0}
    assert result["rebuild_inputs_complete"] is False


def test_source_input_checker_rejects_paths_outside_repository(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    export = root / "export.json"
    export.write_text(json.dumps({"input_sha256": {"../outside.zip": "a" * 64}}))

    result = audit_inputs(export, root)

    assert result["counts"]["invalid_path"] == 1
