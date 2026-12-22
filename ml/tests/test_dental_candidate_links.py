import json
import sys
import zipfile
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import dental_dataset_inputs as inputs
from audit_roboflow_candidates import read_export, target


def test_lna_discoloration_is_mapped_only_for_its_source(tmp_path):
    archive = tmp_path / "source.zip"
    coco = {"categories": [{"id": 1, "name": "discoloration"}],
            "images": [{"id": 2, "file_name": "photo.jpg", "width": 100, "height": 100}],
            "annotations": [{"image_id": 2, "category_id": 1, "bbox": [10, 20, 30, 40]}]}
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("train/_annotations.coco.json", json.dumps(coco))
        stream.writestr("train/photo.jpg", b"fixture")
    with zipfile.ZipFile(archive) as stream:
        rows, _ = read_export("lna_v6", stream)
    assert rows[0]["boxes"][0]["target"] == "tooth_discoloration"
    assert rows[0]["boxes"][0]["box"] == [.1, .2, .4, .6]
    assert target("discoloration", "another_source") is None


def test_combining_saved_audits_offsets_local_links(tmp_path, monkeypatch):
    old = tmp_path / "old.jsonl"
    new = tmp_path / "new"
    new.mkdir()
    old.write_text(json.dumps({"candidate_index": 0, "source": "old", "member": "a",
                               "candidate_links": []}) + "\n", encoding="utf8")
    rows = [{"candidate_index": 0, "source": "new", "member": "b", "candidate_links": []},
            {"candidate_index": 1, "source": "new", "member": "c", "candidate_links": [{"index": 0}]}]
    (new / "matches.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
    monkeypatch.setattr(inputs, "MATCHES", old)
    monkeypatch.setattr(inputs, "NEW_SOURCES", {"new": {"audit": new}})
    combined = inputs.candidate_matches()
    assert [r["candidate_index"] for r in combined] == [0, 1, 2]
    assert combined[2]["candidate_links"][0]["index"] == 1


def test_source_audit_reuses_existing_runner(tmp_path, monkeypatch):
    import audit_new_dental_source as wrapper

    calls = []
    monkeypatch.setattr(wrapper.audit, "ARCHIVES", {})
    monkeypatch.setattr(wrapper.audit, "run", calls.append)
    monkeypatch.setattr(sys, "argv", ["audit_new_dental_source.py", "--source", "lna_v6",
                                      "--output", str(tmp_path / "audit")])
    wrapper.main()
    assert wrapper.audit.ARCHIVES == {"lna_v6": "Dental_Data_LnA.v6i.coco-segmentation.zip"}
    assert calls[0].output == tmp_path / "audit"
    assert calls[0].archives == Path("data/external/roboflow")
