"""Run the research image classifier on a local photo.

The scores are uncalibrated dataset-label scores, not clinical diagnoses.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torchvision import models

from aidl_ml.detection import CLASSES
from aidl_ml.detection.data import sha
from aidl_ml.detection.image_classifier import (
    ImageDataset,
    image_tensor,
    load_records,
    predict,
    score_predictions,
)


def load_classifier(run, device):
    report = json.loads((run / "metrics.json").read_text(encoding="utf8"))
    checkpoint = run / "best.pt"
    if sha(checkpoint) != report["checkpoint_sha256"]:
        raise ValueError("Classifier checkpoint differs from the recorded run")
    if tuple(report["harmonized"]["classes"]) != CLASSES:
        raise ValueError("Classifier class order differs from the recorded run")
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES) + int(report.get("healthy_class", False)))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def classify(image, run, device="cpu"):
    model = load_classifier(run, device)
    with torch.inference_mode():
        scores = model(image_tensor(image, 224, False).unsqueeze(0).to(device)).sigmoid()[0].cpu().tolist()
    classes = (*CLASSES, "healthy") if len(scores) == len(CLASSES) + 1 else CLASSES
    return {cls: score for cls, score in zip(classes, scores, strict=True)}


def evaluate_test(run, detector, output, device_name="cuda"):
    """Score the preselected classifier and detector once on the frozen test split."""
    from ultralytics import YOLO

    from aidl_ml.detection.checkpoint_provenance import verify_checkpoint
    from aidl_ml.detection.dataset_export import OFFICIAL_ROOT, validate_export
    from aidl_ml.detection.image_metrics import image_records

    if output.exists():
        raise FileExistsError(output)
    validate_export(OFFICIAL_ROOT, verify_images=False)
    report = json.loads((run / "metrics.json").read_text(encoding="utf8"))
    if "detector" not in report:
        raise ValueError("The classifier run has no recorded detector comparison")
    manifest = sha(OFFICIAL_ROOT / "manifest.jsonl")
    verify_checkpoint(detector)
    if manifest != report["manifest_sha256"] or sha(detector) != report["detector"]["checkpoint_sha256"]:
        raise ValueError("Dataset or detector differs from the validation comparison")
    records = load_records(OFFICIAL_ROOT, ("valid", "test"))
    def ids(rows):
        return hashlib.sha256("\n".join(r["id"] for r in rows).encode()).hexdigest()

    if ids(records["valid"]) != report["validation_ids_sha256"]:
        raise ValueError("Validation population changed")
    device = torch.device(device_name)
    torch.set_num_threads(2)
    model = load_classifier(run, device)
    test = records["test"]
    loader = torch.utils.data.DataLoader(ImageDataset(test, 224), batch_size=64, num_workers=0)
    scores = predict(model, loader, device)
    detector_model = YOLO(str(detector))
    if list(detector_model.names.values()) != list(CLASSES):
        raise ValueError("Unexpected detector classes")
    detector_scores = {r["image_id"]: [r["max_scores"].get(c, 0.0) for c in CLASSES]
                       for r in image_records(detector_model, OFFICIAL_ROOT / "dataset.yaml", "test", .001,
                                              "0" if device.type == "cuda" else "cpu", 640, 16)}
    if set(detector_scores) != {r["id"] for r in test}:
        raise ValueError("Detector test population differs")
    ordered = [detector_scores[r["id"]] for r in test]
    result = {"split": "test", "images": len(test), "manifest_sha256": manifest, "test_ids_sha256": ids(test),
              "classifier_sha256": report["checkpoint_sha256"], "detector_sha256": sha(detector),
              "detector_confidence_floor": .001, "classifier": score_predictions(test, scores),
              "detector": score_predictions(test, ordered),
              "notes": "Unlabelled pairs are weak negatives and combined-only calculus is masked. "
                       "The checkpoints and rules were selected on validation. Test labels are unverified."}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--image", type=Path)
    action.add_argument("--test", action="store_true")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--detector", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.test:
        if not args.detector or not args.output:
            parser.error("--test requires --detector and --output")
        report = evaluate_test(args.run, args.detector, args.output, args.device)
        print(json.dumps({k: report[k]["macro_ap"] for k in ("classifier", "detector")}))
        return
    print(json.dumps({"uncalibrated_label_scores": classify(args.image, args.run, args.device)}, indent=2))


if __name__ == "__main__":
    main()
