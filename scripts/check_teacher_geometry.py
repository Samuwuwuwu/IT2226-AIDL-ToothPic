"""Check the pinned processors' box conversion with synthetic coordinates."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def close_to(actual, expected, tolerance=0.01):
    if len(actual) != len(expected) or any(abs(a - b) > tolerance for a, b in zip(actual, expected, strict=True)):
        raise AssertionError(f"Expected {expected}, received {actual}")


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("HF_MODULES_CACHE", str(ROOT / "ml/artifacts/huggingface/modules"))
    import sys

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor
    sys.path.insert(0, str(ROOT / "ml/src"))
    from aidl_ml.annotation.prompts import read_yaml

    cache = str(ROOT / "ml/artifacts/huggingface/hub")
    processors = []
    for name in ("grounding_dino", "florence2"):
        config = read_yaml(ROOT / f"ml/configs/annotation/{name}.yaml")
        snapshot = snapshot_download(config["model_id"], revision=config["revision"], cache_dir=cache,
                                     local_files_only=True)
        processors.append(AutoProcessor.from_pretrained(snapshot, local_files_only=True,
                                                        trust_remote_code=name == "florence2"))
    dino, florence = processors
    ids = dino.tokenizer("tooth .", return_tensors="pt")["input_ids"]
    logits = torch.full((1, 1, 256), -20.0)
    logits[0, 0, 1] = 20.0
    output = SimpleNamespace(logits=logits, pred_boxes=torch.tensor([[[0.25, 0.5, 0.1, 0.2]]]))
    dino_box = dino.post_process_grounded_object_detection(
        output, input_ids=ids, threshold=0.25, text_threshold=0.2, target_sizes=[(500, 1000)]
    )[0]["boxes"][0].tolist()
    close_to(dino_box, [200, 200, 300, 300])
    text = "<s>tooth<loc_100><loc_200><loc_400><loc_600></s>"
    parsed = florence.post_process_generation(text, task="<OPEN_VOCABULARY_DETECTION>", image_size=(1000, 500))
    florence_box = parsed["<OPEN_VOCABULARY_DETECTION>"]["bboxes"][0]
    close_to(florence_box, [100.5, 100.25, 400.5, 300.25])
    print(json.dumps({"dino_box": dino_box, "florence_box": florence_box, "passed": True}, indent=2))


if __name__ == "__main__":
    main()
