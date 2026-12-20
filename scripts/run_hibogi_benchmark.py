"""Run pinned local teachers on the shared HI Bogi benchmark and pilot variants."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.annotation.prompts import Labels, read_yaml
from aidl_ml.annotation.schemas import clip_xyxy
from aidl_ml.datasets.manifest import ImageStore

PROMPTS = {
    "caries": "dental caries .",
    "decay": "tooth decay .",
    "visual": "a dark or brown area on a tooth .",
    "caption": "A close-up photo of teeth with dental caries.",
}
LOC = re.compile(r"<loc_(\d+)>")


def florence_predictions(teacher, image, query, task):
    """Use location-token likelihood as an explicitly uncalibrated ranking proxy."""
    teacher.task = task
    inputs = teacher.prepare_inputs(teacher.processor(
        images=[image], text=[teacher.render_prompt(query)], padding=True, return_tensors="pt"
    ))
    with teacher.torch.inference_mode(), teacher.autocast_context():
        generated = teacher.model.generate(
            **inputs, max_new_tokens=teacher.max_new_tokens, num_beams=1, do_sample=False,
            use_cache=False, return_dict_in_generate=True, output_scores=True,
        )
        ids = generated.sequences[0].tolist()
        tokens = teacher.processor.tokenizer.convert_ids_to_tokens(ids)
        groups = []
        for start in range(1, len(tokens) - 3):
            matches = [LOC.fullmatch(token) for token in tokens[start:start + 4]]
            if all(matches):
                loc = [int(match.group(1)) for match in matches]
                expected = [(v + 0.5) * (image.width if j % 2 == 0 else image.height) / 1000
                            for j, v in enumerate(loc)]
                log_probs = [teacher.torch.log_softmax(generated.scores[i - 1][0].float(), dim=-1)[ids[i]].item()
                             for i in range(start, start + 4)]
                groups.append((expected, math.exp(sum(log_probs) / 4)))
    decoded = teacher.processor.batch_decode(generated.sequences, skip_special_tokens=False)[0]
    parsed = teacher.processor.post_process_generation(decoded, task=task, image_size=image.size)[task]
    phrases = parsed.get("bboxes_labels", parsed.get("labels", []))
    results = []
    for phrase, raw_box in zip(phrases, parsed.get("bboxes", []), strict=True):
        box = clip_xyxy(raw_box, *image.size)
        if box is None:
            continue
        score = None
        if groups:
            distance, index = min((sum(abs(a - b) for a, b in zip(expected, raw_box, strict=True)), i)
                                  for i, (expected, _) in enumerate(groups))
            if distance < 2:
                _, score = groups.pop(index)
        results.append({"phrase": str(phrase), "box": box, "score": score,
                        "score_kind": "location_token_geomean" if score is not None else "unavailable"})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--teacher", choices=["dino", "florence"], required=True)
    parser.add_argument("--output", type=Path, required=True, help="New JSONL result path")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, help="Smoke test on the first N images")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("Limit must be positive")
    manifest_path = args.benchmark / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))["images"]
    if args.limit:
        manifest = manifest[:args.limit]
    config_name = "grounding_dino" if args.teacher == "dino" else "florence2"
    config = read_yaml(ROOT / f"ml/configs/annotation/{config_name}.yaml")
    config.update(local_files_only=True, cache_dir=str(ROOT / "ml/artifacts/huggingface/hub"))
    if args.teacher == "dino":
        config["box_threshold"] = 0.05
    signature = {"teacher": args.teacher, "configuration": config, "prompts": PROMPTS, "limit": args.limit,
                 "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(), "version": 1}
    meta_path = args.output.with_suffix(".meta.json")
    if args.output.exists() or meta_path.exists():
        if not args.resume or not args.output.exists() or not meta_path.exists():
            parser.error("Output exists or is incomplete. Use a new path or resume a matching run")
        if json.loads(meta_path.read_text(encoding="utf-8")) != signature:
            parser.error("Existing run metadata does not match this configuration")
        done = {(r["image_id"], r["variant"]) for r in
                (json.loads(line) for line in args.output.read_text(encoding="utf-8").splitlines())}
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(signature, indent=2) + "\n", encoding="utf-8")
        args.output.touch(exist_ok=False)
        done = set()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("HF_MODULES_CACHE", str(ROOT / "ml/artifacts/huggingface/modules"))
    labels = Labels.load(ROOT / "ml/configs/labels.yaml")
    if args.teacher == "dino":
        from aidl_ml.annotation.grounding_dino import GroundingDinoTeacher
        teacher = GroundingDinoTeacher(config)
    else:
        from aidl_ml.annotation.florence2 import Florence2Teacher
        teacher = Florence2Teacher(config)
    with ImageStore(args.benchmark / "images.zip") as store, args.output.open("a", encoding="utf-8") as output:
        for index, item in enumerate(manifest, 1):
            variants = ["caries", "visual"]
            if item["pilot"]:
                variants += ["decay"] + (["caption"] if args.teacher == "florence" else [])
            with store.image(item["file_name"]) as image:
                for variant in variants:
                    if (item["id"], variant) in done:
                        continue
                    teacher.synchronize()
                    start = time.perf_counter()
                    if args.teacher == "dino":
                        predictions = []
                        for p in teacher.predict([image], PROMPTS[variant])[0]:
                            if (box := clip_xyxy(p.box, *image.size)) is not None:
                                predictions.append({"phrase": p.phrase, "box": box, "score": p.confidence,
                                                    "score_kind": "dino_token_score"})
                    else:
                        task = "<CAPTION_TO_PHRASE_GROUNDING>" if variant == "caption" else "<OPEN_VOCABULARY_DETECTION>"
                        predictions = florence_predictions(teacher, image, PROMPTS[variant], task)
                    teacher.synchronize()
                    for prediction in predictions:
                        prediction["canonical_class"] = labels.resolve(prediction["phrase"])
                    row = {"image_id": item["id"], "variant": variant, "predictions": predictions,
                           "seconds": time.perf_counter() - start}
                    output.write(json.dumps(row, allow_nan=False) + "\n")
                    output.flush()
            if index % 25 == 0 or index == len(manifest):
                print(f"{args.teacher}: {index}/{len(manifest)}", flush=True)


if __name__ == "__main__":
    main()
