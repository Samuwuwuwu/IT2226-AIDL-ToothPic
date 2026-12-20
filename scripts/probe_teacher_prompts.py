"""Record raw outputs for controlled prompt comparisons on selected review images."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.annotation.prompts import Labels, read_yaml
from aidl_ml.annotation.schemas import clip_xyxy, load_annotations
from aidl_ml.datasets.manifest import ImageStore

PROBES = {
    "tooth": "tooth .",
    "mouth": "mouth .",
    "caries": "dental caries .",
    "caries_synonyms": "dental caries . tooth decay .",
    "caries_visual": "a dark or brown area on a tooth .",
    "calculus": "dental calculus .",
    "ulcer": "mouth ulcer .",
    "ulcer_synonyms": "mouth ulcer . oral ulcer .",
    "ulcer_visual": "a small pale sore inside the mouth .",
    "discoloration": "tooth discoloration .",
    "airplane": "airplane .",
}
CAPTIONS = {
    "caption_ulcer": "A close-up of an open mouth with a small pale spot on the inner lip.",
    "caption_tooth": "A close-up of a tooth with a dark area on its surface.",
    "caption_general": "A close-up of teeth, gums and the inside of a mouth.",
}


def florence_debug(teacher, image, query):
    prompt = teacher.render_prompt(query)
    inputs = teacher.prepare_inputs(teacher.processor(
        images=[image], text=[prompt], padding=True, return_tensors="pt"
    ))
    with teacher.torch.inference_mode(), teacher.autocast_context():
        tokens = teacher.model.generate(
            **inputs, max_new_tokens=teacher.max_new_tokens, num_beams=teacher.num_beams,
            do_sample=False, use_cache=False,
        )
    decoded = teacher.processor.batch_decode(tokens, skip_special_tokens=False)[0]
    parsed = teacher.processor.post_process_generation(decoded, task=teacher.task, image_size=image.size)[teacher.task]
    phrases = parsed.get("bboxes_labels", parsed.get("labels", []))
    boxes = parsed.get("bboxes", [])
    expanded = teacher.processor._construct_prompts([prompt])[0]
    return list(zip(phrases, boxes, strict=True)), {"expanded_prompt": expanded, "decoded": decoded}


def dino_debug(teacher, image, query):
    inputs = teacher.prepare_inputs(teacher.processor(images=[image], text=[query], return_tensors="pt"))
    with teacher.torch.inference_mode(), teacher.autocast_context():
        outputs = teacher.model(**inputs)
    result = teacher.processor.post_process_grounded_object_detection(
        outputs, input_ids=inputs["input_ids"], threshold=teacher.box_threshold,
        text_threshold=teacher.text_threshold, target_sizes=[(image.height, image.width)],
    )[0]
    probabilities = outputs.logits[0].sigmoid().detach().cpu()
    indices = (probabilities.amax(dim=-1) > teacher.box_threshold).nonzero().flatten().tolist()
    ids = inputs["input_ids"][0].detach().cpu().tolist()
    tokens = teacher.processor.tokenizer.convert_ids_to_tokens(ids)
    diagnostics = []
    for index in indices:
        values = probabilities[index, :len(tokens)].tolist()
        ranked = sorted(enumerate(values), key=lambda pair: pair[1], reverse=True)[:8]
        diagnostics.append([{"position": pos, "token": tokens[pos], "score": value}
                            for pos, value in ranked])
    raw = list(zip(result["text_labels"], result["boxes"].detach().cpu().tolist(),
                   result["scores"].detach().cpu().tolist(), strict=True))
    if len(raw) != len(diagnostics):
        raise ValueError("DINO query indices do not align with postprocessed boxes")
    return raw, {"token_diagnostics": diagnostics}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", choices=["grounding-dino", "florence2"], required=True)
    parser.add_argument("--reference", type=Path, required=True, help="Existing run defining review numbers")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--numbers", type=int, nargs="+", default=[1, 7, 11, 12, 19, 21])
    parser.add_argument("--probes", nargs="+", choices=[*PROBES, *CAPTIONS, "combined"],
                        default=[*PROBES, "combined"])
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--florence-task", choices=["<OPEN_VOCABULARY_DETECTION>", "<CAPTION_TO_PHRASE_GROUNDING>"])
    parser.add_argument("--token-scores", action="store_true", help="Record DINO token scores per retained box")
    args = parser.parse_args()
    if args.output.exists() or args.num_beams < 1:
        parser.error("Output must be new and beam count must be positive")
    if args.token_scores and args.teacher != "grounding-dino":
        parser.error("Token scores are available for DINO only")
    if args.florence_task and args.teacher != "florence2":
        parser.error("Florence tasks are available for Florence only")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("HF_MODULES_CACHE", str(ROOT / "ml/artifacts/huggingface/modules"))
    labels = Labels.load(ROOT / "ml/configs/labels.yaml")
    name = "grounding_dino" if args.teacher == "grounding-dino" else "florence2"
    config = read_yaml(ROOT / f"ml/configs/annotation/{name}.yaml")
    config.update(local_files_only=True, cache_dir=str(ROOT / "ml/artifacts/huggingface/hub"))
    if args.teacher == "florence2":
        from aidl_ml.annotation.florence2 import Florence2Teacher
        config["num_beams"] = args.num_beams
        if args.florence_task:
            config["task"] = args.florence_task
        teacher = Florence2Teacher(config)
    else:
        from aidl_ml.annotation.grounding_dino import GroundingDinoTeacher
        teacher = GroundingDinoTeacher(config)
    records = sorted(load_annotations(args.reference), key=lambda r: (r.original_label or "", r.relative_path))
    if any(n < 1 or n > len(records) for n in args.numbers):
        parser.error("Review number is outside the reference")
    results = []
    with ImageStore(args.images) as store:
        for number in args.numbers:
            record = records[number - 1]
            with store.image(record.relative_path) as image:
                for probe in args.probes:
                    query = (labels.queries("open", None, "combined")[0] if probe == "combined"
                             else {**PROBES, **CAPTIONS}[probe])
                    start = time.perf_counter()
                    if args.teacher == "florence2":
                        raw, extra = florence_debug(teacher, image, query)
                    elif args.token_scores:
                        raw, extra = dino_debug(teacher, image, query)
                    else:
                        raw = [(p.phrase, p.box, p.confidence) for p in teacher.predict([image], query)[0]]
                        extra = {}
                    items = []
                    for item in raw:
                        phrase, box = item[:2]
                        score = item[2] if len(item) > 2 else None
                        items.append({"phrase": str(phrase), "box": clip_xyxy(box, *image.size),
                                      "score": score if score is not None and math.isfinite(score) else None,
                                      "canonical_class": labels.resolve(str(phrase))})
                    results.append({"number": number, "image_id": record.image_id,
                                    "image_label": record.original_label, "relative_path": record.relative_path,
                                    "width": image.width, "height": image.height, "probe": probe,
                                    "query": query, "predictions": items, **extra,
                                    "elapsed_seconds": time.perf_counter() - start})
            print(f"{args.teacher}: reviewed #{number}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"teacher": vars(teacher.metadata("open", [])), "results": results},
                                      indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
