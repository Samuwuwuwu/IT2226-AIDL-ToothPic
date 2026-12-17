"""Pinned local teacher loading and batched prediction helpers."""

from __future__ import annotations

import math
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.annotation.prompts import read_yaml
from aidl_ml.annotation.schemas import clip_xyxy

LOC = re.compile(r"<loc_(\d+)>")


def florence_batch(teacher, images, query):
    """Decode a batch and attach the same location-token proxy as the baseline."""
    task = "<OPEN_VOCABULARY_DETECTION>"
    teacher.task = task
    inputs = teacher.prepare_inputs(teacher.processor(
        images=images, text=[teacher.render_prompt(query)] * len(images), padding=True, return_tensors="pt"
    ))
    with teacher.torch.inference_mode(), teacher.autocast_context():
        generated = teacher.model.generate(
            **inputs, max_new_tokens=teacher.max_new_tokens, num_beams=1, do_sample=False,
            use_cache=False, return_dict_in_generate=True, output_scores=True,
        )
        decoded = teacher.processor.batch_decode(generated.sequences, skip_special_tokens=False)
        results = []
        for batch_index, (text, image) in enumerate(zip(decoded, images, strict=True)):
            ids = generated.sequences[batch_index].tolist()
            tokens = teacher.processor.tokenizer.convert_ids_to_tokens(ids)
            groups = []
            for start in range(1, len(tokens) - 3):
                matches = [LOC.fullmatch(token) for token in tokens[start:start + 4]]
                if all(matches):
                    loc = [int(match.group(1)) for match in matches]
                    expected = [(v + 0.5) * (image.width if j % 2 == 0 else image.height) / 1000
                                for j, v in enumerate(loc)]
                    log_probs = [teacher.torch.log_softmax(generated.scores[i - 1][batch_index].float(), dim=-1)[ids[i]].item()
                                 for i in range(start, start + 4)]
                    groups.append((expected, math.exp(sum(log_probs) / 4)))
            parsed = teacher.processor.post_process_generation(text, task=task, image_size=image.size)[task]
            phrases = parsed.get("bboxes_labels", parsed.get("labels", []))
            predictions = []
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
                predictions.append({"phrase": str(phrase), "box": box, "score": score,
                                    "score_kind": "location_token_geomean" if score is not None else "unavailable"})
            results.append(predictions)
    return results


def predict_batch(teacher, name, images, query):
    if name == "florence":
        return florence_batch(teacher, images, query)
    return [[{"phrase": p.phrase, "box": box, "score": p.confidence, "score_kind": "dino_token_score"}
             for p in predictions if (box := clip_xyxy(p.box, *image.size)) is not None]
            for image, predictions in zip(images, teacher.predict(images, query), strict=True)]


def load_teacher(name, box_threshold=0.05):
    config_name = "grounding_dino" if name == "dino" else "florence2"
    config = read_yaml(ROOT / f"ml/configs/annotation/{config_name}.yaml")
    config.update(local_files_only=True, cache_dir=str(ROOT / "ml/artifacts/huggingface/hub"))
    if name == "dino":
        config["box_threshold"] = box_threshold
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("HF_MODULES_CACHE", str(ROOT / "ml/artifacts/huggingface/modules"))
    if name == "dino":
        from aidl_ml.annotation.grounding_dino import GroundingDinoTeacher
        teacher = GroundingDinoTeacher(config)
    else:
        from aidl_ml.annotation.florence2 import Florence2Teacher
        teacher = Florence2Teacher(config)
    return teacher, config
