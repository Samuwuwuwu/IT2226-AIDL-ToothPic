"""Optional Microsoft Florence-2 teacher using its pinned official model code."""

from __future__ import annotations

import re
from typing import Any

from PIL import Image

from aidl_ml.annotation.filtering import Prediction
from aidl_ml.annotation.runtime import LocalTeacher

TASKS = {"<OPEN_VOCABULARY_DETECTION>", "<CAPTION_TO_PHRASE_GROUNDING>", "<OD>"}


class Florence2Teacher(LocalTeacher):
    def __init__(self, config: dict[str, Any]):
        if not config.get("trust_remote_code") or not re.fullmatch(r"[0-9a-f]{40}", str(config.get("revision", ""))):
            raise ValueError("Florence-2 requires explicit trust_remote_code and a pinned commit revision")
        super().__init__(config)
        try:
            from huggingface_hub import snapshot_download
            from transformers import AutoModelForCausalLM, AutoProcessor
        except ImportError as exc:
            raise RuntimeError("Install the florence2 ML extra.") from exc
        self.task = str(config.get("task", "<OPEN_VOCABULARY_DETECTION>"))
        self.max_new_tokens = int(config.get("max_new_tokens", 256))
        self.num_beams = int(config.get("num_beams", 1))
        if self.task not in TASKS or self.max_new_tokens < 1 or self.num_beams < 1:
            raise ValueError("Invalid Florence-2 task or generation configuration")
        # Load the pinned snapshot locally. Transformers 4.57.3 can miss the
        # custom processor mapping when AutoProcessor is given a nondefault cache.
        snapshot = snapshot_download(
            self.model_id, revision=self.revision, cache_dir=config.get("cache_dir"),
            local_files_only=bool(config.get("local_files_only", False)),
            allow_patterns=["*.json", "*.txt", "*.py", "*.safetensors"],
        )
        self.processor = AutoProcessor.from_pretrained(
            snapshot, trust_remote_code=True, local_files_only=True
        )
        # The official checkpoint's custom code needs eager attention with Transformers 4.57.3.
        self.model, info = AutoModelForCausalLM.from_pretrained(
            snapshot, trust_remote_code=True, local_files_only=True,
            attn_implementation="eager", output_loading_info=True,
        )
        if info["missing_keys"] or info["unexpected_keys"] or info.get("mismatched_keys"):
            raise RuntimeError("Florence-2 checkpoint did not load completely")
        self.finish_loading()
        self.resolved_revision = self.resolved_revision or self.revision

    def render_prompt(self, query: str) -> str:
        if self.task == "<OD>":
            return self.task
        terms = [part.strip() for part in query.strip().strip(".").split(" . ") if part.strip()]
        return self.task + ", ".join(terms)

    def predict(self, images: list[Image.Image], query: str) -> list[list[Prediction]]:
        if not images:
            return []
        inputs = self.prepare_inputs(self.processor(
            images=images, text=[self.render_prompt(query)] * len(images),
            padding=True, return_tensors="pt",
        ))
        with self.torch.inference_mode(), self.autocast_context():
            tokens = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, num_beams=self.num_beams,
                # The pinned Microsoft code expects legacy cache tuples. Disable
                # generation caching with Transformers 4.57.3.
                do_sample=False, use_cache=False,
            )
        decoded = self.processor.batch_decode(tokens, skip_special_tokens=False)
        results = []
        for text, image in zip(decoded, images, strict=True):
            parsed = self.processor.post_process_generation(
                text, task=self.task, image_size=image.size
            )[self.task]
            boxes = parsed.get("bboxes", [])
            phrases = parsed.get("bboxes_labels", parsed.get("labels", []))
            # Generation does not provide calibrated per-box confidence.
            results.append([Prediction(str(phrase), box) for phrase, box in zip(phrases, boxes, strict=True)])
        return results
