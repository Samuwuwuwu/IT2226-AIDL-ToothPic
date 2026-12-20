"""Grounding DINO through the native Transformers implementation."""

from __future__ import annotations

from typing import Any

from PIL import Image

from aidl_ml.annotation.filtering import Prediction
from aidl_ml.annotation.runtime import LocalTeacher


class GroundingDinoTeacher(LocalTeacher):
    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        try:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as exc:
            raise RuntimeError("Install the grounding-dino ML extra.") from exc
        self.box_threshold = float(config.get("box_threshold", 0.25))
        self.text_threshold = float(config.get("text_threshold", 0.20))
        if not 0 <= self.box_threshold <= 1 or not 0 <= self.text_threshold <= 1:
            raise ValueError("Thresholds must be between 0 and 1")
        self.processor = AutoProcessor.from_pretrained(self.model_id, **self.load_options())
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            self.model_id, **self.load_options()
        )
        self.finish_loading()

    def predict(self, images: list[Image.Image], query: str) -> list[list[Prediction]]:
        if not images:
            return []
        inputs = self.prepare_inputs(self.processor(
            images=images, text=[query] * len(images), return_tensors="pt"
        ))
        with self.torch.inference_mode(), self.autocast_context():
            outputs = self.model(**inputs)
        results = self.processor.post_process_grounded_object_detection(
            outputs, input_ids=inputs["input_ids"], threshold=self.box_threshold,
            text_threshold=self.text_threshold, target_sizes=[(im.height, im.width) for im in images],
        )
        return [
            [
                Prediction(str(label), box, float(score))
                for label, box, score in zip(
                    result["text_labels"], result["boxes"].detach().cpu().tolist(),
                    result["scores"].detach().cpu().tolist(), strict=True,
                )
            ]
            for result in results
        ]
