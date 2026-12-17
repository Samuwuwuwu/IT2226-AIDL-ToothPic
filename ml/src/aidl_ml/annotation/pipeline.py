"""Run a local teacher over an existing, provenance-preserving manifest."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from aidl_ml.annotation.evaluation import summarize
from aidl_ml.annotation.filtering import filter_predictions
from aidl_ml.annotation.prompts import Labels
from aidl_ml.annotation.runtime import LocalTeacher
from aidl_ml.annotation.schemas import ImageRecord, clip_xyxy
from aidl_ml.datasets.manifest import ImageStore


def annotate(
    records: list[ImageRecord], store: ImageStore, teacher: LocalTeacher, labels: Labels,
    *, mode: str, style: str = "combined",
    progress: Callable[[int, int], None] | None = None,
    raw_predictions: list[dict[str, Any]] | None = None,
) -> tuple[list[ImageRecord], dict[str, Any]]:
    if getattr(teacher, "task", None) == "<OD>" and (mode != "open" or style != "combined"):
        raise ValueError("Florence <OD> requires open mode with combined prompts")
    groups: dict[tuple[str, ...], list[ImageRecord]] = defaultdict(list)
    results: dict[str, ImageRecord] = {}
    for record in records:
        queries = labels.queries(mode, record.original_label, style)
        if not queries:
            results[record.image_id] = replace(
                record, teacher=teacher.metadata(mode, []), findings=[],
                skipped_reason="No box prompt for this image-level label",
            )
        else:
            groups[tuple(queries)].append(record)

    teacher.synchronize()
    teacher.reset_peak_memory()
    start = time.perf_counter()
    completed = len(results)
    filter_counts = {"unknown_phrase": 0, "invalid_box_or_score": 0}
    if progress:
        progress(completed, len(records))
    for queries, group in groups.items():
        for offset in range(0, len(group), teacher.batch_size):
            batch = group[offset:offset + teacher.batch_size]
            images = [store.image(record.relative_path) for record in batch]
            try:
                predictions = [[] for _ in batch]
                for query in queries:
                    output = teacher.predict(images, query)
                    if len(output) != len(batch):
                        raise ValueError("Teacher returned a different batch size")
                    for record, target, items in zip(batch, predictions, output, strict=True):
                        target.extend(items)
                        if raw_predictions is not None:
                            for item in items:
                                score = item.confidence
                                raw_predictions.append({
                                    "image_id": record.image_id, "query": query, "phrase": item.phrase,
                                    "canonical_class": labels.resolve(item.phrase),
                                    "box": clip_xyxy(item.box, record.width, record.height),
                                    "confidence": score if score is not None and math.isfinite(score) else None,
                                })
                for record, items in zip(batch, predictions, strict=True):
                    findings, counts = filter_predictions(items, labels, record.width, record.height)
                    for name, count in counts.items():
                        filter_counts[name] += count
                    results[record.image_id] = replace(
                        record, teacher=teacher.metadata(mode, list(queries)), findings=findings,
                        skipped_reason=None, review_complete=False,
                    )
            finally:
                for image in images:
                    image.close()
            completed += len(batch)
            if progress:
                progress(completed, len(records))
    teacher.synchronize()
    elapsed = time.perf_counter() - start
    ordered = [results[record.image_id] for record in records]
    summary = summarize(ordered)
    summary.update({
        "mode": mode, "prompt_style": style, "elapsed_seconds": elapsed,
        "gpu_memory": teacher.memory_observation(), "filtered_predictions": filter_counts,
        "teacher": vars(teacher.metadata(mode, [])),
    })
    return ordered, summary
