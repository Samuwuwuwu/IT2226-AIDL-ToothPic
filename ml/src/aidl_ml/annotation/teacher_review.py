"""Build local review artifacts from complete, unreviewed teacher streams."""

from __future__ import annotations

import hashlib
import html
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from aidl_ml.annotation.pseudo_labels import acceptance_summary, select_labels
from aidl_ml.annotation.teacher_run import atomic_bytes, digest_file, encoded, read_json, read_stream
from aidl_ml.datasets.manifest import ImageStore

COLORS = {"caries": "#ff6868", "calculus": "#ffe04c", "mouth_ulcer": "#36dcff",
          "tooth_discoloration": "#f397ff"}
REVIEW_THRESHOLD = 0.40


def review_reasons(record, media, boxes):
    reasons = []
    if media["status"] != "usable":
        reasons.append("qwen_" + media["status"])
    if set(media["issues"]) - {"none"}:
        reasons.append("media_issues")
    shown = [b for b in boxes if b["score"] >= REVIEW_THRESHOLD]
    label = record["original_label"]
    if not shown:
        reasons.append("no_display_boxes")
    if label in COLORS and not any(b["canonical_class"] == label for b in shown):
        reasons.append("source_label_without_matching_proposal")
    if label in {"normal", "hypodontia"} and shown:
        reasons.append("proposals_on_non_finding_source_label")
    return reasons


def summary(joined):
    groups = {}
    for row in joined:
        label = row["source"]["original_label"] or "unlabelled"
        if label not in groups:
            groups[label] = {"images": 0, "qwen_status": Counter(), "anatomy": Counter(),
                             "media_issues": Counter(), "boxes_by_class": Counter(),
                             "images_by_predicted_class": Counter(), "images_without_display_boxes": 0}
        g = groups[label]
        media = row["qwen"]["result"]
        boxes = [b for b in row["toothvlm"]["result"] if b["score"] >= REVIEW_THRESHOLD]
        g["images"] += 1
        g["qwen_status"][media["status"]] += 1
        g["anatomy"].update(set(media["visible_anatomy"]))
        g["media_issues"].update(set(media["issues"]))
        g["boxes_by_class"].update(b["canonical_class"] for b in boxes)
        g["images_by_predicted_class"].update({b["canonical_class"] for b in boxes})
        g["images_without_display_boxes"] += not boxes
    return {"review_threshold": REVIEW_THRESHOLD, "by_source_label": groups,
            "note": "Counts are provisional model outputs. Source labels are image-level. No boxes does not mean healthy."}


def thumbnail(image, boxes, path):
    with image.copy() as thumb:
        thumb.thumbnail((480, 360), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(thumb)
        sx, sy = thumb.width / image.width, thumb.height / image.height
        for b in boxes:
            if b["score"] < REVIEW_THRESHOLD:
                continue
            x1, y1, x2, y2 = b["box"]
            color = COLORS.get(b["canonical_class"], "white")
            xy = (x1 * sx, y1 * sy, x2 * sx, y2 * sy)
            draw.rectangle(xy, outline=color, width=2)
            draw.text((xy[0], xy[1]), f'{b["canonical_class"]} {b["score"]:.2f}', fill=color,
                      stroke_width=1, stroke_fill="black")
        thumb.save(path, "JPEG", quality=88)


def build_review(directory: Path, manifest: list[dict], store: ImageStore):
    streams = {stage: read_stream(directory, stage, manifest) for stage in ("qwen", "toothvlm", "consistency")}
    if any(len(rows) != len(manifest) for rows in streams.values()):
        raise ValueError("Both streams must be complete before building final outputs")
    provenance = {name: digest_file(directory / name) for name in
                  ("run.json", "manifest.json", "qwen.config.json", "toothvlm.config.json",
                   "consistency.config.json", "qwen.jsonl", "toothvlm.jsonl", "consistency.jsonl")}
    final = directory / "final"
    if final.exists():
        if read_json(final / "provenance.json") != provenance:
            raise ValueError("Existing final outputs do not match the streams")
        return
    joined = []
    policy = read_json(directory / "run.json")["pseudo_policy"]
    for record, q, t, c in zip(manifest, streams["qwen"], streams["toothvlm"], streams["consistency"], strict=True):
        reasons = review_reasons(record, q["result"], t["result"])
        decisions = select_labels(t["result"], q["result"], c["result"], record["width"], record["height"], policy)
        joined.append({"image_id": record["image_id"], "source": record, "qwen": q,
                       "toothvlm": t, "consistency": c, "pseudo_decisions": decisions,
                       "review_reasons": reasons, "review_complete": False})
    # Ranking is a review heuristic, independent of detector confidence.
    weights = {"qwen_unusable": 4, "qwen_uncertain": 3, "qwen_limited": 2, "media_issues": 2,
               "no_display_boxes": 1, "source_label_without_matching_proposal": 2,
               "proposals_on_non_finding_source_label": 2}
    queue = sorted(joined, key=lambda r: (-sum(weights[x] for x in r["review_reasons"]), r["image_id"]))
    temp = Path(tempfile.mkdtemp(prefix="review-build-", dir=directory))
    try:
        images = temp / "images"
        images.mkdir()
        atomic_bytes(temp / "joined.jsonl", b"".join(encoded(row) for row in joined))
        atomic_bytes(temp / "summary.json", encoded({**summary(joined), "pseudo_acceptance": acceptance_summary(joined)}))
        def pseudo_rows():
            for row in joined:
                boxes = [row["toothvlm"]["result"][d["proposal_index"]] for d in row["pseudo_decisions"] if d["accepted"]]
                if boxes:
                    yield encoded({"image_id": row["image_id"], "relative_path": row["source"]["relative_path"],
                                   "sha256": row["source"]["sha256"], "width": row["source"]["width"],
                                   "height": row["source"]["height"], "origin": "automated-pseudo-label",
                                   "reviewed": False, "proposals": boxes})
        atomic_bytes(temp / "pseudo_labels.jsonl", b"".join(pseudo_rows()))
        atomic_bytes(temp / "review_queue.jsonl", b"".join(encoded({
            "rank": i, "image_id": r["image_id"], "reasons": r["review_reasons"],
            "priority": sum(weights[x] for x in r["review_reasons"])} ) for i, r in enumerate(queue, 1)))
        for row in joined:
            with store.image(row["source"]["relative_path"]) as image:
                thumbnail(image, row["toothvlm"]["result"], images / (row["image_id"] + ".jpg"))
        page_size = 24
        pages = (len(queue) + page_size - 1) // page_size
        for page in range(pages):
            nav = " | ".join(f'<a href="page_{n + 1:04d}.html">{n + 1}</a>' for n in range(pages))
            cards = []
            for row in queue[page * page_size:(page + 1) * page_size]:
                media = row["qwen"]["result"]
                esc = lambda value: html.escape(str(value), quote=True)
                boxes = Counter(b["canonical_class"] for b in row["toothvlm"]["result"]
                                if b["score"] >= REVIEW_THRESHOLD)
                cards.append(f'<article><img src="images/{row["image_id"]}.jpg" alt="Teacher overlay">'
                             f'<p>{esc(row["source"]["relative_path"])}</p><p>{esc(row["image_id"])}</p>'
                             f'<p>Qwen status: {esc(media["status"])}<br>Anatomy: {esc(", ".join(media["visible_anatomy"]))}'
                             f'<br>Issues: {esc(", ".join(media["issues"]))}<br>{esc(media["reason"])}</p>'
                             f'<p>Boxes: {esc(dict(boxes))}</p><p>Review: {esc(", ".join(row["review_reasons"]))}</p></article>')
            doc = ('<!doctype html><meta charset="utf-8"><title>Teacher review</title>'
                   '<style>body{font:15px system-ui;background:#171c22;color:#eee;margin:2rem}'
                   'a{color:#9df}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:1rem}'
                   'article{background:#252c34;padding:1rem;overflow-wrap:anywhere}img{max-width:100%}</style>'
                   f'<h1>Teacher review</h1><p>Proposals at 0.40. Review required. Source labels are image-level.</p>'
                   f'<nav>{nav}</nav><section>{"".join(cards)}</section>')
            atomic_bytes(temp / f"page_{page + 1:04d}.html", doc.encode())
        atomic_bytes(temp / "index.html", b'<!doctype html><meta charset="utf-8"><a href="page_0001.html">Open review sheets</a>')
        atomic_bytes(temp / "provenance.json", encoded(provenance))
        os.replace(temp, final)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
