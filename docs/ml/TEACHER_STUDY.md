# DINO and Florence pilot

The pinned teachers ran on the RTX 3060. Neither produced consistently useful
lesion boxes in the visual review. DINO was the more practical proposal tool.
Florence often repeated the prompt and returned a near-full-frame box.

Seed 42 selected 25 school images, five each from caries, calculus,
discoloration, ulcer and normal. Guided runs skipped normal. The source has
folder labels without reference boxes. Label hits ignore location and cannot
measure detection accuracy.

| Run | Boxes | Label hits out of 20 | Normal with boxes | Median area |
| --- | ---: | ---: | ---: | ---: |
| DINO guided | 42 | 15 | skipped | 71.2% |
| DINO open | 68 | 11 | 3/5 | 39.8% |
| DINO per class | 202 | 15 | 5/5 | 73.0% |
| DINO strict | 23 | 6 | 1/5 | 92.0% |
| DINO loose | 166 | 15 | 5/5 | 27.2% |
| DINO four crops | 172 | 13 | 5/5 | 33.1% |
| Florence guided | 20 | 20 | skipped | 99.2% |
| Florence per class | 100 | 20 | 5/5 | 98.5% |
| Florence phrase grounding | 212 | 20 | 5/5 | 88.6% |

Visual review found broad boxes on lips, fingers, text and background. A
caption describing a pale spot sometimes localized it, but also selected
reflections and normal teeth. Synthetic controls produced boxes on noise.
Coordinate conversion checks found no scaling or width/height swap in the
tested paths. Prompt scores and teacher agreement do not establish clinical
correctness.

Use [HI BOGI](HIBOGI_TEACHER_EVALUATION.md) for caries reference-box evaluation
and [school experiments](SCHOOL_TEACHER_EXPERIMENTS.md) for the later
ToothVLM, DINO and Qwen comparisons. The [pipeline](SCHOOL_TEACHER_PIPELINE.md)
keeps school proposals supplementary.

## Reproduce

Install the [ML extras](../../ml/README.md) and cache the pinned models first.
Use new output paths. These commands reproduce representative treatments.

```powershell
$py = 'ml/.venv/Scripts/python.exe'
$sample = @('--input', 'data/dataset.zip', '--source', 'school_oral',
  '--stratified', '--classes', 'caries', 'calculus', 'tooth_discoloration',
  'mouth_ulcer', 'normal', '--limit', '25', '--seed', '42', '--offline')
& $py scripts/annotate_images.py @sample --teacher grounding-dino --mode both --output data/annotations/study_dino_base
& $py scripts/annotate_images.py @sample --teacher grounding-dino --mode open --prompt-style per-class --output data/annotations/study_dino_per_class
& $py scripts/annotate_images.py @sample --teacher florence2 --mode both --record-raw --output data/annotations/study_florence_combined
& $py scripts/annotate_images.py @sample --teacher florence2 --mode open --prompt-style per-class --record-raw --output data/annotations/study_florence_per_class
```

Use `scripts/analyze_teacher_study.py` and `scripts/make_teacher_review.py`
for comparisons and local sheets. Raw outputs and image reviews stay under
`data/`. The original study records are available in Git history.
