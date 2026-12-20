# Grounding DINO and ToothVLM school comparison

> Historical archive. This document records a past experiment or audit.
> Its commands, counts and recommendations may be outdated. Use [Detection training](../../ml/DETECTION_TRAINING.md) and [school teacher experiments](../../ml/SCHOOL_TEACHER_EXPERIMENTS.md) for current guidance.
> Original file `docs/SCHOOL_DINO_COMPARISON.md` at `a7516bc`.

We sampled 100 images per source class with seed 42, for 600 images total.
The six classes include normal and hypodontia as controls. Grounding DINO Base
ran four direct disease prompts and four visual prompts independently on every
image. The saved full-run ToothVLM outputs were joined by image ID. DINO boxes
were assigned the query class for comparison. This assignment remains unverified.

## Results at DINO 0.30 and ToothVLM 0.40

The source-label hits count images with a proposal of the folder's class out
of 100. They ignore location. Matched boxes use same-class one-to-one IoU 0.50
after classwise NMS at 0.50. Scores are uncalibrated and differ between models.

| Class | DINO visual source hits | ToothVLM source hits | DINO boxes | ToothVLM boxes | Matched boxes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Caries | 96 | 87 | 846 | 358 | 44 |
| Calculus | 93 | 93 | 896 | 1,104 | 81 |
| Mouth ulcer | 88 | 83 | 573 | 130 | 14 |
| Tooth discoloration | 92 | 37 | 791 | 167 | 18 |

Direct prompts produced very broad boxes. Visual prompts improved size for
some classes, particularly caries and discoloration.

| Class | Median DINO visual box area | Median ToothVLM box area | DINO visual hits on normal images | DINO visual hits on hypodontia images |
| --- | ---: | ---: | ---: | ---: |
| Caries | 22.1% | 1.8% | 89/100 | 97/100 |
| Calculus | 16.9% | 2.4% | 85/100 | 92/100 |
| Mouth ulcer | 73.6% | 0.9% | 90/100 | 95/100 |
| Tooth discoloration | 20.0% | 3.0% | 85/100 | 90/100 |

Area is the fraction of the source image. Folder labels do not establish
negative findings. The high control-image proposal rates show that query hits
alone cannot establish useful class discrimination. Direct prompts had proposals
on all 100 normal and all 100 hypodontia images for each class at 0.30.

## Visual inspection

We inspected 112 cards across 14 sheets. The sample included 12 random images
per source class and 10 DINO visual disagreement cases per finding class.
The disagreement cases lacked a same-class IoU 0.50 match. Cards show the
source, ToothVLM and DINO visual boxes. Up to four boxes are displayed.
The inspection was subjective and unblinded.

- Discoloration gained many query hits, but DINO often enclosed multiple teeth
  or the whole oral region. Cards 65, 70 and 105 illustrate broad highlights.
- Calculus boxes often covered clean-looking teeth, tongue or most of the mouth.
  Cards 51, 53 and 86 illustrate weak localization.
- Caries visual prompts sometimes reached a dark tooth region. On card 21,
  ToothVLM localized the dark area more tightly. Cards 74 and 77 show
  broad or ambiguous DINO proposals on control images.
- Mouth ulcer prompts often covered most of the mouth. Cards 38, 45 and 104
  show the difference between a small visible feature and a broad highlight.

These observations do not establish diagnoses. The school archive lacks
reference boxes. Teacher agreement, center coverage and folder agreement cannot
measure precision, recall or mAP against clinical truth.

## Recommendation

Do not automatically add query-assigned DINO boxes as disease pseudo-labels.
The apparent discoloration gain comes with many broad proposals and control
hits. DINO may help propose regions for further assessment, but class identity
and localization need independent validation. Evaluate on independently
annotated sites with both IoU and center coverage, and report box area and
false positives. HI Bogi can test caries only.

## Artifacts and reproduction

Aggregate [metrics](../../../ml/results/school_dino_comparison_v2/metrics.json) and
[geometry](../../../ml/results/school_dino_comparison_v2/geometry.json) are shareable.
Raw outputs and the [review sheets](../../../data/annotations/school_dino_comparison_v2/review_v2/index.html)
remain local under `data/`. The metrics also include 0.20 and 0.40 DINO thresholds.

~~~bat
ml\.venv\Scripts\python.exe scripts\compare_school_dino.py --per-class 100 --device 0
ml\.venv\Scripts\python.exe scripts\compare_school_dino.py --per-class 100 --device 0 --resume --report
ml\.venv\Scripts\python.exe scripts\summarize_school_dino_geometry.py --run data\annotations\school_dino_comparison_v2 --full data\annotations\school_teacher_full_v1 --output ml\results\school_dino_comparison_v2\geometry.json
~~~

Use a fresh `--output` directory for a new inference run. The model cache and
full ToothVLM run must already exist. The pinned DINO revision and prompts are
recorded in the local run configuration.
