# DINO missing-tooth probe

> Historical archive. This document records a past experiment or audit.
> Its commands, counts and recommendations may be outdated. Use [Detection training](../../ml/DETECTION_TRAINING.md) and [school teacher experiments](../../ml/SCHOOL_TEACHER_EXPERIMENTS.md) for current guidance.
> Original file `docs/DINO_MISSING_TEETH_PROBE.md` at `a7516bc`.

We sampled 30 hypodontia-labelled and 30 normal-labelled school photos with
seed 42. Grounding DINO Base ran `missing tooth .` and `gap between teeth .`.
Both prompts used a 0.20 box and text threshold during inference.

| Prompt | Score | Hypodontia images with boxes | Normal images with boxes |
| --- | ---: | ---: | ---: |
| Missing tooth | 0.20 | 30/30 | 30/30 |
| Missing tooth | 0.30 | 30/30 | 30/30 |
| Missing tooth | 0.40 | 17/30 | 16/30 |
| Gap between teeth | 0.20 | 30/30 | 30/30 |
| Gap between teeth | 0.30 | 24/30 | 24/30 |
| Gap between teeth | 0.40 | 9/30 | 10/30 |

We inspected all 60 cards in the local review sheets. DINO frequently boxed
the whole mouth, tongue or existing teeth. The normal controls had similar
outputs. The school labels do not identify missing tooth positions or the
cause of a gap.

These results do not support using the proposed boxes as hypodontia labels.
When the annotated dataset arrives, check its imaging modality and tooth
position labels. Evaluate against those references before using a detector.

The [review sheets](../../../data/annotations/dino_missing_teeth_probe_v1/review/index.html)
and raw predictions remain local. Reproduce with

~~~bat
ml\.venv\Scripts\python.exe scripts\probe_dino_missing_teeth.py --device 0
ml\.venv\Scripts\python.exe scripts\probe_dino_missing_teeth.py --resume --report --device 0
~~~
