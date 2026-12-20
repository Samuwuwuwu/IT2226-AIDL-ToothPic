# Label-guided DINO discoloration

> Historical archive. This document records a past experiment or audit.
> Its commands, counts and recommendations may be outdated. Use [Detection training](../../ml/DETECTION_TRAINING.md) and [school teacher experiments](../../ml/SCHOOL_TEACHER_EXPERIMENTS.md) for current guidance.
> Original file `docs/FULL_DINO_DISCOLORATION.md` at `a7516bc`.

Grounding DINO Base ran on all 1,058 images in the school tooth discoloration
folder. Each image received the known class prompt `tooth discoloration .`.
The folder label selected the query. It provides image-level ground truth and
does not specify which tooth or pixels are affected. DINO boxes remain
localization proposals.

## Results

ToothVLM uses its saved 0.40 proposals. DINO uses box and text thresholds of
0.20 during inference. The table applies score cutoffs and NMS at IoU 0.50.
Matches use one-to-one IoU 0.50 with ToothVLM discoloration boxes.

| DINO cutoff | Images with DINO boxes | DINO boxes | IoU matches | Median DINO box area |
| --- | ---: | ---: | ---: | ---: |
| 0.20 | 1,058 | 1,600 | 11 | 69.7% |
| 0.30 | 1,044 | 1,253 | 2 | 78.8% |
| 0.40 | 783 | 816 | 1 | 84.7% |

ToothVLM proposed discoloration on 392 images, with 1,733 boxes and median area
2.9%. DINO at 0.30 covered 1,723 of the 1,733 ToothVLM box centers. Broad boxes
can cover centers without locating the specific finding. Teacher agreement is
not clinical accuracy.

## Visual inspection

We inspected 160 cards across 20 sheets. The sample included 80 random cards,
40 DINO proposals without an IoU match and 40 ToothVLM proposals without an
IoU match. Cards can repeat images across groups. The overlays show up to four
boxes per model. The inspection was subjective and unblinded.

DINO often highlighted the entire dental arch, including teeth with different
appearances. Cards 35 and 71 include boxes over the face. Cards 27 and 157 show
ToothVLM highlighting a more specific tooth region. Some DINO boxes reached
visibly discolored teeth where ToothVLM had no displayed box, including card 15.
Many sources contain stretching, text or composites.

DINO returned boxes on 1,044 images at 0.30. The broad boxes make these
results unsuitable for automatic tooth-level labeling.
The school labels cannot verify box precision or recall.

## Artifacts

See [aggregate metrics](../../../ml/results/full_dino_discoloration_label_v1/metrics.json)
and [geometry](../../../ml/results/full_dino_discoloration_label_v1/geometry.json).
The [visual sheets](../../../data/annotations/full_dino_discoloration_label_v1/review_v2/index.html)
and raw predictions are local and gitignored.

~~~bat
ml\.venv\Scripts\python.exe scripts\run_full_dino_discoloration.py --device 0
ml\.venv\Scripts\python.exe scripts\run_full_dino_discoloration.py --resume --report
ml\.venv\Scripts\python.exe scripts\summarize_full_dino_discoloration.py --run data\annotations\full_dino_discoloration_label_v1 --full data\annotations\school_teacher_full_v1 --output ml\results\full_dino_discoloration_label_v1\geometry.json
~~~
