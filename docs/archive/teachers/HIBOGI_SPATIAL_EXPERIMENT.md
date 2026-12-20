# HI Bogi anatomy-first crop experiment

> Historical archive. This document records a past experiment or audit.
> Its commands, counts and recommendations may be outdated. Use [Detection training](../../ml/DETECTION_TRAINING.md) and [school teacher experiments](../../ml/SCHOOL_TEACHER_EXPERIMENTS.md) for current guidance.
> Original file `docs/HIBOGI_SPATIAL_EXPERIMENT.md` at `a7516bc`.

This experiment asks whether locating the mouth or teeth first helps DINO and
Florence identify caries in an enlarged crop. It uses the same 465 images and
fixed 120-image pilot as the [teacher evaluation](../../ml/HIBOGI_TEACHER_EVALUATION.md).
Reference boxes are used only for evaluation and visual review.

## Treatments

- `visual` and `caries` are the original full-image baselines. Their queries are
  `a dark or brown area on a tooth` and `dental caries`.
- `mouth` and `tooth` crops are selected by each VLM using `open mouth` and
  `tooth` queries. DINO uses a score floor of 0.25. Florence uses a 0.10 floor
  on its uncalibrated location-token proxy. Apply NMS at IoU 0.5, retain up to
  one mouth or eight tooth proposals, and pad each side by 20%. A tooth proposal
  can cover multiple teeth or a wider oral region.
- Each second-pass model runs both the visual and direct queries on the same
  crops. Both proposers are compared on the pilot. No crop means no detections.
  Boxes are translated back to source pixels, then merged with NMS.
- `tiles` uses four overlapping tiles, each 60% of the image width and height.
  Both queries are tested without a first-pass detector.
- `halves` splits the DINO mouth crop along its long axis into two overlapping
  60% crops. This tests extra zoom within the detected oral region.
- `spot`, `hole` and `chalk` test full-image visual queries on the pilot.

For each anatomy type, the shared proposer is selected by mean pilot AP50:95
across both second-pass models and both queries. Ties favor DINO. The selected
proposer is then available for the remaining 345 images. DINO completed that
check and Florence was stopped after the pilot. The preferred
full-image visual prompt is selected separately per model using pilot AP50:95,
then AP50, with a fixed tie order of `visual`, `spot`, `hole`, `chalk`.
The query for `halves` is selected by mean pilot AP50:95 across both models.
Ties favor the visual query. Full-image tiles are exploratory pilot comparisons.

## Results

Both teachers completed the 120-image pilot. DINO completed the remaining
345 images. Florence crop inference on the remainder was skipped. Its full-image
baseline comes from the earlier evaluation.

On the remainder, DINO's query-assigned visual proposals gave the following
percentages. AP uses NMS at IoU 0.5. Precision, recall and F1 use thresholds
selected on the pilot and one-to-one matching at IoU 0.5.

| DINO treatment | AP50 | AP50:95 | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full image | 13.76 | 3.99 | 19.65 | 29.12 | 23.46 |
| Mouth crop | 12.98 | 3.85 | 19.95 | 28.16 | 23.36 |
| Tooth crops | 11.18 | 3.40 | 17.43 | 28.51 | 21.63 |
| Mouth halves | 11.26 | 2.97 | 15.64 | 23.10 | 18.66 |

The full image had the highest AP. Mouth crops were close at the tuned operating
point. Direct `dental caries` prompts remained weak, with DINO AP50 of 0.58% on
the full image and 0.70% on mouth crops. Strict caries phrase matching gave zero
AP50 for the visual-query variants. Query-assigned overlap does not establish
that the model recognized caries.

On the pilot, full-image visual AP50:95 was 3.35% for DINO and 0.89% for
Florence. DINO mouth crops gave 3.26% for DINO and 0.51% for Florence.
Florence-proposed mouth crops gave 0.82% for Florence. Florence crop performance
on the remainder is unmeasured.

The [metrics](../../../data/annotations/hibogi_anatomy_v2/metrics.json) include
AP75, average recall, strict metrics, grade-specific recall, counts and coverage.
The local [DINO review](../../../data/annotations/hibogi_anatomy_v2/review/dino/index.html)
and [Florence pilot review](../../../data/annotations/hibogi_anatomy_v2/review/florence/index.html)
show reference boxes, anatomy crops and second-pass predictions. DINO finds a
close proposal on image #168 but misses several other boxes. It still proposes
boxes on D0-only image #420. Review images remain local.

Keep the full-image visual prompt as the comparison baseline. The results do
not support automatic caries annotation. A supervised detector and an independent
patient holdout remain useful next steps.

## Evaluation

All treatments use class-agnostic NMS at IoU 0.5 and at most 100 boxes per image.
Query-assigned metrics treat each box as a caries proposal. Strict metrics match
only caries aliases in `ml/configs/labels.yaml`. Visual phrases do not establish
a diagnosis. Florence uses the uncalibrated location-token likelihood proxy from
the earlier study. COCO AP50:95, AP50, AP75 and average recall use `pycocotools`.
Fixed-point precision, recall, F1, counts, IoU and grade-specific recall use
one-to-one matching.

An F1 threshold is chosen on the pilot in increments of 0.05, then held fixed on
the remainder. Crop coverage measures the fraction of reference boxes with at
least 80% of their area visible in one crop. This geometric measure does not
establish detector recall. All source splits were previously explored and
patient IDs are unavailable. The remainder is a development check and may share
patients with the pilot. It is not independent clinical validation.

## Reproduce

Install the ML teacher and evaluation extras and prepare `benchmark_v1` as
described in [the earlier evaluation](../../ml/HIBOGI_TEACHER_EVALUATION.md). The original
`dino.jsonl` and `florence.jsonl` baseline runs must be present. Use a new output
directory for a fresh run.

~~~powershell
$py = 'ml/.venv/Scripts/python.exe'
$b = 'data/external/hibogi/benchmark_v1'
$base = 'data/annotations/hibogi_benchmark_v1'
$out = 'data/annotations/hibogi_anatomy_v2'
foreach ($teacher in 'dino', 'florence') {
  & $py scripts/make_hibogi_regions.py --benchmark $b --teacher $teacher --output "$out/${teacher}_regions.jsonl"
}
$regions = @('--dino-regions', "$out/dino_regions.jsonl", '--florence-regions', "$out/florence_regions.jsonl")
& $py scripts/run_hibogi_spatial.py --benchmark $b @regions --teacher dino --scope pilot --output "$out/dino_pilot.jsonl"
& $py scripts/run_hibogi_spatial.py --benchmark $b @regions --teacher florence --scope pilot --batch-size 4 --group-queries --output "$out/florence_pilot.jsonl"
& $py scripts/evaluate_hibogi_spatial.py --benchmark $b --baseline $base @regions --pilot "dino=$out/dino_pilot.jsonl" --pilot "florence=$out/florence_pilot.jsonl" --output "$out/pilot_metrics.json"
~~~

Use the selected proposer for each anatomy part in `--scope remainder` runs.
Include both corresponding queries, the selected `halves` query, and any
selected new full-image prompt. Supply completed results to the evaluator with
`--remainder teacher=PATH`. Florence remainder inference was skipped in this run.
Add `--resume` to interrupted
runs with matching metadata. `scripts/make_hibogi_spatial_review.py` creates
local contact sheets showing crops and second-pass boxes. Generated images and
reports remain in the gitignored data folder.

`--group-queries` batches crops with the same prompt across treatments. It can
change small floating-point details. If a batch runs out of GPU memory, the runner
retries it in smaller batches. Timing is apportioned across grouped crops.
