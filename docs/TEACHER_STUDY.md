# Local teacher study

See [Visual audit and failure investigation](TEACHER_VISUAL_AUDIT.md) for
isolated contact sheets, prompt probes, coordinate checks and caption grounding.

## Result

Both pinned teachers run on this machine. Neither produced consistently useful
lesion boxes in this visual review. DINO is the more practical starting point
for a human-reviewed proposal experiment. Florence's open-vocabulary output
often repeated the prompt and covered most of the image. These observations
do not establish clinical accuracy.

## Study design

- Source was the local `data/dataset.zip`. The archive has 4,375 images in six
  image-label folders and no supplied train, validation or test split.
- Seed 42 selected 25 images, five each from caries, calculus, tooth
  discoloration, mouth ulcer and normal. Hypodontia was excluded because this
  pipeline does not define a lesion box prompt for it.
- The same images were used for every run. Class-guided mode skipped the five
  normal images. Open mode did not use the image label to choose prompts.
- The local RTX 3060 12 GB ran the pinned checkpoints in float32 on CUDA.
  Checkpoint revisions and settings are recorded in the annotation metadata or
  run summary.
- The source labels are single image-level labels. No verified boxes, exhaustive
  negative labels or patient grouping were available for this study. The sample
  was visually inspected by the coding agent and has no clinical review.

## Measurements

The label-hit column counts images with at least one proposal of the original
label among the 20 non-normal images. Location is ignored. Guided prompts use
that label, and per-class prompts can emit every class. These numbers cannot
measure detection accuracy. The normal column counts images with any mapped
proposal among the five normal-labelled images. Guided mode skips them.
The area column is the median proposal area as a percentage of the image.

| Run | Boxes | Label hits | Normal with boxes | Median area | Time |
| --- | ---: | ---: | ---: | ---: | ---: |
| DINO guided | 42 | 15/20 | skipped | 71.2% | 11.7 s |
| DINO open, combined | 68 | 11/20 | 3/5 | 39.8% | 14.6 s |
| DINO open, per class | 202 | 15/20 | 5/5 | 73.0% | 54.7 s |
| DINO open, strict | 23 | 6/20 | 1/5 | 92.0% | 14.9 s |
| DINO open, loose | 166 | 15/20 | 5/5 | 27.2% | 14.6 s |
| DINO full image with NMS | 58 | 11/20 | 3/5 | 34.2% | 14.9 s |
| DINO four crops with NMS | 172 | 13/20 | 5/5 | 33.1% | 56.5 s |
| Florence guided | 20 | 20/20 | skipped | 99.2% | 12.9 s |
| Florence open, combined | 0 | 0/20 | 0/5 | n/a | 24.6 s |
| Florence open, per class | 100 | 20/20 | 5/5 | 98.5% | 64.8 s |
| Florence phrase grounding, per class | 212 | 20/20 | 5/5 | 88.6% | 69.1 s |

Times cover the annotation loop and exclude model loading. Crop times also
include crop handling and NMS. Peak allocated GPU memory was about 2.2 GiB for
DINO and 3.5 GiB for Florence. Florence generated no per-box confidence score.
DINO strict used box/text thresholds 0.35/0.20, loose used 0.15/0.15, and the
other DINO runs used 0.25/0.20. NMS suppressed same-class boxes at IoU 0.5.
The four crops each covered about 70% of the width and height, anchored at
the corners. Their maximum area was limited by construction, so area changes
alone do not demonstrate improved localization.

As a separate image-label proxy, the highest-scoring mapped DINO box matched
the single image label on 5/20 open combined, 4/20 per-class, 4/20 strict, 5/20
loose, 5/20 full-NMS and 5/20 crop-NMS images. A missing scored proposal counted
as a miss. Strict mode abstained on four images. Crop-NMS selected caries on all
20 images. This proxy discards location and uses uncalibrated scores. Florence
has no per-box scores for an equivalent calculation.

Florence combined open mode returned one raw box on each image. All 25 phrases
repeated the combined query and failed explicit class mapping. The raw boxes
covered a median 99.4% of the image. Per-class open mode mapped one box for each
of the four classes on every image. Phrase grounding mapped 212 of 214 raw
boxes. These results explain the high label-hit counts and the normal-image
proposals.

## Visual findings

All 25 source images were inspected with DINO open and Florence guided overlays.
The comparison sheets and source index are under
`data/annotations/review_florence_combined/`. The numbered examples below use
that index.

- On #7, Florence guided enclosed a conspicuous tooth region. DINO produced
  one similarly localized region among several broad or differently labelled
  boxes. A reviewer still needs to verify the finding and its boundaries.
- On #11 and #12, a small pale spot was visible. Guided Florence covered most
  of the image, and the DINO open boxes included unrelated regions. A crop
  proposal on #12 was closer to the spot, alongside several extra boxes.
- On #19, DINO labelled the finger as an ulcer on a normal-labelled image.
  The label alone cannot establish whether the image is clinically normal.
- #2 and #5 are visually similar. A rotation-aware dHash check flagged them
  as a candidate near-duplicate. Review them before splitting data.
- Some images contain embedded text, watermarks, blur or distortion. These
  artifacts can affect review and may introduce shortcuts in later training.

The DINO crop sheets are under `data/annotations/review_dino_crops/`.
The Florence prompt comparisons are under
`data/annotations/review_florence_variants/`. Cropping sometimes gave a smaller
box near a visible feature, while increasing the number of proposals and time.
The tested crop setting did not establish better accuracy.

## Sanity checks and agreement

On three synthetic non-dental controls, DINO open proposed boxes on noise and
shapes, and none on white. Florence per-class proposed boxes on all three.
These controls reveal sensitivity to prompts and image content. They do not
estimate false-positive rates on clinical images.

At same-class IoU 0.5, DINO open and Florence per-class matched 24 boxes across
25 images. There were 44 DINO-only and 76 Florence-only boxes. In 21 of the 24
matches, both boxes covered at least half the image. DINO open and Florence
phrase grounding matched 30 boxes, with 38 DINO-only and 182 Florence-only.
Agreement can reflect broad boxes and cannot establish correctness.

## Next steps

1. Start with a diverse review set of 50-100 images, including normal images
   and hard negatives. Check near duplicates and obtain patient or source
   grouping where available before assigning splits.
2. Have a qualified reviewer independently mark all visible target findings
   and confirm negative images. Record uncertain or unreviewable cases.
3. Compare DINO open and a small set of prompt and threshold variants against
   completed references using one-to-one same-class IoU matching at 0.5 and
   0.75. Report per-class precision and recall with sample counts. Keep a
   separate held-out test set for the final choice.
4. Use Florence only as an additional proposal source if reviewed results show
   useful extra findings. Keep teacher outputs out of training until reviewed.
   Obtain any external COCO references separately and verify their class and
   split definitions before use.

## Reproduce locally

Install the ML extras and cache the pinned checkpoints as described in
`ml/README.md`. The commands below use the local archive and offline checkpoints.
Use new output directories for each rerun.

~~~powershell
$python = 'ml/.venv/Scripts/python.exe'
$sample = @('--input', 'data/dataset.zip', '--source', 'school_oral',
    '--stratified', '--classes', 'caries', 'calculus', 'tooth_discoloration',
    'mouth_ulcer', 'normal', '--limit', '25', '--seed', '42', '--offline')
& $python scripts/annotate_images.py @sample --teacher grounding-dino --mode both --output data/annotations/study_dino_base
& $python scripts/annotate_images.py @sample --teacher grounding-dino --mode open --prompt-style per-class --output data/annotations/study_dino_per_class
& $python scripts/annotate_images.py @sample --teacher grounding-dino --mode open --box-threshold 0.35 --text-threshold 0.20 --output data/annotations/study_dino_strict
& $python scripts/annotate_images.py @sample --teacher grounding-dino --mode open --box-threshold 0.15 --text-threshold 0.15 --output data/annotations/study_dino_loose
& $python scripts/annotate_images.py @sample --teacher florence2 --mode both --record-raw --output data/annotations/study_florence_combined
& $python scripts/annotate_images.py @sample --teacher florence2 --mode open --prompt-style per-class --record-raw --output data/annotations/study_florence_per_class
& $python scripts/annotate_images.py @sample --teacher florence2 --mode open --prompt-style per-class --florence-task '<CAPTION_TO_PHRASE_GROUNDING>' --record-raw --output data/annotations/study_florence_phrase
& $python scripts/experiment_dino_crops.py --input data/dataset.zip --output data/annotations/study_dino_crops
~~~

Create comparison sheets with `scripts/make_teacher_review.py` and summarize
matching runs with `scripts/analyze_teacher_study.py`. Both accept repeated
`--run NAME=PATH_TO_ANNOTATIONS_JSON`. Review sheets also accept repeated
`--raw-run NAME=PATH_TO_RAW_JSON`. Run each script with `--help` for options.
Use `scripts/compare_teacher_annotations.py` for agreement or add `--reference`
only when the other file contains completed human-reviewed references.

Generate the synthetic controls with `scripts/make_teacher_controls.py`, then
run `scripts/annotate_images.py` in open mode on that directory. Use combined
prompts for DINO and per-class prompts for Florence. The generated images,
annotations, metrics and sheets remain local under the gitignored `data/`.
