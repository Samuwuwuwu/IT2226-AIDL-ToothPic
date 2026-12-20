# Dental detector study on HI Bogi

> Historical archive. This document records a past experiment or audit.
> Its commands, counts and recommendations may be outdated. Use [Detection training](../../ml/DETECTION_TRAINING.md) and [school teacher experiments](../../ml/SCHOOL_TEACHER_EXPERIMENTS.md) for current guidance.
> Original file `docs/HIBOGI_DENTAL_TEACHERS.md` at `a7516bc`.

This local study compares two supervised dental detectors on the same
[HI Bogi benchmark](../../ml/HIBOGI_TEACHER_EVALUATION.md). It covers caries boxes only.
The school dataset and its splits remain unchanged. Checkpoints, predictions,
source samples and contact sheets stay in gitignored directories.

## Models and provenance

- [Dental YOLO11m](https://github.com/Eeman1113/dental_study/tree/f02596a0227b9eaf767b955cd67196236111a3d5)
  uses `best.pt`, trained on occlusal views from the
  [Aga Khan University dataset](https://zenodo.org/records/14827784). The source
  labels `d` and `D` mean primary and permanent tooth decay. Both map to caries
  for this comparison. The checkpoint uses Ultralytics AGPL-3.0 terms.
  SHA-256 `7d5f7dcf616f1febbbb28f2552f9d8a2c3e31e90b3c5b03bf26114502dea621d`.
- [DINOv3 ToothVLM](https://huggingface.co/Kellection/dinoV3-ToothVLM-Sonata/tree/49b766587705dd9da1a7490a3c9c07408f0188f0)
  uses `weights/detection/best_map.pth`, trained on the Sonata dataset. Its card
  lists caries, calculus, mouth ulcer and tooth discoloration. The card lists
  CC BY-NC 4.0 and the separate DINOv3 license. SHA-256
  `3ec5ed771c645a1c8f459d9d16d5a61e941607a804614d301e0ef11cf7bb19da`.
- ToothVLM was loaded with the matching architecture from the
  [Sonata source branch](https://github.com/A1C1NY/dinoV3_ToothVLM/tree/619d30ba09bc6e3dfbf215c0e9ec2f515d62e02b)
  and [Meta DINOv3](https://github.com/facebookresearch/dinov3/tree/6876159a11b4df116f30f667f8c9888617df0751).
  All state-dict keys matched. The model card references a training script that
  was absent from that branch. The study uses the branch's feature indices
  `(5, 8, 11)` and centered letterboxing with padding 114. The card's 1024 input
  size and the branch's 768 setting were both tested. Exact training-time
  preprocessing and feature indices could not be independently confirmed.

## Protocol

The benchmark has 465 images and 1,434 D1-D6 reference boxes. D0 boxes are
excluded. The severe-heavy cohort and the mild and D0 controls follow the
existing benchmark protocol. The fixed 120-image pilot selects thresholds by
F1 at IoU 0.5. The remaining 345 images contain 1,147 reference boxes and use
those thresholds unchanged. Full-set AP uses the ranked detections down to
0.001 and at most 100 predictions per image. Reported P, R and F1 use one-to-one
matching on the remainder. Image-level splits may share patients.

YOLO used its checkpoint's 1280 input size. ToothVLM used 1024. The RTX 3060
runs used PyTorch 2.6.0 CUDA 12.4 and Ultralytics 8.4.245. Median per-image times
include preprocessing, inference, postprocessing and GPU synchronization. They
are local observations and include the first image's warmup in the sample.
Peak PyTorch allocated memory was 0.48 GiB for YOLO and 0.67 GiB for ToothVLM.
These values exclude other GPU and driver allocations.

## Results

Values are percentages. AP uses all 465 images. P, R and F1 use the 345-image
remainder at the pilot-selected thresholds.

| Model | AP50 | AP50:95 | AP75 | Threshold | P | R | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dental YOLO11m | 0.89 | 0.21 | 0.03 | 0.10 | 6.96 | 3.49 | 4.65 |
| DINOv3 ToothVLM | 10.76 | 3.49 | 1.73 | 0.40 | 38.64 | 17.79 | 24.36 |

YOLO had 40 TP, 535 FP and 1,107 FN. ToothVLM had 204 TP, 324 FP and 943 FN.
Median times were 0.058 and 0.369 seconds per image, respectively.

The [contact sheets](../../../data/annotations/dental_teacher_hibogi_v1/review_v2/index.html)
include seeded cases and high-error cases. On #357 and #438, YOLO places boxes
on the face or background. On #150, ToothVLM covers a whole tooth containing
two smaller reference boxes. On #69, one ToothVLM box closely matches the
reference. The per-reference overlap diagnostic found 277 references covered by
a caries prediction at least twice their area and covering at least 80% of them. Another
612 references had no caries prediction with IoU at least 0.1. These categories
allow a prediction to cover more than one reference and are not recall counts.

A separate 16-image sanity sample from the YOLO author's held-out occlusal
split had 32 boxes and AP50 of 90.87%. The local
[sample record](../../../data/annotations/dental_teacher_hibogi_v1/yolo_source_sanity/source_paths.json)
and [metrics](../../../data/annotations/dental_teacher_hibogi_v1/yolo_source_sanity/metrics.json)
identify the sampled files. This checks the loading and scoring path on a small
sample from the source domain. Differences in framing and annotation policy
are plausible contributors to the drop on HI Bogi.

Only caries has reference boxes here. ToothVLM predictions for the other three
classes cannot be scored for precision or recall with this benchmark. Unknown
training overlap, image-level splitting and the severe-heavy selection limit
generalization. Neither model is ready for automatic annotation. Review boxes
manually and use independent patient-level data before drawing clinical claims.

The earlier [DINO visual-query experiment](HIBOGI_SPATIAL_EXPERIMENT.md) reached
13.76% AP50 on the remainder using query-assigned proposals and NMS. That policy
assigns caries to generic visual proposals and does not establish disease
recognition. ToothVLM's strict caries AP50 on the same remainder was 10.68%.

## Reference-site coverage

The strict box metric penalizes a whole-tooth prediction when the reference
marks a smaller site. To measure whether the highlight reaches the annotated
site, the coverage review checks whether its center is inside any prediction.
Coverage recall is the fraction of reference sites reached. Hit precision is
the fraction of predictions reaching at least one positive site. One highlight
can cover multiple sites and several highlights can reach the same site.
The report also includes one-to-one matching, which limits each highlight and
reference to one match, and intersection over reference area (IoG) at 25%,
50% and 75%. IoG measures how much of the reference is covered and does not
penalize extra predicted area.

The following results use the same 345-image remainder and the previous
thresholds. Percentages are rounded.

| Model | Score | Center hit precision | Center coverage recall | IoG50 recall | One-to-one center P / R / F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dental YOLO11m | 0.10 | 45.9 | 26.4 | 25.5 | 42.1 / 21.1 / 28.1 |
| DINOv3 ToothVLM | 0.40 | 88.8 | 44.8 | 44.6 | 84.5 / 38.9 / 53.3 |

ToothVLM reached 514 of 1,147 positive sites and missed 633. Of 528 highlights,
469 reached a positive site. It covered the center of 1 of 152 annotated D0
sites and made predictions on 2 of 30 D0-only images. D0 site annotations are
incomplete, so these counts cannot establish tooth-level specificity. The source
does not provide tooth identities for matching. A highlight can also cover
healthy and affected areas together. A whole-image baseline reaches every
positive site, illustrating why coverage alone is insufficient.

ToothVLM center coverage increased from 4.0% for D1 and 14.9% for D2 to
44.2% for D5 and 66.5% for D6. Early-stage reference sites remain difficult
to find at this threshold.

An exploratory pilot sweep for center-coverage F1 selected 0.001 for ToothVLM,
the lowest tested threshold. On the remainder this reached 61.6% of sites with
80.5% hit precision across 1,597 highlights. Predictions appeared on 10 of 30
D0-only images. The higher recall comes with more review work and more false
alarms on those images. The sweep uses the harmonic mean of hit precision and
coverage recall, which can favor broad highlights. Thresholds need independent
validation before use.

The [coverage metrics](../../../data/annotations/dental_teacher_hibogi_v1/coverage_v3/metrics.json)
and [visual review](../../../data/annotations/dental_teacher_hibogi_v1/coverage_v3/review/index.html)
include seeded samples, coverage gains, misses and D0 examples. Green highlights
reach a positive center, orange highlights reach both positive and D0 centers,
red highlights reach D0 only, and gray highlights reach no annotated center.

Re-score the saved predictions without running either model again.

~~~powershell
$py = 'ml/.venv/Scripts/python.exe'
$out = 'data/annotations/dental_teacher_hibogi_v1'
& $py scripts/evaluate_hibogi_coverage.py --run "yolo=$out/yolo.jsonl" --run "toothvlm=$out/toothvlm.jsonl" --output "$out/coverage_v3" --review
~~~

Choose a new output directory if it already exists. The source ZIP and benchmark
must match the pinned provenance described in the HI Bogi evaluation guide.

## Crop and size pilot

The fixed 120-image pilot also tested DINO-proposed mouth crops, two overlapping
halves of each mouth crop and four overlapping image tiles. The source-space
boxes were merged with class-wise NMS at IoU 0.5 for multi-crop treatments.
The table shows pilot AP50 in percent.

| Model | Full image | Mouth | Mouth halves | Tiles |
| --- | ---: | ---: | ---: | ---: |
| YOLO11m | 0.81 | 1.27 | 2.00 | 1.34 |
| ToothVLM | 11.37 | 11.65 | 9.24 | 9.12 |

Mouth crops covered at least 80% of 278 of 287 pilot reference boxes. Mouth
halves covered 274 and tiles covered 279. The extra views gave no consistent
improvement. These crop results are exploratory and have no remainder check.
The [crop contact sheets](../../../data/annotations/dental_teacher_hibogi_v1/crop_review/index.html)
show seeded cases and the largest mouth-crop gains and losses.

On the same pilot, YOLO at 640 reached 0.31% AP50 and ToothVLM at 768 reached
8.22%. The full-image 1280 and 1024 settings above gave 0.81% and 11.37%.
The [pilot metrics](../../../data/annotations/dental_teacher_hibogi_v1/pilot_metrics_extended.json)
include AP50:95, fixed-point metrics and runtime for every treatment.

## Reproduce

Prepare the benchmark as described in [HI Bogi evaluation](../../ml/HIBOGI_TEACHER_EVALUATION.md).
Use the existing ML CUDA environment with `pycocotools` and install
`ultralytics==8.4.245` there. Place the two checkpoints under
`ml/artifacts/teacher_checkpoints/` as `dental_yolo11m.pt` and
`toothvlm_dinov3.pth`. Download them from the pinned links above and verify the
SHA-256 hashes. Clone the two source repositories into `ml/artifacts/` as
`toothvlm_source` and `dinov3_source`, then check out the commits above.

~~~powershell
$py = 'ml/.venv/Scripts/python.exe'
$out = 'data/annotations/dental_teacher_hibogi_v1'
& $py scripts/run_dental_teachers_hibogi.py predict --model yolo --output "$out/yolo.jsonl"
& $py scripts/run_dental_teachers_hibogi.py predict --model toothvlm --output "$out/toothvlm.jsonl"
& $py scripts/run_dental_teachers_hibogi.py report --run "yolo=$out/yolo.jsonl" --run "toothvlm=$out/toothvlm.jsonl" --output "$out/review_v2"
~~~

Use new output paths for a fresh run. `--resume` resumes a matching prediction
file. The `pilot-report` command compares fixed-pilot runs, and `source-sanity`
scores paired `sample_*.jpg` and `.txt` files from the source test split.

For crop experiments, prepare `dino_regions.jsonl` as described in the
[anatomy-first study](HIBOGI_SPATIAL_EXPERIMENT.md). For example

~~~powershell
& $py scripts/run_dental_teachers_hibogi.py predict --model toothvlm --pilot-only --crop mouth --output "$out/toothvlm_mouth_pilot.jsonl"
& $py scripts/run_dental_teachers_hibogi.py pilot-report --run "full=$out/toothvlm.jsonl" --run "mouth=$out/toothvlm_mouth_pilot.jsonl" --output "$out/pilot_comparison.json"
~~~

The same commands support `--model yolo`, `--crop halves`, `--crop tiles` and
`--size` for a fixed input size. Tiles do not require the DINO region file.
