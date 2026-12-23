# Dental quality experiments

## Scope

The goal is better seven-class detection and image-level identification. The
official [dataset](../data/DENTAL_CANONICAL.md), split and Scan checkpoint remain
unchanged during the experiments. Validation is fixed. The test set is not used
for selection. Historical runs remain available.

The [source audit](../../ml/results/dental_source_quality_v1/) found that 3,826
training calculus targets map from `calculustooth stain`. Of these, 3,444 have
no other recorded source mapping to calculus in their merged or related
evidence. The remaining 382 have other evidence, which can itself be ambiguous.
The source and image content differ, so source agreement alone cannot establish
which labels are correct.

## Media screening check

**Suspected** Existing screening may have missed renders and distorted images.
Validation contact sheets show examples of both. We checked coverage of the
existing `dental_qwen_families_v1` predictions against the frozen photo IDs.

**Changed** Nothing in the dataset. We counted training photos with a Qwen
`unusable` status or `illustration`, `render` or `no_oral_region` issue, then
viewed all flagged training photos in two local contact sheets.

**Happened and seen** Qwen covers 361 of 8,889 training photos and 50 of 1,059
validation photos. It flagged 29 training photos and one validation photo.
Several flagged photos visibly show real teeth, including examples 7, 13, 14,
17 and 21. The local sheets and IDs are in
`ml/runs/detection/quality_pilot_media_review/`.

**Conclusion** This output is too incomplete and inconsistent to use as an
automatic rejection rule. Keep the existing mechanical policy and do not
launch a full Qwen screen on this evidence.

## Matched calculus supervision pilot

**Suspected** The combined calculus/stain label may teach the detector an
inconsistent class boundary. The pilot tests whether withholding targets with
no other recorded calculus mapping improves validation performance.

**Changed** Both arms fine-tune the same selected standard checkpoint on the
same 4,167 training photos, selected deterministically by family, source and
class. Both exclude the 868 photos that would have no targets after withholding
unsupported proxies. The standard arm retains all labels on the selected photos.
The quality arm withholds 613 proxy-only calculus targets and masks calculus
negative loss on affected photos. Other classes and supported calculus targets
remain active. There is no relabeling to discoloration. Validation uses all
1,059 original frozen photos and their unchanged labels.

Both arms use seed 42, 8 epochs, batch 16, 640px, AdamW with initial learning
rate 0.0005, the same augmentation, and the same initial weights. Each run's
`experiment.json` and `pilot_population.json` record the settings and sample.
The [archived pilot code](../archive/data/dental_quality_pilots.patch) contains
the training views. No official export or split was rewritten.

**Measurement** Compare validation mAP50-95 first, then class AP50-95, AP50 and
image recall at 0.25. Inspect epoch curves and source-level results if the
arms disagree. Compare both arms with the saved standard checkpoint. The
shared eligible subset isolates the mask on retained photos. It does not test
the effect of excluding the 868 photos against full-data training.

**What happened** The standard pilot reached 0.148 best validation mAP50-95
at epoch 7. The masked pilot reached 0.146 at epoch 1. The original full-data
checkpoint reached 0.150. Each pilot kept its epoch metrics and population in
`ml/runs/detection/quality_pilot_standard_s42/` and
`ml/runs/detection/quality_pilot_masked_s42/`.

**What we see** Masking lowered calculus AP50-95 from about 0.066 to 0.051
while some other classes improved. Withholding these targets did not clean up
the class enough to offset the lost supervision.

**Conclusion** Keep the original labels and standard loss. The archived code
can reproduce the mask. This comparison covers the shared eligible
subset and does not establish the effect of dropping the 868 photos.

## Resolution pilot

**Suspected** Downsampling to 640px loses information for small caries lesions.
At the current letterbox scale, 3,233/13,808 training caries boxes and 410/1,792
validation caries boxes have a short side below 16px. The source pixels and
label quality still limit what a larger input can recover.

**Changed** Fine-tune the same initial checkpoint on the same
4,167 photos as the standard pilot, changing only the input size from 640 to
768. Use the same seed, optimizer, batch and epoch count. Evaluate both
checkpoints at the same 640px and 768px sizes on the full validation split to
separate training effects from inference resolution. Track per-class metrics
and inference cost. Run full-data confirmation only if the gain warrants it.

**What happened** The 768px pilot peaked at 0.141 mAP50-95 at epoch 6,
compared with 0.148 at 640px. Eight epochs took about 1,122 seconds versus
912 seconds. Cross-resolution evaluation separates training and inference effects.

## Source box geometry

**Suspected** `merge_family_refined` can grow a target by taking the union of
overlapping source boxes. A large box can cover the right region and still lose
strict IoU matches. We checked whether a recorded source box would agree better
with another source than the union does.

**Changed** The [geometry audit](../../ml/results/dental_geometry_holdout_v1/)
holds out one recorded source at a time for training targets with at least three
sources. It compares sequential union at IoU 0.5 with the source box having the
greatest total IoU to the remaining boxes. Each source counts once. School
pseudo-labels are excluded from this comparison.

**What happened** There were 1,445 eligible targets across six classes.
Mean held-out IoU improved for each of those classes. Caries moved from 0.578
to 0.615, calculus from 0.501 to 0.530 and gingivitis from 0.666 to 0.751.
Hypodontia moved from 0.524 to 0.528. Plaque had no eligible targets.

**What we see** In the local `quality_geometry_review` sheet, some union boxes
cover several teeth or a large gum area while the selected source box is tighter.
The sheet deliberately shows the largest expansions. Source agreement is a proxy
for geometry and does not verify the finding or establish source independence.

**Training check** A matched pilot changed only the in-memory coordinates
of eligible targets. It keeps classes, instance counts, source evidence, splits
and validation labels fixed. The shared pilot contains 878 changed targets.
The run records the chosen source and coordinates in `pilot_geometry.json`.

## Source coverage and class sampling

**Suspected** Source-positive-only labels create false negatives for classes
that a source did not annotate. On shared training photos, another recorded
source marked caries in 213 of 833 in-scope source comparisons without a caries
label. Discoloration had 253 of 895. The [scope audit](../../ml/results/dental_source_scope_gaps_v1/)
counts each source and class once per photo. An omission can also reflect a
projection or matching failure.

**Changed** The scoped pilot masks negative loss for classes outside the union
of the recorded source scopes, while retaining all positive targets. It still
treats missing in-scope classes as negatives. The scope lists are assumptions,
and the earlier partial-loss run masked far more negatives. The pilot tests
whether the narrower rule helps on the fixed validation population.

The balanced pilot uses the same photos and number of draws as the standard
pilot. Each photo receives the square root of the largest class photo count
divided by its rarest positive class count. Sampling uses replacement and
seed 42. Expected plaque exposure rises from 253 to 462 draws per epoch,
discoloration from 305 to 507 and caries falls from 2,504 to 1,730. The change
can reduce common-class coverage and repeat rare photos.

**Measurement** Compare both pilots with the standard pilot using the same
box and image metrics. `pilot_scopes.json` and `pilot_sampling.json` record
the exact masks and sampling weights in their respective run directories.

## Reproduce the training-only audits

Use fresh output directories from the repository root.

~~~powershell
$env:PYTHONPATH = "$PWD\ml\src"
ml\.venv\Scripts\python.exe -B scripts\dental\audit_dental_box_consistency.py --geometry-holdout --output ml\results\geometry_check
ml\.venv\Scripts\python.exe -B scripts\dental\audit_dental_box_consistency.py --scope-gaps --output ml\results\scope_check
~~~

## Training augmentation retention

**Suspected** The current scale range can shrink or crop small findings until
YOLO drops their boxes. This can remove supervision from the same image.

**Changed** The [retention audit](../../ml/results/dental_augmentation_retention_v1/)
simulates 32 affine draws per training box at 640px. It uses YOLO's box filter,
translation 0.1 and scale ranges 0.5 and 0.2. Both ranges use the same random
draws. The estimate assumes square letterboxing and the current zero rotation,
shear and perspective settings.

**What happened** Expected box drops fell from 13.3% to 8.6% for plaque,
4.6% to 2.6% for caries and 4.8% to 2.8% for mouth ulcers. Small plaque boxes
still dropped about half the time. Narrower scaling also reduces augmentation
diversity, so retention alone cannot establish a model gain.

**Training check** The scale 0.2 pilot used the same 4,167 photos as scale 0.5.
Other settings and validation labels stayed fixed.
Reproduce the audit with `--augmentation-retention` and a fresh output path.

## Class-weighted loss

**Suspected** Repeating rare-class photos may sacrifice common-class coverage.
Ultralytics already supports class-frequency weights in the classification loss.

**Changed** The weight pilot uses the same photo order and settings as the
standard pilot, with `cls_pw=0.5`. Ultralytics computes inverse square-root
weights from training box counts and normalizes them to mean one. The weights
scale each class's positive and negative classification terms. Box regression
and the sampling population stay unchanged.

**Measurement** Compare validation box AP, image recall and reference F1 with
the standard and balanced-sampling pilots. The closed-world image F1 is a proxy
because unlabelled findings can be real.

## Reproduce the pilots

The [archived patch](../archive/data/dental_quality_pilots.patch) restores the
experimental modes on a separate clean checkout of `0461b750b2a899522d15692cc4757fbbd8c32c65`.
Its SHA-256 is `1699e38db8ba3d59a5ecdbe4fe20558167ebca683d69823a5e542f3db65b323c`.
Apply it there with `git apply` and the path to the patch in this checkout.
The modes are absent from the current training CLI because the pilots did not
justify promoting them. The patch contains the consolidated pilot code, and the
local run directories retain launch settings, populations, weights and epoch CSVs.
Use fresh run names with the selected standard checkpoint. The pilot options
are `--pilot-fraction 0.5`, `--mode quality`, `geometry`, `balanced` or `scoped`,
`--scale 0.2`, `--class-weight-power 0.5` and `--imgsz 768` as applicable.
All runs used seed 42, 8 epochs, batch 16, patience 8 and `--save-period -1`.
Evaluate with the current [evaluator](../../ml/src/aidl_ml/detection/evaluate.py)
on validation. Only evaluate test after selecting a final checkpoint.

The saved [comparison](../../ml/results/dental_quality_comparison.json) was
generated with `python -m aidl_ml.detection.compare --compact` using the
`quality_eval_*_s42/metrics.json` reports. The epoch chart can be regenerated
with `scripts/dental/plot_dental_training.py --runs` followed by the eight
`quality_pilot_*_s42` run directories and `--output` with a fresh image path.

## Fixed-validation results

Each row uses the best checkpoint selected by validation mAP50-95. All rows
use the same 1,059 validation photos and their frozen labels. Image recall uses
confidence 0.25. Image proxy F1 treats unlabelled classes as absent and can
penalize correct predictions of unrecorded findings.

| Pilot | mAP50-95 | mAP50 | Box macro F1 | Image recall | Image proxy F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard | 0.1481 | 0.3361 | 0.3812 | 0.6520 | 0.7368 |
| Calculus mask | 0.1466 | 0.3258 | 0.3622 | 0.5461 | 0.6694 |
| Source box medoid | 0.1405 | 0.3188 | 0.3544 | 0.5453 | 0.6694 |
| Balanced sampling | 0.1438 | 0.3303 | 0.3851 | 0.6605 | 0.7390 |
| Source-scoped loss | 0.1435 | 0.3294 | 0.3793 | 0.6486 | 0.7220 |
| Scale 0.2 | 0.1437 | 0.3278 | 0.3729 | 0.5047 | 0.6364 |
| Class weight 0.5 | 0.1493 | 0.3213 | 0.3642 | 0.5555 | 0.6780 |

Balanced sampling raised plaque image recall from 0.738 to 0.845 and lowered
hypodontia box AP50-95 from 0.076 to 0.040. The validation set contains only
22 hypodontia-positive photos. The narrower scale retained more boxes in the
simulation and still reduced validation image recall. Neither change is
promoted on this evidence.

At 768px inference, the standard pilot reached 0.1323 mAP50-95 and the 768px
pilot reached 0.1403. At 640px the 768px pilot reached 0.1440, versus 0.1481
for standard training. Larger inputs did not help this comparison.

Class weighting raised discoloration box AP50-95 from 0.200 to 0.236 while
caries fell from 0.129 to 0.117. Its small aggregate mAP increase came with
lower image recall and box F1. The original full-data checkpoint remains at
0.1495 mAP50-95 and 0.611 image recall. Its earlier final test scored 0.127
mAP50-95. No new test evaluation or Scan checkpoint change was made.

The [class scores](../../ml/results/dental_quality_comparison.json) and
[epoch chart](../../ml/results/dental_quality_pilots.png) contain the pilot
comparisons. The 768px curve uses 768px validation. The chart and scores come
from one seed, so small differences can be noise.

## Visual check

The standard and weighted reviews used the same eight random validation photos.
In `quality_review_standard_s42/random_01.jpg` and its weighted counterpart,
several ODS photos are dark or show a very broad reference region. The weighted
model added a mouth-ulcer prediction on one such photo. In `random_02.jpg`, both
models found the same caries and gum regions, with different box extents and
scores. Dense discoloration labels still overlap many predictions. These sheets
live under `ml/runs/detection/` and are local only. Unlabelled predictions cannot
be classified as false without more evidence.

## Same-photo source geometry and larger views

The [source audit](../../ml/results/dental_source_quality_v1/) compares the
selected model's validation references by source and class. Its size-band
adjustment leaves a large calculus gap. `dental_dataset` has 1,248 training
photos with calculus and 42 validation photos. ODS has 43 and 145 respectively.
These are source-attributed counts and source sets can overlap.

The [paired geometry check](../../ml/results/dental_paired_geometry_v1/)
scores the same target on the same photo against its projected source box and
its merged box. At confidence 0.25 and IoU 0.5, ODS calculus matched 3/185
with either geometry. `dental_dataset` matched 64/207 with either geometry,
with one match gained and one lost after merging. Changing the box coordinates
alone cannot explain that gap. These results do not establish which labels
are clinically correct or why the model missed them.

The [four-crop inference pilot](../../ml/results/dental_tiling_comparison_v1.json)
compares the same checkpoint on all 1,059 original validation photos. At a
confidence floor of 0.01, full-image mAP50-95 was 0.149, four crops alone
scored 0.055 and full images plus crops scored 0.108. Crop inference took about
42 seconds beyond the 18 seconds for full images, excluding crop preparation
and final merging. The pilot uses 20% overlapping crops with center ownership
and class-aware NMS. The full-image score differs slightly from the official
evaluation because the pilot uses a higher confidence floor and square input
padding. The frozen validation population and labels were unchanged.

## Crop, sampling and model capacity pilots

The [saved comparison](../../ml/results/dental_view_pilots_v1.json) contains
per-class scores and all eight epoch mAP values. Each run used seed 42, the
same 4,167 training photos and the same 1,059 validation photos. The crop and
sampling pilots started from the selected YOLO11s checkpoint and use the warm
standard run as their baseline. The capacity pair started from the respective
pretrained YOLO11 weights and used batch 8 in both runs. These two comparisons
have different starting points.

| Pilot | mAP50-95 | Box macro F1 | Image recall |
| --- | ---: | ---: | ---: |
| Warm standard | 0.1481 | 0.3812 | 0.6520 |
| Training crops | 0.1461 | 0.3724 | 0.6020 |
| Source sampling | 0.1446 | 0.3847 | 0.6224 |
| Pretrained YOLO11s | 0.0720 | 0.2472 | 0.3421 |
| Pretrained YOLO11m | 0.0642 | 0.2013 | 0.3912 |

The crop pilot sampled a 60%-width and 60%-height view around a training
annotation on 65% of eligible photos. It kept boxes with at least half their
area visible. Plaque AP50-95 rose from 0.181 to 0.215, while hypodontia fell
from 0.076 to 0.036. Image recall also fell. The source sampler used capped,
square-root inverse source frequency within each class and sampled photos with
replacement. It raised box F1 slightly while lowering mAP and image recall.
It was expected to draw about 2,488 unique photos per epoch out of 4,167.

The medium model took 1,793 seconds including evaluation, versus 1,291 for the
small model. Its image recall rose while box mAP and F1 fell. Eight epochs from
pretrained weights give an early comparison, and cannot establish the result
after a full training run. None of these pilots replaced the selected model.
The [pilot code](../archive/data/experiment_dental_views.py) and
[tiling code](../archive/data/evaluate_dental_tiling.py) are archived. To recover
the exact earlier pilot revisions, apply the
[population patch](../archive/data/dental_views_before_population_fallback.patch)
and then the [capacity patch](../archive/data/dental_views_before_capacity.patch).
The script fingerprints in the report refer to LF-normalized files.

The [source breakdown](../../ml/results/dental_pilot_sources_v1/) scores all
five checkpoints on the same 1,059 photos. At confidence 0.25 and IoU 0.5,
the warm standard matched 5 of 185 ODS calculus targets and 75 of 207
`dental_dataset` targets. Crops matched 3 and 62, and source sampling matched
3 and 70. The medium model did not close this gap. Source attribution can
overlap, and the matches measure agreement with the recorded labels.
