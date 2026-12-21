# Dataset health audit

The audit checked 7,436 color-screened records in 7,043 probable photo groups.
It read and hashed the source images, measured spatial and pixel signals, and
examined the existing boxes. The [summary](summary.json) and
[group summary](group_summary.json) contain counts by source and class.

![Mechanical flags](health_flags.png)

## What the flags mean

| Signal | Records | Interpretation |
| --- | ---: | --- |
| White rotated padding | 404 | 397 are from Oral Diseases 2. Many sampled images remain useful. |
| Black rotated padding | 32 | 27 are from Missing Tooth. |
| Straight white borders | 26 | Can be legitimate framing. Some overlap other flags. |
| Low sharpness | 911 | 726 are from ODS. The sampled set included useful images. |
| Extreme exposure | 93 | At least half the pixels are very bright or dark. |
| Small image | 83 | Shortest side below 96 pixels. |
| Box disagreement | 76 | Includes low agreement with linked evidence or overlapping classes. |
| Large box | 240 | Includes focal-class boxes above 45% of the image or near-full-frame boxes. |
| Near-uniform image | 2 | Both looked visually featureless in the sample. |

Flags overlap and do not establish clinical validity. Codex inspected 162
stratified thumbnails and 32 box-overlay examples. Contact sheets remain
local in `data/audits/dental_dataset_health_v1/sheets/` and
`data/audits/dental_health_box_overlays_v1/`. Some white and black borders
are clearly geometric padding. Low sharpness and large boxes also occur in
useful photos, so these signals were not used as automatic rejection rules.

## Annotation and merge risks

The [candidate merge](../dental_candidate_merge_v1/report.md) retained
separate records for linked photos. The screened view has 274 multi-record
groups and 393 records beyond one per group. Some linked records carry
different labels. A photo group is an inferred visual match and does not
establish patient identity.

Of 22,040 boxes, 869 have area below 0.05% of the image. The audit found 270
linked same-class box comparisons with IoU below 0.25 and 3 overlapping
cross-class, cross-source box pairs at IoU >= 0.85. These are review signals,
and overlap can be clinically plausible. Source box sizes differ substantially.
For example, median calculus box area is 0.63% for Lesi and 15.43% for ODS.
The images and lesion sizes differ too, so these numbers alone do not prove
an annotation error.

All records are marked source-positive-only. 6,882 contain only one labeled
class, while 4,816 have multiple boxes. An absent label can mean unknown
coverage. Existing Qwen media results match only 368 records by exact image ID.
The audit cannot establish exhaustive annotations or clinical accuracy.

The [padding experiment](../dental_padding_reduction_v1/report.md) compares
two non-destructive filtering policies. No new training was run.
