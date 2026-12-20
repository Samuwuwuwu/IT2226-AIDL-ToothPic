# Dental registry balance and quality audit

> Historical archive. This document records a past experiment or audit.
> Its commands, counts and recommendations may be outdated. Use [Dataset register](../../data/DATASETS.md), [dental registry](../../data/DENTAL_REGISTRY.md) and [photo splits](../../data/DENTAL_FAMILY_SPLITS.md) for current guidance.
> Original file `docs/DENTAL_REGISTRY_ANALYSIS.md` at `a7516bc`.

This is an audit of the current local candidate registry and saved school
teacher run. No new model was trained or evaluated for this audit. Counts are
image families or boxes as labelled below. They are not patient counts.

![Selected image families by finding and source](../../figures/dental_registry_balance.png)

## What we have

The registry grouped 35,365 source entries into 21,386 candidate image
families. A family can contain several copies, source labels and findings.
The grouping linked 2,104 entries by SHA-256, 2,060 by aligned comparison
and 9,815 by homography. The remaining 21,386 entries started families.
Patient identity is unknown. The visual matches are estimates.

The table counts each family once per selected finding across all source
splits. Boxes count individual selected instances. School pseudo counts are
included in the family and box totals. Median area is the box area divided by
the retained image area, across selected boxes.

| Finding | Families | School pseudo families | Selected boxes | Median box area |
| --- | ---: | ---: | ---: | ---: |
| Caries | 4,717 | 50 | 13,195 | 0.55% |
| Calculus | 1,469 | 110 | 5,274 | 1.03% |
| Hypodontia / missing tooth | 1,868 | 0 | 2,510 | 4.81% |
| Mouth ulcer | 2,398 | 2 | 5,577 | 0.65% |
| Tooth discoloration | 2,002 | 33 | 8,764 | 2.40% |
| Gingivitis | 1,705 | 0 | 4,361 | 2.35% |
| Erythroplakia | 261 | 0 | 277 | 8.76% |
| Leukoplakia | 580 | 0 | 774 | 7.78% |
| Lichen planus | 274 | 0 | 434 | 6.19% |
| Plaque | 679 | 0 | 1,303 | 5.98% |

For the five spatially labelled findings in the original six-class school
task, the largest-to-smallest family ratio is 3.21 to 1, caries to calculus.
Removing school pseudo families gives 4,667 caries and 1,359 calculus families,
or 3.43 to 1. The box ratio for those five classes is 5.26 to 1, caries to
hypodontia. These ratios measure different forms of imbalance. Across all ten
listed findings, the family ratio is 18.07 to 1, caries to erythroplakia.

The original school folders contain 1,296 calculus, 219 caries, 1,251
hypodontia, 265 mouth ulcer, 1,058 discoloration and 286 normal images.
Their largest-to-smallest ratio is 5.92 to 1. These are image-level folder
counts, so the before and after ratios use different units and cannot measure
the improvement in model accuracy.

There are 284 retained families with a normal school label only. This is an
image-level label. It supplies no spatial normal boxes or exhaustive negative
labels. Across the registry, 13,624 families have at least one listed finding,
1,698 have two or more, and 7,762 have no listed finding. Of the latter, 1,723
have no selected boxes at all. Other families have source-specific labels.
An absent target box remains unknown.

## Class definitions and selection

Hypodontia and missing tooth are one canonical detection class,
`hypodontia`. Its selected families come from Oral Diseases 2 (1,141),
Dental Dataset missing tooth (655) and the Hypodontia export (72).
The original source label remains available in the evidence. Both names use
the same source-priority rule. The earlier preference for the explicit name
has been removed.

The builder selects one source image's boxes per class per family. Downloaded
spatial annotations take precedence over school pseudo-labels. Among sources,
the fixed order in `scripts/build_dental_registry.py` starts with Kaggle,
HI BOGI and Lesi. It is a heuristic, not a measured quality ranking. Other
source annotations and projected boxes remain in the manifest. Selecting one
source can omit a finding instance visible only in another source's boxes.
There are 283 caries, 109 calculus, 256 hypodontia, 215 ulcer, 221
discoloration and 183 gingivitis families with that target annotated by
multiple downloaded sources. Agreement and completeness have not been
established by these counts.

The Dental Dataset's `cariestooth decay` and `calculustooth stain` source
labels remain separate. They account for 3,830 and 2,380 selected families
respectively and are excluded from the caries and calculus totals above.
The first name may describe the same caries concept. Its actual annotation
definition should be checked before merging. Its families may overlap current
caries families, so the counts cannot simply be added. The second combines distinct
visual findings. Other source labels and `tooth gap` are retained separately.
The registry does not assign a combined box to both conditions.

Boxes come from source rectangles, polygon bounds or connected components of
binary masks. Polygon and mask conversion loses shape detail. Box sizes vary
by source and by annotation style. Larger tooth or region boxes can have low
IoU with a small lesion box even when they identify the same tooth.

## School overlap and duplicate handling

The 4,375 school entries belong to 2,788 candidate families. After projection,
3,657 school entries have at least one selected downloaded box in frame.
Of those, 738 have an exact source-image hash match and 2,919 have only a
visual match. The remaining 718 have no selected downloaded box in frame.
These are image entries and can include repeated members of a family.

| School folder | Entries | Same folder target among downloaded boxes | Other label only | No downloaded box |
| --- | ---: | ---: | ---: | ---: |
| Calculus | 1,296 | 860 | 316 | 120 |
| Caries | 219 | 219 | 0 | 0 |
| Hypodontia | 1,251 | 1,161 | 7 | 83 |
| Mouth ulcer | 265 | 262 | 1 | 2 |
| Tooth discoloration | 1,058 | 601 | 230 | 227 |
| Normal | 286 | 0 | 0 | 286 |

Folder agreement checks label compatibility only. It does not establish that
the selected box covers the finding. The exact-match count means an annotated
source image with the same hash exists in the family. The selected box can
come from another source in that family.

Matching uses orientation-aware perceptual hashes to find candidates, then
strict alignment or SIFT homography checks. Alignment requires grayscale
correlation of at least 0.985 and edge correlation of at least 0.95.
Homography requires at least 30 inliers, 65% inlier support, 12% feature
coverage in both images, 92% mutual coverage and 0.96 grayscale correlation.
Projection requires at least 95% of a box's area to remain in frame.
Matches can miss crops or link similar images. The cleanup removed four
replaced exports after validation. Older source archives still contain
duplicates, and omitted visual variants require re-download to recover their
original bytes. See [cleanup and provenance](../../data/DENTAL_REGISTRY.md).

## Split leakage

Across all source memberships, 1,072 families appear in both a source train
and source test split. A total of 2,069 appear in source train and at least one
validation or test split. These figures count families once and include
cross-source matches. Some conflicts also occur within a single source.

| Source | Families crossing any of its own supplied splits |
| --- | ---: |
| Oral Diseases 2 | 756 |
| Dental Dataset | 553 |
| Lesi Intraoral | 305 |
| HI BOGI | 233 |
| Tooth Discoloritation | 58 |
| Kaggle | 39 |
| OralTriD | 17 |
| GingivitisSeg | 1 |

The registry preserves source split membership and has no final
patient-safe training split. Training directly from the source splits risks
leakage. Group entire families before splitting, preserve held-out source
groups, and use patient IDs where available. Unknown patient relationships
remain a limitation even after image deduplication. School and ODS have no
supplied split in this registry.

## Teacher selection and confidence

ToothVLM processed all 4,375 school images. Qwen screened media independently.
The policy accepts Qwen `usable` images with no blocked media issues,
valid geometry and a class score above the threshold. Near-threshold
proposals also need same-class flip and lighting matches at IoU 0.50.
Same-class duplicates are suppressed. Thresholds are 0.60 for caries and
ulcer, and 0.65 for calculus and discoloration. The confidence margin is
0.10. High scores can bypass the consistency check. See the
[pipeline](../../ml/SCHOOL_TEACHER_PIPELINE.md) and
[policy](../../../ml/configs/annotation/school_pseudo_policy.json).

![ToothVLM score percentiles by class and policy outcome](../../figures/school_teacher_confidence.png)

[Vector confidence chart](../../figures/school_teacher_confidence.svg)

| Predicted class | Raw | Accepted | Acceptance | Raw median score | Accepted median | Rejected median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Calculus | 15,404 | 9,068 | 58.87% | 0.925 | 0.945 | 0.537 |
| Caries | 2,056 | 907 | 44.11% | 0.748 | 0.917 | 0.389 |
| Mouth ulcer | 513 | 277 | 54.00% | 0.865 | 0.902 | 0.446 |
| Tooth discoloration | 2,954 | 999 | 33.82% | 0.808 | 0.915 | 0.525 |

The policy accepted 11,251 of 20,927 proposals (53.76%) on 2,120 images.
Qwen marked 3,297 usable, 1,039 limited, 31 unusable and 8 uncertain.
The models' scores and statuses are uncalibrated. They do not measure
clinical correctness. The audit found 3,179 rejected proposals with scores
at least 0.80. Media and other checks can reject a high-scoring box.
The full run's 11,251 accepted proposals yield only 195 selected
class-family contributions in this registry after source precedence and
grouping. They are different units.

The [visual discard audit](../teachers/SCHOOL_TEACHER_DISCARD_AUDIT.md) inspected
149 proposals on 147 images. Of 32 accepted examples, 17 looked plausible,
10 questionable and 5 unclear. Of 32 media-rejected examples, 22 looked
plausible, 8 questionable and 2 unclear. The sample was stratified,
subjective and unblinded. It does not estimate population precision.
Relaxing the media gate for text and watermarks raised accepted proposals
to 12,588 in a replay. Removing the entire gate raised them to 14,801.
Neither replay establishes improved accuracy. The teacher has no dedicated
hypodontia output, so the registry uses source annotations for that class.

## What the evaluations show

The [HI BOGI benchmark](../../ml/HIBOGI_TEACHER_EVALUATION.md) has 465 images and
1,434 positive caries reference boxes. With the descriptive prompt, DINO's
query-assigned AP50 was 11.66% and AP50:95 was 3.66%. At the threshold chosen
on a 120-image pilot, the remaining 345 images gave DINO precision 19.65%,
recall 29.12% and F1 23.46%. Florence gave 27.76%, 6.80% and 10.92%.
The query assigns the class to proposals. These results concern caries
localization under that assumption. The split may share patients.

The [600-image school comparison](../teachers/SCHOOL_DINO_COMPARISON.md) found DINO
visual prompts on 92 of 100 discoloration-folder images and ToothVLM on
37 of 100. DINO also proposed discoloration on 85 of 100 normal-folder
images. The [full discoloration run](../teachers/FULL_DINO_DISCOLORATION.md) returned
boxes on 1,044 of 1,058 images at DINO score 0.30. Its median box covered
78.8% of the image. The [missing-tooth probe](../teachers/DINO_MISSING_TEETH_PROBE.md)
found boxes on 17/30 hypodontia and 16/30 normal images at 0.40.
These school comparisons lack reference boxes and cannot establish
precision, recall or mAP. Broad boxes can cover the right area by chance.

There is no trained detection student or measured per-class precision,
recall or mAP for the consolidated registry. The original six-class CNN
remains a separate image-classification baseline.

## Next evaluation

1. Assign complete image families to splits and hold source test families
   out of training. Group by patient where identifiers exist. Report
   unavailable identifiers and source restrictions.
2. Train with source labels first and record missing class coverage.
   Compare the same split with and without supplementary school pseudo-labels.
   Do not treat unlabelled regions as verified negatives.
3. On held-out source annotations, report per-class precision, recall,
   F1, AP50 and AP50:95 with one-to-one matching. Also report center hits,
   box area and false positives for whole-tooth highlights. Tooth-level
   correctness requires tooth-instance references or matching tooth IDs.
4. Examine calculus versus discoloration and source-specific performance.
   Report class support and uncertainty with each result. Evaluate source
   coverage and clinical labels before combining ambiguous categories.

## Reproduce

The shareable aggregate files are [registry analysis](../../../ml/results/dental_registry_v1/analysis.json)
and [school confidence analysis](../../../ml/results/dental_registry_v1/school_confidence_analysis.json).
They contain counts and score percentiles, with no dental images.
The manifest and joined predictions are local under `data/`. Run from the
repository root after the registry and school run exist.

~~~powershell
ml\.venv\Scripts\python.exe scripts\audit_dental_registry.py --output ml\results\dental_registry_v1\analysis.json
ml\.venv\Scripts\python.exe scripts\audit_school_confidence.py --output ml\results\dental_registry_v1\school_confidence_analysis.json --chart docs\figures\school_teacher_confidence.svg
ml\.venv\Scripts\python.exe -m unittest discover -s scripts -p 'test*dental*.py' -v
~~~
