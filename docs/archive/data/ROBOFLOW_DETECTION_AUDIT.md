# Roboflow oral disease and structural datasets

> Historical archive. This document records a past experiment or audit.
> Its commands, counts and recommendations may be outdated. Use [Dataset register](../../data/DATASETS.md), [dental registry](../../data/DENTAL_REGISTRY.md) and [photo splits](../../data/DENTAL_FAMILY_SPLITS.md) for current guidance.
> Original file `docs/ROBOFLOW_DETECTION_AUDIT.md` at `a7516bc`.

This is the original export audit. The four original v1 ZIPs were subsequently
compacted into the [dental registry](../../data/DENTAL_REGISTRY.md). Their labels and
provenance are preserved there. Re-download the pinned exports to rerun this
original audit.

## Downloaded exports

The four v1 exports below were downloaded under `data/external/roboflow/`.
The [dental registry](../../data/DENTAL_REGISTRY.md) now holds the retained images,
original labels and source-to-retained transforms. Verified visual variants
were omitted during cleanup. The derived `detection_audit/*_boxes.zip` files
contain YOLO bounding-box labels and YAML only. Re-download an original ZIP
to reproduce the original extraction and polygon audit.

| Source | Images | Positive image hashes and boxes | Notes |
| --- | ---: | --- | --- |
| [Oral Diseases 2, 14ThLab](https://universe.roboflow.com/14thlab/oral-diseases-2-2atky/dataset/1) | 6,444 | Hypodontia 2,679 / 3,465; discoloration 1,447 / 8,230; ulcer 1,728 / 3,471; caries 1,551 / 4,780; calculus 884 / 3,792; gingivitis 957 / 3,506 | CC BY 4.0 in export. 2,838 train, 1,804 validation, 1,802 test. |
| [Hypodontia](https://universe.roboflow.com/hypodontia/hypodontia-wb6lf/dataset/1) | 105 | Hypodotia 104 / 174 | Polygon labels. All images are train. The export says Private while the public page says CC BY 4.0. Confirm rights before use. |
| [Tooth discoloritation](https://universe.roboflow.com/skripsi-yolo11-sdj44/tooth-discoloritation-i8nq2/dataset/1) | 396 | Tooth discoloration 218 / 1,528 | CC BY 4.0. 315 train, 81 validation. Includes both boxes and polygons. |
| [Dental Dataset](https://universe.roboflow.com/dental-dataset-6wcff/dental-dataset-wq8vm/dataset/1) | 10,957 | Discoloration 1,002 / 4,610; missing tooth 1,161 / 1,687; calculus/tooth stain 2,865 / 11,980; caries/tooth decay 4,388 / 9,604 | CC BY 4.0. 7,815 train, 2,068 validation, 1,074 test. Includes both boxes and polygons. |

Counts are unique byte hashes per class and instance counts across all source
splits. Classes can overlap. The broad dataset also contains attrition,
abrasion, malalignment, prosthesis, restoration, root stump, fracture and
tooth gap. Its combined labels remain separate. Missing tooth and hypodontia
share the canonical detection class `hypodontia`. Tooth gap remains a
separate source label. The school labels remain image-level supervision.

## Geometry and visual checks

All four archives and the derived label ZIPs passed CRC checks. The audit
converts polygons to their axis-aligned bounds and preserves valid YOLO boxes.
Oral Diseases 2 has 174 boxes whose boundaries exceed the image by more than
0.000001 of the image dimension, including 124 above 0.00001. The maximum
overshoot is 0.0000863. The recorded count of 177 also includes floating-point
roundoff. The derived labels clip these boundaries to the image boundary.
Larger errors are rejected and reported. An empty hypodontia label file is
retained as unknown. No images are deleted.

Class-stratified contact sheets are under `data/external/roboflow/detection_samples/`.
Red outlines identify the selected class and blue outlines identify other
classes. Sampled images show plausible gaps and tooth discoloration, alongside
stretched images, broad boxes, and stain/calculus ambiguity. The examples
provide a visual quality check and do not establish clinical accuracy.

## Overlap and use

The audit compares exact hashes and candidate image families using oriented
perceptual hashes, grayscale correlation and SIFT/RANSAC. It checks the
school, HI BOGI, Kaggle, Lesi, focused segmentation and other audited sources.
Same-class comparisons use spatial annotations. School folder labels do not
count as spatial supervision. Groups crossing source splits should be kept
out of evaluation until a new grouped split is constructed. Patient IDs are
unavailable, so patient independence remains unverified. Similarity matching
can miss transformed copies and can also link unrelated images.

The table counts candidate image families with no match to any earlier
reference, including school. The audit processes Oral Diseases 2, hypodontia,
discoloration and Dental Dataset in that order. Earlier exports are indexed
before later exports. The last column also excludes families that cross source
splits or have any non-training image. These are conservative candidate counts,
not verified independent patients or final training examples.

| Source and target | Candidate families | No reference match | Train only, no reference match |
| --- | ---: | ---: | ---: |
| Oral Diseases 2 - hypodontia | 795 | 486 | 126 |
| Oral Diseases 2 - discoloration | 921 | 531 | 201 |
| Oral Diseases 2 - calculus | 475 | 223 | 87 |
| Oral Diseases 2 - caries | 970 | 563 | 214 |
| Oral Diseases 2 - ulcer | 1,627 | 1,424 | 620 |
| Oral Diseases 2 - gingivitis | 441 | 216 | 65 |
| Hypodontia export - hypodontia | 104 | 0 | 0 |
| Tooth discoloritation - discoloration | 210 | 18 | 18 |
| Dental Dataset - discoloration | 958 | 379 | 252 |
| Dental Dataset - missing tooth | 847 | 382 | 270 |

All 104 positive images in the focused hypodontia export matched a school
image candidate. The focused discoloration export had 192 families matching
school candidates and 18 with no earlier reference match. Oral Diseases 2
contains 3,622 candidate families in total, 723 crossing source splits.
Dental Dataset contains 8,176 families, 759 crossing source splits. Counts
within classes overlap, so rows cannot be added to obtain a total.

The sampled match sheets in `detection_audit/match_sheets/` show repeated
images with flips, rotations, cropping or color changes. The sampled box
sheets show plausible regions and also broad boxes, visually ambiguous stains
and gaps with no evidence of congenital absence. Some export labels cover a
whole tooth. The audit cannot establish diagnostic correctness.

### Effect on class imbalance

The [earlier spatial audit](ANNOTATED_DATASET_AUDIT.md) counted 358 calculus,
3,724 caries, 832 ulcer, 169 discoloration and 1,071 gingivitis positive image
hashes, with no dedicated hypodontia labels. Oral Diseases 2 is the most
directly relevant new source for these targets. Its train-only, no-reference
estimates are 87 calculus, 214 caries, 620 ulcer, 201 discoloration, 65
gingivitis and 126 hypodontia families. The broad export adds 252 candidate
discoloration families by the same method. Its combined calculus/stain and
caries/decay labels remain source-specific in the current registry. Missing
tooth maps to hypodontia. See the [registry](../../data/DENTAL_REGISTRY.md) for current
selection.

For illustration, adding just those Oral Diseases 2 estimates to the earlier
all-split hash counts gives 445 calculus, 3,938 caries, 1,452 ulcer, 370
discoloration, 1,136 gingivitis and 126 hypodontia candidates. The broad
discoloration estimate would bring that illustrative count to 622. These
figures mix hash counts and candidate families and omit the earlier Lesi and
focused additions. They do not define a merged or patient-safe training set.
Normal still has no dedicated spatial supervision. Source-specific labels and
unknown regions must remain explicit.

Use the [previous segmentation audit](LESI_V2_AUDIT.md) as the baseline.
Keep Kaggle's annotations on overlapping same-class examples where available.
The source exports are candidates for the unified registry. No model was
trained or evaluated here.

## Reproduce on Windows

From the repository root, run the following commands with the ML environment.
The full overlap audit indexes the local reference archives and can take
several minutes.

```powershell
ml\.venv\Scripts\python.exe scripts\audit_roboflow_detection.py --include-broad
ml\.venv\Scripts\python.exe scripts\audit_roboflow_detection.py --include-broad --samples-only --output data\external\roboflow\detection_samples
ml\.venv\Scripts\python.exe scripts\audit_roboflow_detection.py --include-broad --match-sheets-only
ml\.venv\Scripts\python.exe -m unittest discover -s scripts -p test_audit_roboflow_lesi.py -v
```

Use `--summarize-only --include-broad` to rebuild the summary from completed
match records. The source filenames and exact SHA-256 values are recorded in
`data/external/roboflow/detection_audit/summary.json`.

## Download traffic

The four completed ZIP payloads total 541,271,673 bytes, about 541.3 MB.
The browser also transferred page assets and attempted temporary downloads.
Their full traffic and transport overhead were not measured. The ZIPs were
copied from Downloads into the workspace, so both copies occupy disk space.
