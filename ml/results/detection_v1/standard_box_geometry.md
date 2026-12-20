# Standard checkpoint box geometry audit

This audit uses the same YOLO11s standard checkpoint and validation split as
the [validation audit](standard_validation_audit.md). It covers 4,136 source
reference boxes in 1,248 images. No test images were evaluated.

## Localization at confidence 0.25

First, same-class boxes are paired one to one at IoU >= 0.50. Remaining
same-class boxes are paired when either box contains the other box center.
The extra pairs are a sensitivity check for location agreement. A broad box
can include the center of a neighboring finding. These pairs require visual
or anatomical validation before being counted as correct teeth.

| Class | References | IoU50 pairs | Extra center pairs | Both centers | Extra pairs with prediction >2x reference area | Extra pairs with prediction <0.5x reference area |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| caries | 1307 | 467 | 129 | 86 | 68 | 29 |
| calculus | 519 | 76 | 39 | 19 | 28 | 6 |
| hypodontia | 249 | 156 | 25 | 16 | 12 | 0 |
| mouth_ulcer | 574 | 396 | 43 | 36 | 12 | 19 |
| tooth_discoloration | 916 | 640 | 32 | 21 | 8 | 13 |
| gingivitis | 450 | 116 | 40 | 21 | 37 | 1 |
| plaque | 121 | 44 | 16 | 5 | 10 | 3 |

Across classes, 1,895 references matched at IoU 0.50. The center rule
paired 324 more, including 204 with both centers contained. Of these 324,
175 predictions were over twice the reference area, 71 were under half, and
78 were between those bounds. This raises reference recall from 45.8% to
53.6% at this fixed score. It leaves 1,917 references and 1,000 predictions
unpaired. The rule is a diagnostic and does not replace AP.

## Reference size by source

Area is the fraction of the entire image covered by a box. Camera distance,
crop and image framing affect these numbers. Area alone cannot identify a
whole tooth or a lesion. The gallery contains two deterministic examples per
source and class, for 54 reference examples across six sheets.

| Source | Class | Boxes | Median area | 10th-90th percentile | IoU50 pairs | Extra center pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| autooral | mouth_ulcer | 232 | 0.4% | 0.1%-2.2% | 122 | 18 |
| dental_dataset | hypodontia | 90 | 2.0% | 0.5%-7.4% | 31 | 13 |
| dental_dataset | tooth_discoloration | 423 | 2.8% | 1.1%-7.0% | 355 | 3 |
| discoloration | tooth_discoloration | 2 | 16.0% | 8.5%-23.4% | 0 | 2 |
| focused_calculus | calculus | 34 | 0.7% | 0.2%-2.6% | 1 | 2 |
| focused_discoloration | tooth_discoloration | 58 | 3.9% | 1.5%-11.6% | 33 | 2 |
| gingivitisseg | gingivitis | 219 | 3.2% | 0.3%-9.4% | 82 | 28 |
| hibogi | caries | 634 | 0.3% | 0.1%-1.5% | 168 | 40 |
| hypodontia | hypodontia | 11 | 3.1% | 1.0%-9.5% | 8 | 2 |
| kaggle | caries | 197 | 1.8% | 0.5%-5.1% | 81 | 24 |
| kaggle | gingivitis | 10 | 1.6% | 0.7%-4.9% | 0 | 0 |
| kaggle | mouth_ulcer | 28 | 1.5% | 0.6%-7.6% | 15 | 7 |
| kaggle | tooth_discoloration | 40 | 3.8% | 0.9%-27.2% | 9 | 17 |
| lesi | calculus | 272 | 0.5% | 0.1%-2.7% | 48 | 31 |
| lesi | caries | 136 | 0.7% | 0.2%-4.2% | 61 | 28 |
| lesi | gingivitis | 93 | 3.6% | 1.2%-25.6% | 19 | 11 |
| lesi | mouth_ulcer | 13 | 2.2% | 0.5%-7.0% | 9 | 0 |
| ods | calculus | 55 | 14.4% | 1.9%-62.2% | 16 | 4 |
| ods | caries | 85 | 2.5% | 0.2%-24.8% | 27 | 13 |
| ods | plaque | 121 | 6.1% | 0.3%-36.1% | 44 | 16 |
| oral_diseases_2 | calculus | 158 | 1.2% | 0.4%-3.2% | 11 | 2 |
| oral_diseases_2 | caries | 255 | 0.9% | 0.3%-2.9% | 130 | 24 |
| oral_diseases_2 | gingivitis | 128 | 1.6% | 0.7%-3.1% | 15 | 1 |
| oral_diseases_2 | hypodontia | 148 | 7.6% | 3.3%-17.7% | 117 | 10 |
| oral_diseases_2 | mouth_ulcer | 275 | 0.9% | 0.3%-4.8% | 229 | 17 |
| oral_diseases_2 | tooth_discoloration | 393 | 1.8% | 0.5%-4.1% | 243 | 8 |
| oraltrid | mouth_ulcer | 26 | 0.4% | 0.1%-2.2% | 21 | 1 |

## Shared-photo comparison

The registry contains 118 validation photo families with the same class
annotated in at least two sources. They yield 390 source-pair/class/family
comparisons across 29 groups. Groups overlap. Each pair compares source A
and B boxes projected to the same canonical image. A and B are ordered by
source name. One source image per source and class is chosen by name.
Republished annotations may be shared, and registry family matching may err.

| Source A | Source B | Class | Families | A boxes | B boxes | IoU50 pairs | Extra center pairs | Median B/A area for paired boxes |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dental_dataset | discoloration | tooth_discoloration | 15 | 96 | 64 | 18 | 34 | 0.50 |
| dental_dataset | focused_discoloration | tooth_discoloration | 12 | 69 | 58 | 38 | 6 | 0.98 |
| dental_dataset | hypodontia | hypodontia | 4 | 9 | 9 | 9 | 0 | 1.12 |
| dental_dataset | kaggle | tooth_discoloration | 12 | 69 | 22 | 6 | 15 | 1.70 |
| dental_dataset | oral_diseases_2 | hypodontia | 31 | 49 | 37 | 4 | 32 | 3.68 |
| dental_dataset | oral_diseases_2 | tooth_discoloration | 12 | 64 | 88 | 52 | 6 | 0.96 |
| discoloration | focused_discoloration | tooth_discoloration | 18 | 78 | 73 | 28 | 20 | 1.72 |
| discoloration | kaggle | tooth_discoloration | 19 | 82 | 40 | 22 | 14 | 1.10 |
| discoloration | oral_diseases_2 | tooth_discoloration | 12 | 55 | 81 | 21 | 25 | 1.71 |
| focused_calculus | lesi | calculus | 8 | 63 | 59 | 58 | 1 | 1.00 |
| focused_calculus | oral_diseases_2 | calculus | 6 | 41 | 27 | 5 | 14 | 2.24 |
| focused_discoloration | kaggle | tooth_discoloration | 18 | 73 | 36 | 6 | 19 | 1.54 |
| focused_discoloration | oral_diseases_2 | tooth_discoloration | 12 | 47 | 81 | 35 | 8 | 0.99 |
| gingivitisseg | lesi | gingivitis | 4 | 8 | 18 | 4 | 4 | 0.53 |
| hibogi | kaggle | caries | 17 | 87 | 41 | 19 | 16 | 1.41 |
| hibogi | lesi | caries | 18 | 88 | 58 | 26 | 19 | 0.85 |
| hibogi | oral_diseases_2 | caries | 17 | 87 | 77 | 29 | 31 | 1.64 |
| hypodontia | oral_diseases_2 | hypodontia | 3 | 8 | 4 | 1 | 3 | 3.58 |
| kaggle | lesi | caries | 20 | 46 | 61 | 20 | 16 | 0.72 |
| kaggle | lesi | gingivitis | 5 | 10 | 10 | 0 | 5 | 6.83 |
| kaggle | lesi | mouth_ulcer | 17 | 22 | 38 | 15 | 7 | 0.92 |
| kaggle | oral_diseases_2 | caries | 19 | 43 | 79 | 24 | 17 | 1.07 |
| kaggle | oral_diseases_2 | gingivitis | 5 | 10 | 22 | 0 | 3 | 2.04 |
| kaggle | oral_diseases_2 | mouth_ulcer | 15 | 20 | 36 | 14 | 6 | 0.72 |
| kaggle | oral_diseases_2 | tooth_discoloration | 12 | 23 | 81 | 5 | 16 | 0.52 |
| lesi | oral_diseases_2 | calculus | 7 | 45 | 38 | 5 | 18 | 1.94 |
| lesi | oral_diseases_2 | caries | 23 | 69 | 94 | 30 | 31 | 1.69 |
| lesi | oral_diseases_2 | gingivitis | 12 | 30 | 48 | 7 | 13 | 0.53 |
| lesi | oral_diseases_2 | mouth_ulcer | 17 | 38 | 38 | 31 | 3 | 0.90 |

## Visual findings

All six reference sheets, three model mismatch sheets and four shared-source
sheets were inspected. Green marks the reference or source A. Orange marks
the prediction or source B. Some references cover a small spot, while others
span a tooth or a gum band. The examples show a broad gingival band versus a
small gum region on the same photo in shared-source sheet 4, row 1. Shared-source
sheet 2, row 1, column 1 shows nearly identical calculus boxes from focused
calculus and Lesi. Sheet 2, row 1, column 3 shows very different discoloration
extents from focused discoloration and Kaggle. These examples do not establish
which annotation is clinically correct.

The standard reference projections used 3,256 unique, 119 exact-hash, 197
aligned and 564 homography-matched boxes. The largest enclosing-rectangle
area expansion relative to the projected quadrilateral was 1.021x. This
checks rectangle expansion, not alignment accuracy.

## Interpretation

Keep IoU AP for strict box agreement. Report center-based agreement as a
secondary diagnostic. To measure correct-tooth localization, add tooth-instance
IDs or masks and match both reference and prediction to the same tooth. Gum
and ulcer findings need their own region conventions. Hypodontia requires
an arch-position or gap definition. Validate these mappings before using them
as clinical measures.

## Reproduce

```powershell
$env:PYTHONPATH = "$PWD\ml\src"
ml\.venv\Scripts\python.exe -m aidl_ml.detection.geometry --checkpoint ml\runs\detection\source_baseline\weights\best.pt --output ml\runs\detection\baseline_geometry
ml\.venv\Scripts\python.exe -m aidl_ml.detection.cross_source --output ml\runs\detection\cross_source_geometry
```

Use new output directories when rerunning. Local contact sheets are under
`ml/runs/detection/baseline_geometry/references/`,
`ml/runs/detection/baseline_geometry/center_mismatches/` and
`ml/runs/detection/cross_source_geometry/examples/`. They remain outside Git.
