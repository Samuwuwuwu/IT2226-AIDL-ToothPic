# Standard YOLO11s validation audit

The checkpoint is `ml/runs/detection/source_baseline/weights/best.pt`.
SHA-256: `2a6275c5b8367dbebe2a09ac252696eca4e97a064e1e4eab921c2bd63b4ad694`.

The pooled validation split contains 1,248 source-positive images and 4,136
reference boxes. AP uses Ultralytics validation with confidence 0.001, NMS IoU
0.7 and AP IoU thresholds 0.50 to 0.95. The separate TP/FP/FN counts use
confidence 0.25 and greedy same-class IoU >= 0.50. FP and FN mean unmatched
against the available references. They do not establish clinical error.

## Overall by class

| Class | Boxes | AP50 | AP50:95 | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| caries | 1307 | 0.419 | 0.175 | 467 | 329 | 840 |
| calculus | 519 | 0.216 | 0.093 | 76 | 106 | 443 |
| hypodontia | 249 | 0.645 | 0.283 | 156 | 66 | 93 |
| mouth_ulcer | 574 | 0.745 | 0.371 | 396 | 160 | 178 |
| tooth_discoloration | 916 | 0.654 | 0.373 | 640 | 538 | 276 |
| gingivitis | 450 | 0.319 | 0.148 | 116 | 87 | 334 |
| plaque | 121 | 0.381 | 0.231 | 44 | 38 | 77 |

Overall mAP50 0.483, mAP50:95 0.239. Ultralytics precision 0.560 and recall 0.458 use its curve-selected operating point.

## By source

Source subsets contain images with an annotation from that source. Classes
are restricted to the source scope. On multi-source images, the references
can also include boxes from other sources. Subsets overlap and are not
independent external tests. Small subsets have unstable AP.

| Source | Images | mAP50 | mAP50:95 |
| --- | ---: | ---: | ---: |
| hibogi | 222 | 0.371 | 0.141 |
| kaggle | 122 | 0.266 | 0.105 |
| lesi | 122 | 0.411 | 0.161 |
| ods | 141 | 0.364 | 0.206 |
| autooral | 39 | 0.660 | 0.284 |
| oraltrid | 20 | 0.771 | 0.412 |
| gingivitisseg | 91 | 0.452 | 0.231 |
| oral_diseases_2 | 373 | 0.521 | 0.268 |
| dental_dataset | 144 | 0.621 | 0.305 |
| hypodontia | 7 | 0.697 | 0.268 |
| discoloration | 2 | 0.003 | 0.002 |
| focused_calculus | 6 | 0.148 | 0.054 |
| focused_discoloration | 11 | 0.546 | 0.411 |

### Source and class

| Source | Class | Reference boxes in subset | AP50 | AP50:95 |
| --- | --- | ---: | ---: | ---: |
| hibogi | caries | 634 | 0.371 | 0.141 |
| kaggle | caries | 220 | 0.450 | 0.169 |
| kaggle | mouth_ulcer | 28 | 0.483 | 0.202 |
| kaggle | tooth_discoloration | 73 | 0.106 | 0.040 |
| kaggle | gingivitis | 25 | 0.028 | 0.009 |
| lesi | caries | 148 | 0.416 | 0.166 |
| lesi | calculus | 281 | 0.214 | 0.090 |
| lesi | mouth_ulcer | 13 | 0.792 | 0.307 |
| lesi | gingivitis | 101 | 0.224 | 0.081 |
| ods | caries | 85 | 0.349 | 0.198 |
| ods | calculus | 55 | 0.360 | 0.189 |
| ods | plaque | 121 | 0.382 | 0.232 |
| autooral | mouth_ulcer | 232 | 0.660 | 0.284 |
| oraltrid | mouth_ulcer | 26 | 0.771 | 0.412 |
| gingivitisseg | gingivitis | 219 | 0.452 | 0.231 |
| oral_diseases_2 | caries | 279 | 0.566 | 0.271 |
| oral_diseases_2 | calculus | 214 | 0.203 | 0.080 |
| oral_diseases_2 | hypodontia | 156 | 0.776 | 0.356 |
| oral_diseases_2 | mouth_ulcer | 280 | 0.844 | 0.467 |
| oral_diseases_2 | tooth_discoloration | 420 | 0.525 | 0.336 |
| oral_diseases_2 | gingivitis | 157 | 0.210 | 0.098 |
| dental_dataset | hypodontia | 90 | 0.390 | 0.157 |
| dental_dataset | tooth_discoloration | 444 | 0.851 | 0.452 |
| hypodontia | hypodontia | 11 | 0.697 | 0.268 |
| discoloration | tooth_discoloration | 2 | 0.003 | 0.002 |
| focused_calculus | calculus | 34 | 0.148 | 0.054 |
| focused_discoloration | tooth_discoloration | 58 | 0.546 | 0.411 |

## Annotation coverage

All 1,248 images have source-positive supervision. There is no documented
exhaustive negative certification. Source scopes are assumptions. For example,
Lesi has 122 images, with 272 calculus boxes, and 71 in-scope images without
a calculus box. Those 71 images have unknown calculus status. Oral Diseases 2
has 373 images and 158 calculus boxes, with 331 in-scope images lacking a
calculus box from that source. These counts cannot distinguish absence from
missing annotation.

There are 48 multi-source images, two excluded out-of-scope regions and no
same-class reference pairs with IoU >= 0.9. Standard YOLO evaluation does
not ignore excluded regions. Reference formats include 2,764 YOLO, 712 mask,
634 COCO and 26 polygon boxes. Masks and polygons are evaluated as enclosing
boxes. No source provided a verified exhaustive set of negatives for this
evaluation. AP measures agreement with available annotations and may penalize
valid unlabelled findings. Clinical sensitivity and specificity cannot be
inferred from this audit. Patient separation is unverified.

## Visual review

The local gallery contains 63 deterministic examples, three distinct images
per class and outcome when available, preferring source diversity. All seven
sheets were visually inspected. Green is the focused match, orange is an
unmatched prediction, red is a missed reference. Thin blue boxes are reference
boxes and thin amber boxes are other predictions. The gallery is local under
`ml/runs/detection/baseline_diagnostics/index.html` and is excluded from Git.

Some unmatched caries and calculus predictions lie on visibly abnormal
tooth surfaces or near reference boxes. The hypodontia examples include broad
boxes covering oral space. Discoloration and gingivitis references vary from
small tooth or gum regions to broad bands. Several plaque examples have poor
visibility or focus. These observations suggest annotation and geometry
uncertainty. They do not establish that an unmatched prediction is correct.

For example, sheet 1, row 2, column 2 shows an unmatched caries box near
another reference box on a dark tooth surface. Sheet 3, row 1, column 3 shows
a matched hypodontia box spanning a large soft-tissue region. Sheet 7,
row 3, column 2 shows a missed plaque reference on a visible deposit. These
are visual observations from the images, with no clinical adjudication.

## Reproduce

```powershell
$env:PYTHONPATH = "$PWD\ml\src"
ml\.venv\Scripts\python.exe -m aidl_ml.detection.evaluate --checkpoint ml\runs\detection\source_baseline\weights\best.pt --output ml\runs\detection\baseline_audit_eval --by-source --batch 4
ml\.venv\Scripts\python.exe -m aidl_ml.detection.diagnostics --checkpoint ml\runs\detection\source_baseline\weights\best.pt --output ml\runs\detection\baseline_diagnostics --examples 3
```

Use new output names when rerunning. The checkpoint and dataset are local.
The evaluation was performed on validation only.
