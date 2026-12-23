# Dental detection training

The [canonical dental dataset](data/DENTAL_CANONICAL.md) is the official
training and evaluation population. Its manifest is frozen by the
[dataset lock](data/dental_canonical_v1.lock.json). Previous detector runs used
superseded populations and are ineligible for official evaluation or Scan.
Their metrics and run metadata remain available in `ml/results/` and
`ml/runs/detection/` for historical provenance. Their weights were removed.

## Verify and train

Run from the repository root with the ML environment installed. The commands
below are examples. No training has been performed as part of freezing the data.

```powershell
$env:PYTHONPATH = "$PWD\ml\src"
ml\.venv\Scripts\python.exe -B scripts\build_dental_dataset.py --verify
ml\.venv\Scripts\python.exe -m aidl_ml.detection.train --mode standard --model ml\checkpoints\yolo11\yolo11s.pt --name canonical_yolo11s_new --device 0
```

The command uses standard loss, seed 42 and training-only geometric
augmentation. The CLI defaults to standard loss when `--mode` is omitted.
School teacher boxes are included in training only. Use `--device cpu` for CPU execution. Choose a fresh run name for
each experiment. Training records the manifest hash and writes a provenance
sidecar beside each final `best.pt` and `last.pt` checkpoint.

## Evaluate

```powershell
ml\.venv\Scripts\python.exe -m aidl_ml.detection.evaluate --checkpoint ml\runs\detection\canonical_yolo11s\weights\best.pt --output ml\runs\detection\canonical_yolo11s_val
```

The evaluator checks checkpoint provenance and the frozen dataset. Box metrics
measure agreement with the available boxes. Image-level recall and unknown
counts are reported separately. Missing annotations are unknown, so image-level
precision and F1 remain unset in the positive-only report. The separate
`image_level_closed_world_proxy` treats every unlabelled class as absent and
reports F1 for comparison. It can count real unlabelled findings as errors.
Box F1 uses the Ultralytics validation operating point. Use validation for model selection. After
selection, add `--split test --confirm-final-test` and use a new output path for
the final test.

`--by-source` reports image subsets with exported boxes from each source. Its
class scope comes from that source's exported boxes in the selected split.
Box evaluation uses the merged labels on those images. The report records the
scope and any requested sources without boxes in the split.

## Scan

Copy the selected checkpoint and its matching `best.provenance.json` to
`ml/checkpoints/toothpic_detector/`, or set `TOOTHPIC_DETECTOR_CHECKPOINT` to the
checkpoint path with its sidecar alongside it. Set `TOOTHPIC_ML_PYTHON` when the
ML interpreter is outside `ml/.venv`. `TOOTHPIC_DETECTOR_DEVICE` defaults to
`cpu` and may be set to `0` for CUDA.

Scan loads the checkpoint in the separate ML worker. Input is limited to JPEG,
PNG or WebP, 10 MiB and 25 million pixels. Scores are uncalibrated. An empty
result does not establish oral health. The app does not save the photo or send
it to the conversation provider.

## Current controlled runs

The two completed YOLO11s runs use the official manifest
`b897a7b5e246d9c770d73f909e5314493a9a6df2abde52fac5f256878c096cb4`, seed 42,
50 epochs, batch 8 and 640px images. Their epoch metrics and configurations
are in `ml/runs/detection/canonical_yolo11s_baseline/` and
`ml/runs/detection/canonical_yolo11s_standard/`.

| Validation metric | Partial loss | Standard loss |
| --- | ---: | ---: |
| Box mAP50 | 0.169 | 0.331 |
| Box mAP50-95 | 0.077 | 0.150 |
| Image micro recall at 0.25 | 0.677 | 0.611 |

The standard-loss checkpoint from epoch 44 was selected using validation
box mAP50-95. It improved AP50 for all seven classes and had lower image recall
at the fixed threshold. The selected checkpoint SHA-256 is
`00eac1b5e445f2e15e1447c8b0d4569a6b89bf3411c5bcf93768e1d190ff1446`.
Validation reports are in the corresponding `_val` directories. Positive-only
labels limit interpretation of false positives and image-level precision.

## Final test

The selected checkpoint was evaluated once on the frozen test split. Box mAP50
was 0.289 and mAP50-95 was 0.127. Image micro recall at confidence 0.25 was
0.596. The [test report](../ml/runs/detection/canonical_yolo11s_standard_test/metrics.json)
contains the full metrics and checkpoint hashes.

| Class | Validation AP50 | Test AP50 | Test image recall |
| --- | ---: | ---: | ---: |
| Caries | 0.344 | 0.312 | 0.643 |
| Calculus | 0.159 | 0.109 | 0.181 |
| Hypodontia | 0.149 | 0.221 | 0.471 |
| Mouth ulcer | 0.548 | 0.523 | 0.849 |
| Tooth discoloration | 0.411 | 0.191 | 0.537 |
| Gingivitis | 0.315 | 0.359 | 0.764 |
| Plaque | 0.389 | 0.308 | 0.759 |

The [epoch chart](../ml/results/canonical_yolo11s_comparison.png) can be regenerated
with `ml\.venv\Scripts\python.exe -B scripts\dental\plot_dental_training.py`.
Scan uses the selected checkpoint and its provenance sidecar in
`ml/checkpoints/toothpic_detector/`. The model remains experimental. Its scores
are uncalibrated and the results do not establish clinical performance.

## Investigation

The [validation metric snapshot](../ml/results/dental_metric_snapshot/image_recall.png)
shows image-level recall at confidence 0.25. The
[box confusion matrix](../ml/results/dental_metric_snapshot/box_confusion.png)
and [box metrics](../ml/results/dental_metric_snapshot/box_metrics.png) describe
localization and class agreement. Image-level precision and F1 are unavailable
because unlabelled classes are unknown. The snapshot uses saved validation
metrics without running inference. Regenerate it with
`ml\.venv\Scripts\python.exe -B scripts\dental\plot_dental_metric_snapshot.py`

The [validation prediction review](ml/CANONICAL_VISUAL_REVIEW.md) includes
contact sheets, source-level counts and examples of box disagreement. It uses
the selected checkpoint on validation only.

The [quality experiments](ml/DENTAL_SOURCE_QUALITY.md) compare source geometry,
label coverage, class sampling and input resolution on the fixed validation split.

The [box consistency audit](data/DENTAL_BOX_CONSISTENCY.md) compares aligned
source geometry and records a training-only repair preview. The frozen
population and the reported scores are unchanged.

- 8,076 of 8,889 training photos have one labeled class. Partial loss masks
  negative feedback for absent classes. Standard loss improved box AP50 for
  every class and reduced image recall at confidence 0.25.
- Calculus has 43 ODS training photos and 145 validation photos. At the
  standard model's epoch-28 checkpoint, only 1 of 185 ODS calculus boxes
  matched at confidence 0.25 and IoU 0.5. ODS validation boxes also cover
  substantially larger normalized regions than `dental_dataset` boxes.
- Of 605 hypodontia training photos, 532 have unverified preprocessing.
  Validation has 22 positive photos and 33 boxes. The epoch-28 audit matched
  3 boxes at the same operating point.
- At epoch 28, discoloration hit 30 of 42 positive validation photos and
  matched 156 of 353 boxes. Class presence and box agreement can diverge.
  The [interim audit](../ml/runs/detection/canonical_yolo11s_standard/validation_error_audit.json)
  records source counts and unmatched predictions. Unlabelled findings can
  produce unmatched predictions, so their correctness remains unknown.
