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
ml\.venv\Scripts\python.exe -m aidl_ml.detection.train --model ml\checkpoints\yolo11\yolo11s.pt --name canonical_yolo11s --device 0
```

The default uses the partial-label loss, seed 42 and training-only geometric
augmentation. School teacher boxes are included in training only. Use `--device cpu` for CPU execution. Choose a fresh run name for
each experiment. Training records the manifest hash and writes a provenance
sidecar beside each final `best.pt` and `last.pt` checkpoint.

## Evaluate

```powershell
ml\.venv\Scripts\python.exe -m aidl_ml.detection.evaluate --checkpoint ml\runs\detection\canonical_yolo11s\weights\best.pt --output ml\runs\detection\canonical_yolo11s_val
```

The evaluator checks checkpoint provenance and the frozen dataset. Box metrics
measure agreement with the available boxes. Image-level recall and unknown
counts are reported separately. Missing annotations are unknown, so image-level
precision and F1 remain unset. Use validation for model selection. After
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
