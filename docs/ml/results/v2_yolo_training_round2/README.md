# ToothPic V2 YOLO round 2 run records

This folder contains the numeric records for the 20-epoch screen, seed confirmations, final mosaic run, and one-time frozen-test evaluation documented in [the round report](../../DENTAL_V2_TRAINING_ROUND2.md).

- `run_metrics.json`: sanitized session and arm metadata, per-class validation box metrics, image-presence counts at each selected checkpoint, recipe settings, decisions, and dataset/code hashes. Local absolute paths and checkpoint commands are omitted.
- `epoch_metrics/*.csv`: original Ultralytics epoch-level training and validation metric rows for each completed arm, plus the partial CSV from the cancelled first control attempt.
- `frozen_test_box_metrics.json`: complete box-level frozen-test metrics and the default Ultralytics confusion matrix.
- `frozen_test_image_metrics.json`: positive-only and closed-world image-level metrics, including per-class counts.

There are 11 completed training arms across the matched screens, confirmations and final run. The first `v2_yolo_20ep_challenges_s42` attempt was cancelled before its control arm completed while loader settings were being optimized. It is retained in `run_metrics.json` with its partial epoch CSV and excluded from matched comparisons. The completed seed-42 screen is `v2_yolo_20ep_challenges_s42_fast`.

Weights, private dental images, image predictions, contact sheets, and raw training logs are not included. The report figures are in `../../figures/`.
