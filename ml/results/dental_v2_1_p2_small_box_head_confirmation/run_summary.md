# Exported V2 YOLO run summary

Generated from the local session records by `scripts/dental/export_v2_yolo_run_records.py`.
The full per-class metrics and recipe metadata are in `run_metrics.json`; epoch histories are in `epoch_metrics/`.
Source-positive slice TP/FP/FN diagnostics are in `per_source_class_metrics.csv`; those slices do not contain source-negative-only images and are not held-source benchmarks.

## Training arms

| Session | Recipe profile | Seed | Arm | Status | Best epoch | Val AP50 | Val AP50-95 | Image macro F1 | Promoted |
|---|---|---:|---|---|---:|---:|---:|---:|---|
| v2_1_p2_small_box_head_s42_b16 | v2_1_soft_dfl_mosaic_20ep | 42 | exact-dfl-mosaic-control | completed | 20 | 0.5007 | 0.2950 | 0.6967 | True |
| v2_1_p2_small_box_head_s42_b16 | v2_1_soft_dfl_mosaic_20ep | 42 | yolo11s-p2-small-box-head | completed | 20 | 0.4971 | 0.2934 | 0.7195 | False |
| v2_1_p2_small_box_head_s43_b16 | v2_1_soft_dfl_mosaic_20ep | 43 | exact-dfl-mosaic-control | completed | 20 | 0.4767 | 0.2864 | 0.6937 | True |
| v2_1_p2_small_box_head_s43_b16 | v2_1_soft_dfl_mosaic_20ep | 43 | yolo11s-p2-small-box-head | completed | 20 | 0.4891 | 0.2868 | 0.7113 | False |
| v2_1_p2_small_box_head_s44_b16 | v2_1_soft_dfl_mosaic_20ep | 44 | exact-dfl-mosaic-control | completed | 20 | 0.4884 | 0.2957 | 0.6962 | True |
| v2_1_p2_small_box_head_s44_b16 | v2_1_soft_dfl_mosaic_20ep | 44 | yolo11s-p2-small-box-head | completed | 20 | 0.4880 | 0.2950 | 0.7237 | False |

## Frozen test

No frozen-test evaluation was supplied to this export.

## Sessions

| Session | Status | Seed |
|---|---|---:|
| v2_1_p2_small_box_head_s42_b16 | screen_complete_confirmation_pending | 42 |
| v2_1_p2_small_box_head_s43_b16 | screen_complete_confirmation_pending | 43 |
| v2_1_p2_small_box_head_s44_b16 | screen_complete_confirmation_pending | 44 |
