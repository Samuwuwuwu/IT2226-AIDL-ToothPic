# Exported V2 YOLO run summary

Generated from the local session records by `scripts/dental/export_v2_yolo_run_records.py`.
The full per-class metrics and recipe metadata are in `run_metrics.json`; epoch histories are in `epoch_metrics/`.
Source-positive slice TP/FP/FN diagnostics are in `per_source_class_metrics.csv`; those slices do not contain source-negative-only images and are not held-source benchmarks.

## Training arms

| Session | Recipe profile | Seed | Arm | Status | Best epoch | Val AP50 | Val AP50-95 | Image macro F1 | Promoted |
|---|---|---:|---|---|---:|---:|---:|---:|---|
| v2_1_stronger_appearance_augmentation_s42 | v2_1_soft_dfl_mosaic_20ep | 42 | exact-dfl-mosaic-control | completed | 20 | 0.5007 | 0.2950 | 0.6967 | True |
| v2_1_stronger_appearance_augmentation_s42 | v2_1_soft_dfl_mosaic_20ep | 42 | stronger-camera-appearance-jitter | completed | 20 | 0.4903 | 0.2923 | 0.6852 | False |
| v2_1_stronger_appearance_confirmation_s43 | v2_1_soft_dfl_mosaic_20ep | 43 | exact-dfl-mosaic-control | completed | 20 | 0.4767 | 0.2864 | 0.6937 | True |
| v2_1_stronger_appearance_confirmation_s43 | v2_1_soft_dfl_mosaic_20ep | 43 | stronger-camera-appearance-jitter | completed | 20 | 0.4743 | 0.2875 | 0.6971 | False |
| v2_1_stronger_appearance_confirmation_s44 | v2_1_soft_dfl_mosaic_20ep | 44 | exact-dfl-mosaic-control | completed | 20 | 0.4884 | 0.2957 | 0.6962 | True |
| v2_1_stronger_appearance_confirmation_s44 | v2_1_soft_dfl_mosaic_20ep | 44 | stronger-camera-appearance-jitter | completed | 20 | 0.5087 | 0.3072 | 0.7218 | True |

## Matched-seed confirmation

The `Promoted` column above records a session-level screen decision. It is
provisional when a challenger has multiple paired seeds; use these aggregate
rows for the final comparison.

| Arm | Seeds | Control mean AP50-95 | Challenger mean AP50-95 | Paired delta mean | Paired delta sample SD | Positive seeds |
|---|---|---:|---:|---:|---:|---:|
| stronger-camera-appearance-jitter | 42;43;44 | 0.29238 | 0.29564 | +0.00327 | 0.00731 | 2/3 |

### Per-class paired AP50-95 deltas

| Arm | Class | Seeds | Mean delta | Sample SD | Positive seeds |
|---|---|---:|---:|---:|---:|
| stronger-camera-appearance-jitter | calculus | 42;43;44 | +0.00497 | 0.01197 | 2/3 |
| stronger-camera-appearance-jitter | caries | 42;43;44 | +0.02859 | 0.01473 | 3/3 |
| stronger-camera-appearance-jitter | gingivitis | 42;43;44 | -0.00328 | 0.00757 | 1/3 |
| stronger-camera-appearance-jitter | hypodontia | 42;43;44 | +0.01540 | 0.02603 | 2/3 |
| stronger-camera-appearance-jitter | mouth_ulcer | 42;43;44 | +0.00613 | 0.00174 | 3/3 |
| stronger-camera-appearance-jitter | tooth_discoloration | 42;43;44 | -0.02564 | 0.01033 | 0/3 |

## Frozen test

No frozen-test evaluation was supplied to this export.

## Sessions

| Session | Status | Seed |
|---|---|---:|
| v2_1_stronger_appearance_augmentation_s42 | screen_complete_confirmation_pending | 42 |
| v2_1_stronger_appearance_confirmation_s43 | screen_complete_confirmation_pending | 43 |
| v2_1_stronger_appearance_confirmation_s44 | screen_complete_confirmation_pending | 44 |
