# Exported V2 YOLO run summary

Generated from the local session records by `scripts/dental/export_v2_yolo_run_records.py`.
The full per-class metrics and recipe metadata are in `run_metrics.json`; epoch histories are in `epoch_metrics/`.

## Training arms

| Session | Recipe profile | Seed | Arm | Status | Best epoch | Val AP50 | Val AP50-95 | Image macro F1 | Promoted |
|---|---|---:|---|---|---:|---:|---:|---:|---|
| v2_1_soft_dfl_mosaic_s42_r2 | v2_1_soft_dfl_mosaic_20ep | 42 | exact-dfl-mosaic-control | completed | 20 | 0.5007 | 0.2950 | 0.6967 | True |
| v2_1_soft_dfl_mosaic_s42_r2 | v2_1_soft_dfl_mosaic_20ep | 42 | soft-dfl-05bin-mosaic | completed | 20 | 0.4955 | 0.2962 | 0.7102 | True |
| v2_1_soft_dfl_mosaic_s42_r2 | v2_1_soft_dfl_mosaic_20ep | 42 | soft-dfl-10bin-mosaic | completed | 20 | 0.4877 | 0.2851 | 0.6975 | False |

## Frozen test

No frozen-test evaluation was supplied to this export.

## Sessions

| Session | Status | Seed |
|---|---|---:|
| v2_1_soft_dfl_mosaic_s42_r2 | screen_complete_confirmation_pending | 42 |
