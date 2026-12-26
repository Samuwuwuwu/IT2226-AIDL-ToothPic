# Exported V2 YOLO run summary

Generated from the local session records by `scripts/dental/export_v2_yolo_run_records.py`.
The full per-class metrics and recipe metadata are in `run_metrics.json`; epoch histories are in `epoch_metrics/`.

## Training arms

| Session | Recipe profile | Seed | Arm | Status | Best epoch | Val AP50 | Val AP50-95 | Image macro F1 | Promoted |
|---|---|---:|---|---|---:|---:|---:|---:|---|
| v2_1_followup_localization_s42 | v2_1_soft_dfl_mosaic_20ep | 42 | box-guided-zoom-p025 | completed | 20 | 0.4845 | 0.2950 | 0.7067 | False |
| v2_1_followup_localization_s42 | v2_1_soft_dfl_mosaic_20ep | 42 | capped-box-size-weight | completed | 20 | 0.5007 | 0.2950 | 0.6967 | False |
| v2_1_followup_localization_s42 | v2_1_soft_dfl_mosaic_20ep | 42 | exact-dfl-mosaic-control | completed | 20 | 0.5007 | 0.2950 | 0.6967 | True |
| v2_1_followup_localization_s42 | v2_1_soft_dfl_mosaic_20ep | 42 | mixstyle-mild-confirmation | completed | 20 | 0.4868 | 0.2930 | 0.7063 | False |
| v2_1_followup_localization_s42 | v2_1_soft_dfl_mosaic_20ep | 42 | wiou-v3-shape-fixed | completed | 20 | 0.4803 | 0.2879 | 0.7052 | False |

## Frozen test

No frozen-test evaluation was supplied to this export.

## Sessions

| Session | Status | Seed |
|---|---|---:|
| v2_1_followup_localization_s42 | screen_complete_confirmation_pending | 42 |
