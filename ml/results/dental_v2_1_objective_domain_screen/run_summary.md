# Exported V2 YOLO run summary

Generated from the local session records by `scripts/dental/export_v2_yolo_run_records.py`.
The full per-class metrics and recipe metadata are in `run_metrics.json`; epoch histories are in `epoch_metrics/`.

## Training arms

| Session | Recipe profile | Seed | Arm | Status | Best epoch | Val AP50 | Val AP50-95 | Image macro F1 | Promoted |
|---|---|---:|---|---|---:|---:|---:|---:|---|
| v2_1_objective_domain_s42 | v2_1_soft_dfl_mosaic_20ep | 42 | deterministic-clahe-end-to-end | completed | 20 | 0.4558 | 0.2660 | 0.6929 | False |
| v2_1_objective_domain_s42 | v2_1_soft_dfl_mosaic_20ep | 42 | exact-dfl-mosaic-control | completed | 20 | 0.5007 | 0.2950 | 0.6967 | True |
| v2_1_objective_domain_s42 | v2_1_soft_dfl_mosaic_20ep | 42 | mixstyle-mild | completed | 20 | 0.4868 | 0.2930 | 0.7063 | False |
| v2_1_objective_domain_s42 | v2_1_soft_dfl_mosaic_20ep | 42 | mixstyle-strong | completed | 20 | 0.4721 | 0.2828 | 0.6938 | False |
| v2_1_objective_domain_s42 | v2_1_soft_dfl_mosaic_20ep | 42 | quality-focal-loss | completed | 20 | 0.4104 | 0.2481 | 0.6628 | False |
| v2_1_objective_domain_s42 | v2_1_soft_dfl_mosaic_20ep | 42 | stochastic-clahe-training-only | completed | 20 | 0.4749 | 0.2809 | 0.7190 | False |
| v2_1_objective_domain_s42 | v2_1_soft_dfl_mosaic_20ep | 42 | varifocal-loss | completed | 20 | 0.4017 | 0.2377 | 0.6244 | False |
| v2_1_objective_domain_s42 | v2_1_soft_dfl_mosaic_20ep | 42 | wiou-v3-exact-dfl | completed | 20 | 0.2977 | 0.1671 | 0.4709 | False |

## Frozen test

No frozen-test evaluation was supplied to this export.

## Sessions

| Session | Status | Seed |
|---|---|---:|
| v2_1_objective_domain_s42 | screen_complete_confirmation_pending | 42 |
