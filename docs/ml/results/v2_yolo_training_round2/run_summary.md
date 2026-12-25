# Exported V2 YOLO run summary

Generated from the local session records by `scripts/dental/export_v2_yolo_run_records.py`.
The full per-class metrics and recipe metadata are in `run_metrics.json`; epoch histories are in `epoch_metrics/`.

## Training arms

| Session | Seed | Arm | Status | Best epoch | Val AP50 | Val AP50-95 | Image macro F1 | Promoted |
|---|---:|---|---|---:|---:|---:|---:|---|
| v2_yolo_20ep_challenges_s42 | 42 | control-cross-negatives-20ep | aborted_before_arm_completion |  |  |  |  |  |
| v2_yolo_20ep_challenges_s42_fast | 42 | class-weighted-loss | completed | 20 | 0.4662 | 0.2807 | 0.6682 | False |
| v2_yolo_20ep_challenges_s42_fast | 42 | control-cross-negatives-20ep | completed | 20 | 0.4691 | 0.2727 | 0.6780 | True |
| v2_yolo_20ep_challenges_s42_fast | 42 | cosine-schedule | completed | 20 | 0.4706 | 0.2833 | 0.6899 | True |
| v2_yolo_20ep_challenges_s42_fast | 42 | mosaic-025 | completed | 20 | 0.4731 | 0.2827 | 0.7025 | False |
| v2_yolo_confirmation_s43 | 43 | control-cross-negatives-20ep | completed | 20 | 0.4749 | 0.2815 | 0.6866 | True |
| v2_yolo_confirmation_s43 | 43 | cosine-schedule | completed | 20 | 0.4713 | 0.2876 | 0.6828 | False |
| v2_yolo_confirmation_s44 | 44 | control-cross-negatives-20ep | completed | 20 | 0.4572 | 0.2692 | 0.6900 | True |
| v2_yolo_confirmation_s44 | 44 | cosine-schedule | completed | 19 | 0.4541 | 0.2702 | 0.6941 | False |
| v2_yolo_mosaic_s43 | 43 | mosaic-025 | completed | 20 | 0.4763 | 0.2882 | 0.7105 | True |
| v2_yolo_mosaic_s44 | 44 | mosaic-025 | completed | 20 | 0.4590 | 0.2772 | 0.7004 | True |
| v2_yolo_final_mosaic_s42 | 42 | final-mosaic-100ep | completed | 56 | 0.5021 | 0.2992 | 0.7065 | True |

## Frozen test

Box AP50: 0.47046504187073124; box AP50-95: 0.26194723716232154.
Closed-world image macro F1: 0.7300881667178496.
See `frozen_test_box_metrics.json` and `frozen_test_image_metrics.json` for per-class counts.

## Sessions

| Session | Status | Seed |
|---|---|---:|
| v2_yolo_20ep_challenges_s42 | cancelled_for_loader_optimization | 42 |
| v2_yolo_20ep_challenges_s42_fast | screen_complete_confirmation_pending | 42 |
| v2_yolo_confirmation_s43 | screen_complete_confirmation_pending | 43 |
| v2_yolo_confirmation_s44 | screen_complete_confirmation_pending | 44 |
| v2_yolo_mosaic_s43 | screen_complete_confirmation_pending | 43 |
| v2_yolo_mosaic_s44 | screen_complete_confirmation_pending | 44 |
| v2_yolo_final_mosaic_s42 | completed | 42 |
