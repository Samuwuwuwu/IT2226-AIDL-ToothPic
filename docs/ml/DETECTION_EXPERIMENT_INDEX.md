# Dental detector experiment index

Use this page before starting another detector run. Match the dataset manifest,
resolved recipe, seed and training length before calling two runs comparable.
Names like `cross-class-negatives` are not enough: V2 and pseudo-free V2.1 are
different training populations.

## Latest completed screen

| Question | Dataset and recipe | Arms | Status |
|---|---|---|---|
| Does stronger appearance augmentation help beyond seed noise? | V2.1, manifest `c2e40ea6baaccaab73b5aeaad2d7d423add9d8b3556a4d1e6611b41c1ed35d68`; matched 20-epoch mosaic recipe; seeds 42-44; validation only | Exact-DFL mosaic control vs stronger HSV augmentation (h=.02, s=.35, v=.25) | Three matched seeds complete. Mean AP50-95 delta +0.00327 +/- 0.00731; not promoted. No test evaluation. |

The separate negative-policy and sampler ablation has completed. Its report is at
[`ml/results/dental_v2_1_failure_mode_ablation/README.md`](../../ml/results/dental_v2_1_failure_mode_ablation/README.md)
Image-level metrics were recomputed on the same population for every arm; the
trainer's logged F1 denominator changes when the negative policy changes. The
test split was not used for selection.

For stronger HSV, the seed-paired AP50-95 deltas were -0.00268, +0.00105 and
+0.01143. The paired sample SD is 0.00731, so the apparent seed-44 win does not
survive aggregation. Closed-world image macro-F1 deltas were -0.01148, +0.00340
and +0.02568 (mean +0.00587, SD 0.01871). Neither result supports promotion.
The earlier mild HSV screen (h=.01, s=.20, v=.15) scored 0.28804 vs 0.29496
control and reduced image macro-F1 from 0.69667 to 0.67864 in its one-seed
screen. Full per-class CSVs, logs and contact sheets are in the three local
run folders under `ml/runs/detection/v2_1_*appearance*`.

| Class | Mean paired AP50-95 delta | Sample SD | Seed deltas |
|---|---:|---:|---|
| Caries | +0.02859 | 0.01473 | +0.01177, +0.03920, +0.03481 |
| Calculus | +0.00497 | 0.01197 | -0.00885, +0.01205, +0.01170 |
| Hypodontia | +0.01540 | 0.02603 | +0.01586, -0.01087, +0.04119 |
| Mouth ulcer | +0.00613 | 0.00174 | +0.00812, +0.00532, +0.00494 |
| Tooth discoloration | -0.02564 | 0.01033 | -0.03219, -0.03099, -0.01374 |
| Gingivitis | -0.00328 | 0.00757 | -0.00856, -0.00667, +0.00539 |

Appearance changes are not a universal win. Caries improved in all three seeds,
ulcer improved consistently but modestly, and discoloration regressed in all
three. Keep the strong-HSV recipe available as a class-tradeoff challenger; do
not replace the V2.1 control with it.

## Completed V2.1 negative-policy and sampling ablation

The fresh control completed at validation mAP50-95 **0.2950** (best epoch 20).
The positive-only challenger completed at **0.2633** (best epoch 20), so it was
not promoted. The class-by-source sampler completed at **0.2811**, also below
control.

The positive-only challenger lowered per-class AP50-95 in all six classes
relative to this control: caries **-0.042**, calculus **-0.063**, hypodontia
**-0.014**, ulcer **-0.006**, discoloration **-0.048**, and gingivitis
**-0.023**. This matches the direction of the earlier V2 screen. On the same
closed-world validation population, image-level macro F1 was 0.709 for control,
0.621 for positive-only and 0.680 for source-balanced sampling.

The class-by-source sampler finished at **0.2811**, also below the control by
0.0137. Its AP50-95 changes were caries **+0.015**, calculus **-0.015**,
hypodontia **-0.023**, ulcer **-0.015**, discoloration **-0.011**, and
gingivitis **-0.032**. It did not help the classes it was meant to rebalance,
so it is rejected at this screen and does not need seed confirmation.

Same-checkpoint image scoring at confidence 0.25 on the identical validation
rows also shows the tradeoff: closed-world macro F1 was **0.709** for the
control, **0.621** for positive-only, and **0.680** for source-balanced
sampling. Under the narrower source-scoped population (positives plus 36
all-zero controls), the scores were **0.808**, **0.890**, and **0.780**. The
positive-only model's higher source-scoped score does not carry over to the
user-selected closed-world task; most extra calls land on disease images
outside the annotated class scope.

The sampler arm is the same V2.1 method already specified in the queued plan
[`dental_v2_1_source_class_balanced_sampling.yaml`](../../ml/configs/dental_v2_1_source_class_balanced_sampling.yaml).
That plan had not run before this session. Treat this combined-session arm as
its execution; do not launch the queued plan as a second copy.

## Previous test of the same ideas

| Run | Dataset | Screen | Validation box mAP50-95 | Finding |
|---|---|---:|---:|---|
| `ml/runs/detection/v2_yolo_challenges_20261224_overnight/session.json` | V2, manifest `b8b1e0d53068c29ff9cf2ee1a1e112b916a21895f6ddccabe7d557a78f43a044`; school teacher boxes still present in training | 10 epochs | positive-class-only: **0.2013**; cross-class negatives: **0.2577**; family-balanced sampling: **0.2540** | Cross-class negatives beat positive-only by 0.0564 mAP. Plain family balancing was 0.0038 below cross-class negatives. These were one-seed screens, not confirmed results. The image-level F1 values from these arms have different denominators and must not be compared. |
| `ml/runs/detection/v2_yolo_final_mosaic_s42/session.json` | Same V2 manifest | 100-epoch cap; stopped at 76; best epoch 56 | **0.2992** | YOLO11s, 640px, batch 16, AdamW, mosaic 0.25 closed for the last 5 epochs; mAP50 was 0.5021. One seed, V2 still included school teacher boxes. This is not a V2.1 result. |

The current V2.1 screen is not a new hypothesis. It checks transfer of the old
negative-policy result after teacher-box removal and uses a different sampler:
class-by-source family balancing rather than plain family balancing. Keep the
V2 and V2.1 results separate because their manifests differ.

The V2.1 control's 20-epoch score (**0.2950**) is 0.0042 below the old V2
100-cap run's best score (**0.2992** at epoch 56). The validation split is the
same, but the training populations differ, so this is only a cross-version
signal: removing school teacher boxes did not cause an obvious validation-box
AP collapse in the short control run.

## Other tracked experiment groups

| Study | Question | Record |
|---|---|---|
| V2 schedule and class-weight screens | Mosaic, cosine schedule, longer training and loss weighting | [`DENTAL_V2_TRAINING_ROUND2.md`](DENTAL_V2_TRAINING_ROUND2.md) and [`V2 YOLO run records`](../../ml/results/v2_yolo_training_round2/README.md) |
| Matched soft-DFL | Does smoothing the box-distance targets help with the promoted mosaic recipe? | [`DETECTION_EXPERIMENT_RECIPES.md`](DETECTION_EXPERIMENT_RECIPES.md), plan [`dental_v2_1_soft_dfl.yaml`](../../ml/configs/dental_v2_1_soft_dfl.yaml), local run `ml/runs/detection/v2_1_soft_dfl_mosaic_s42_r2/` |
| Loss and domain | QFL/VFL, WIoU v3, deterministic/stochastic CLAHE, mild/strong MixStyle | Plan [`dental_v2_1_next_study.yaml`](../../ml/configs/dental_v2_1_next_study.yaml), local run `ml/runs/detection/v2_1_objective_domain_s42/` |
| Appearance augmentation | Mild and stronger HSV augmentation, matched seeds 42-44 | [`appearance run summary`](../../ml/results/dental_v2_1_appearance_augmentation/run_summary.md) and paired CSVs in `ml/results/dental_v2_1_appearance_augmentation/` |
| Localization | Box-size weighting, box-guided zoom, WIoU and zoom placement/family confirmation | Sessions `ml/runs/detection/v2_1_followup_localization_s42/`, `ml/runs/detection/v2_1_zoom_placement_s42/` through `_s44/`, and `ml/results/dental_v2_1_zoom_native_resolution/` |
| Small-object head | P2 head against the matched control across seeds 42-44 | Sessions `ml/runs/detection/v2_1_p2_small_box_head_s42_b16/` through `_s44_b16/` |
| Source geometry and mask conversion | Source/class IoU overlap, annotation box scale, polygon/mask fill, and narrow-neck candidate probe | [`v2_1_localization_source_audit/summary.md`](../../ml/runs/detection/v2_1_localization_source_audit/summary.md) and [`v2_1_geometry_conversion_audit/summary.md`](../../ml/runs/detection/v2_1_geometry_conversion_audit/summary.md) (local ignored run artifacts) |
| V1 source and failure studies | Source-held recognition, class-source confounding, source sampling, missing-label and healthy-control pilots | [`DENTAL_FAILURE_MAP.md`](DENTAL_FAILURE_MAP.md), [`DENTAL_SOURCE_QUALITY.md`](DENTAL_SOURCE_QUALITY.md); V1 findings are not direct V2.1 detector results |

The local `ml/runs/` folders retain full provenance and checkpoints but are not
Git artifacts. Export small metadata-only reports with
[`export_v2_yolo_run_records.py`](../../scripts/dental/export_v2_yolo_run_records.py)
when a study is ready to share. Do not copy weights or private images into the
index.
