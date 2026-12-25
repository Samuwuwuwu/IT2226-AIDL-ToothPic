# ToothPic V2 YOLO challenge screen

- Seed: 42. One-seed screening results; not a final statistical promotion.
- Model: pretrained YOLO11s, 640px, batch 8, NVIDIA RTX 3060.
- Frozen V2 manifest SHA-256: b8b1e0d53068c29ff9cf2ee1a1e112b916a21895f6ddccabe7d557a78f43a044.
- Split: 2,895 train / 354 validation / 355 test images. The orchestrator did not evaluate test.
- Six active classes; plaque is excluded because the V2 training set has no plaque positives.
- Validation-only run. Dataset labels, official split, and test population were not changed.

## Challenge arm scores

Screen selection used the training results.csv validation mAP50-95 metric. The promotion margin was +0.010 absolute over the current champion.

| Arm | Epochs | Best epoch | Validation mAP50-95 | Delta vs baseline | Promoted |
|---|---:|---:|---:|---:|---|
| champion-six-class-baseline | 10 | 10 | 0.20130 | +0.00000 | yes |
| cross-class-negatives | 10 | 10 | 0.25773 | +0.05643 | yes |
| family-balanced-sampling | 10 | 10 | 0.25398 | +0.05268 | no |
| clahe | 10 | 10 | 0.26495 | +0.06365 | no |
| illumination-normalization | 10 | 10 | 0.24754 | +0.04624 | no |
| perspective-warp | 10 | 10 | 0.22823 | +0.02693 | no |
| box-loss-emphasis | 10 | 10 | 0.24588 | +0.04458 | no |
| dfl-loss-emphasis | 10 | 10 | 0.25423 | +0.05293 | no |
| longer-training | 50 | 48 | 0.28395 | +0.08265 | yes |

## What changed the score

- Baseline, 10 epochs: **0.20130**.
- Cross-class closed-world negatives, 10 epochs: **0.25773** (+0.05643 absolute).
- Same cross-class-negative recipe, 50-epoch schedule: **0.28395** in the orchestrator's epoch-selection metric; best checkpoint was epoch 48 (+0.02622 over the 10-epoch cross-negative arm, +0.08265 over baseline).
- This is a single-seed screen. The long schedule is a promising candidate, not a multi-seed result.
- Family sampling, CLAHE, and DFL emphasis were close in seed 42 but did not clear the fixed +0.010 promotion margin. Illumination normalization and perspective warp did not help this run.

## Final selected checkpoint: class metrics

| Class | Precision | Recall | AP50 | AP50-95 | Reference boxes |
|---|---:|---:|---:|---:|---:|
| caries | 0.582 | 0.702 | 0.731 | 0.464 | 124 |
| calculus | 0.535 | 0.652 | 0.592 | 0.427 | 247 |
| hypodontia | 0.317 | 0.179 | 0.136 | 0.083 | 28 |
| mouth_ulcer | 0.621 | 0.494 | 0.508 | 0.236 | 245 |
| tooth_discoloration | 0.485 | 0.315 | 0.438 | 0.263 | 149 |
| gingivitis | 0.592 | 0.398 | 0.448 | 0.238 | 284 |

Standalone final validation on the selected checkpoint reported mAP50 **0.47566** and mAP50-95 **0.28506**. The training-history selection value is **0.28395**; this small difference is from the separate final validation pass.

## Image-level presence and visual error bank

- Image-level macro F1 at confidence 0.25: **0.721** over the 354 validation images. Under this ablation, the six-class cross-condition closed-world rule treats non-target conditions as negatives; this is not directly comparable to the older normal-controls-only F1.
- Error bank: validation split, confidence 0.25, IoU 0.50. It records TP/FP/FN counts and contact sheets for each active class.
- Visual spot-check: hypodontia sheets contain dense, overlapping tooth/gap targets; discoloration false positives include broad tooth-row annotations and varied source imagery. These remain annotation/target-geometry problems, not something extra epochs alone can repair.

## Files

- session.json: full recipes, hashes, run commands, scores, per-class metrics, and outcomes.
- screen_results.png: challenge-arm and final per-class charts.
- final_validation/class_metrics.json: selected-checkpoint class metrics.
- final_validation/error_bank/error_bank.json and JPEGs: validation errors with overlays.
- Each runs/<arm>_s42/ directory includes results.csv, results.png, weights, and experiment metadata.

No test metrics are reported. Seeds 43 and 44 are still needed before claiming the long-schedule gain is reproducible.
