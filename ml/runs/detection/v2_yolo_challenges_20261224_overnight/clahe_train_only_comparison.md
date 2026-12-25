# Train-only CLAHE follow-up

## Controlled setup

- Same parent recipe as the original CLAHE challenger: cross-class negatives, family sampling off, box gain 7.5, DFL gain 1.5, perspective 0.
- Same pretrained YOLO11s, seed 42, frozen split, 640px, batch 8, 10 epochs, and standard YOLO train-time geometry.
- CLAHE applies to training images only. Validation is raw. Test was not evaluated.
- This is a separate follow-up arm; it does not alter the original session ledger or original CLAHE results.

## Result versus the raw-validation parent

![Raw-validation overall and per-class comparison](clahe_train_only_comparison.svg)

| Recipe | Raw-validation mAP50 | Raw-validation mAP50-95 | Delta mAP50-95 | Image macro F1 at 0.25 | Delta macro F1 |
|---|---:|---:|---:|---:|---:|
| Cross-class negatives | 0.44596 | 0.26094 | — | 0.67681 | — |
| CLAHE training only | 0.41551 | 0.24835 | -0.01259 | 0.62498 | -0.05183 |

The train-only CLAHE arm is lower overall by 0.01259 AP50-95 in this seed. It does not clear the original screen promotion margin.

## Detector metrics by class

| Class | P | R | AP50 | AP50-95 | ΔP | ΔR | ΔAP50 | ΔAP50-95 | Boxes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| caries | 0.600 | 0.629 | 0.600 | 0.385 | +0.073 | -0.064 | -0.005 | -0.020 | 124 |
| calculus | 0.611 | 0.471 | 0.563 | 0.400 | +0.014 | -0.047 | -0.020 | +0.004 | 247 |
| hypodontia | 0.378 | 0.179 | 0.180 | 0.121 | -0.149 | -0.107 | -0.079 | -0.013 | 28 |
| mouth_ulcer | 0.496 | 0.441 | 0.424 | 0.187 | -0.090 | -0.082 | -0.083 | -0.042 | 245 |
| tooth_discoloration | 0.433 | 0.289 | 0.342 | 0.212 | +0.134 | -0.169 | -0.005 | -0.008 | 149 |
| gingivitis | 0.614 | 0.296 | 0.384 | 0.185 | +0.010 | -0.018 | +0.011 | +0.003 | 284 |

## Image-level presence

Confidence threshold 0.25; both arms score the same 354 validation images. Macro F1: **0.625**, versus **0.677** for the parent (-0.052).

| Class | P | R | F1 | ΔF1 | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| calculus | 0.718 | 0.549 | 0.622 | +0.033 | 28 | 11 | 23 | 292 |
| caries | 0.765 | 0.709 | 0.736 | -0.051 | 39 | 12 | 16 | 287 |
| gingivitis | 0.966 | 0.471 | 0.633 | -0.109 | 57 | 2 | 64 | 231 |
| hypodontia | 0.857 | 0.316 | 0.462 | -0.055 | 6 | 1 | 13 | 334 |
| mouth_ulcer | 0.916 | 0.894 | 0.905 | -0.029 | 76 | 7 | 9 | 262 |
| tooth_discoloration | 0.625 | 0.286 | 0.392 | -0.101 | 10 | 6 | 25 | 313 |

## What the paired runs tell us

- The original CLAHE and this train-only-validation-raw run have identical training losses at every epoch. Their best model parameter tensors are also identical (SHA-256 `10904ff1...96dc3`). The training-side CLAHE pipeline was therefore the same; only the validation view differed.
- The original CLAHE arm scored 0.26495 in training history and 0.26285 in its fresh pass because its validation photos also received CLAHE. The identical model evaluated on raw validation scored 0.24704 in history and 0.24835 in the fresh pass.
- Against the cross-negative parent, raw-validation CLAHE is down 0.01259 overall. Calculus (+0.004) and gingivitis (+0.003) are slight box-AP gains; ulcer (-0.042) is the largest loss. This single seed does not establish a general effect.
- The standalone scorer now reads `toothpic_preprocess_scope`; `train` leaves validation raw, while the original default `train_val` preserves the preprocessing arm behavior.

## Reproducibility files

- `configs/clahe-train-only_s42.yaml` — exact data view and scope.
- `runs/clahe-train-only_s42/results.csv` — all epoch metrics.
- `runs/clahe-train-only_s42/image_presence_metrics.jsonl` — epoch-level image metrics.
- `runs/clahe-train-only_s42/experiment.json` — args, hashes, environment and runtime.
- `clahe-train-only_metrics.json` and `clahe-train-only_per_class.csv` — fresh raw-validation results and deltas.
- No test metrics or test inference were run.
