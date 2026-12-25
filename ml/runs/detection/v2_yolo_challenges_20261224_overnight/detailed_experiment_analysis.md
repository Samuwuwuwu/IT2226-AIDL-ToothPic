# ToothPic V2 challenge experiments: full metric and augmentation audit

## Scope and comparison rules

- All nine arms use seed 42, pretrained YOLO11s, 640px, batch 8, the same frozen V2 manifest and the same 354-image validation split. The 355-image test split was not evaluated.
- Each challenger starts from the same pinned pretrained checkpoint. The champion contributes the recipe being challenged; challengers do not continue training from the champion weights.
- Box metrics below are from a fresh, common validation pass at each arm's best checkpoint. For CLAHE and illumination normalization, the arm's transform is applied to validation too, matching training. This corrects a bug in the first standalone per-class summary pass.
- **That is not the same as training-only augmentation.** `ScopeTrainer.build_dataset` inserts `PhotometricView` in both train and validation datasets. The saved CLAHE and illumination scores are therefore train-plus-validation preprocessing scores. The actual `ml/src/aidl_ml/detection/worker.py::predict` path sends raw RGB to YOLO and does not apply either transform. These two arms do not measure performance for the current raw-photo inference path; their numbers only describe the hypothetical case where deployment also preprocesses every input.
- The random geometric augmentations (flip, translate, scale, and the perspective challenger) are training-only: validation uses the unwarped source photographs. Those are the augmentation experiments in this screen that follow the usual clean-validation setup.
- Per-class precision/recall are the validator's operating-point values; AP50 and AP50-95 summarize ranking across confidence thresholds. Use the AP columns for the main arm comparison and read P/R as the checkpoint's selected operating point.
- `results.csv` remains the original training history. Its epoch-level overall precision, recall, AP50 and AP50-95 are valid for the actual arm validation pipeline. It also records train/validation box, classification and DFL losses plus all three learning rates.
- Image-presence F1 uses confidence 0.25 and the model checkpoint from the best box-mAP epoch. It is separate from box localization. The baseline only counted annotated positives plus the 36 normal controls as negatives; later arms used all 354 validation images under the cross-class closed-world rule. Baseline F1 must not be compared to later F1.
- A one-seed screen cannot tell us whether tiny differences such as +0.002 are noise. Treat the large and repeated-looking patterns as leads, not settled statistical effects.

## Overall result by arm

| Arm | What changed | Parent | Epochs / best | History P | History R | History AP50 | History AP50-95 | Rechecked AP50 | Rechecked AP50-95 | Δ AP50-95 vs parent | Image F1 | Δ F1 vs parent | Time (min) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| champion-six-class-baseline | Baseline: positive classes get positive scope; unknown classes ignored. | — | 10 / 10 | 0.378 | 0.499 | 0.351 | 0.201 | 0.350 | 0.202 | — | 0.823 | — | 22.0 |
| cross-class-negatives | Cross-class closed-world: unboxed active classes are negatives on disease images. | champion-six-class-baseline | 10 / 10 | 0.515 | 0.458 | 0.442 | 0.258 | 0.446 | 0.261 | +0.059 | 0.677 | -0.146 | 22.0 |
| family-balanced-sampling | Family-aware weighted resampling; no image copies materialized. | cross-class-negatives | 10 / 10 | 0.518 | 0.466 | 0.447 | 0.254 | 0.448 | 0.257 | -0.004 | 0.670 | -0.007 | 19.8 |
| clahe | CLAHE on LAB lightness (clip 2.0, 8x8), train and validation. | cross-class-negatives | 10 / 10 | 0.459 | 0.455 | 0.445 | 0.265 | 0.438 | 0.263 | +0.002 | 0.649 | -0.027 | 24.3 |
| illumination-normalization | Divide LAB lightness by Gaussian illumination field (sigma 31), train and validation. | cross-class-negatives | 10 / 10 | 0.458 | 0.447 | 0.433 | 0.248 | 0.436 | 0.249 | -0.012 | 0.651 | -0.025 | 51.7 |
| perspective-warp | Adds random perspective=0.001 on top of baseline geometry. | cross-class-negatives | 10 / 10 | 0.499 | 0.420 | 0.416 | 0.228 | 0.419 | 0.231 | -0.030 | 0.688 | +0.011 | 22.1 |
| box-loss-emphasis | Box loss gain 7.5 -> 9.0. | cross-class-negatives | 10 / 10 | 0.513 | 0.423 | 0.425 | 0.246 | 0.436 | 0.246 | -0.015 | 0.643 | -0.034 | 21.8 |
| dfl-loss-emphasis | DFL loss gain 1.5 -> 2.0. | cross-class-negatives | 10 / 10 | 0.547 | 0.403 | 0.433 | 0.254 | 0.439 | 0.258 | -0.003 | 0.662 | -0.015 | 21.8 |
| longer-training | Cross-class recipe, max 50 epochs with patience 15. | cross-class-negatives | 50 / 48 | 0.526 | 0.448 | 0.473 | 0.284 | 0.476 | 0.285 | +0.024 | 0.721 | +0.044 | 107.9 |

The parent deltas use the corrected recheck, not the stale per-class values in `session.json`. Parent for all challengers after the cross-class arm is the cross-class champion. The history metric and fresh pass differ slightly because they are separate validation passes; that is ordinary evaluation-pass drift, not a new training run.

## Detector metrics for every class and every challenger

Each arm table gives P/R/AP50/AP50-95 at its own best checkpoint. The four delta columns compare the challenger to its actual parent champion. `Boxes` is the fixed reference-box count in validation, not a model output count.

### champion-six-class-baseline — compared with no parent

| Class | P | R | AP50 | AP50-95 | ΔP | ΔR | ΔAP50 | ΔAP50-95 | Boxes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| caries | 0.350 | 0.782 | 0.504 | 0.330 | — | — | — | — | 124 |
| calculus | 0.318 | 0.769 | 0.470 | 0.336 | — | — | — | — | 247 |
| hypodontia | 0.311 | 0.143 | 0.105 | 0.037 | — | — | — | — | 28 |
| mouth_ulcer | 0.530 | 0.376 | 0.425 | 0.191 | — | — | — | — | 245 |
| tooth_discoloration | 0.172 | 0.503 | 0.260 | 0.149 | — | — | — | — | 149 |
| gingivitis | 0.768 | 0.183 | 0.336 | 0.171 | — | — | — | — | 284 |

### cross-class-negatives — compared with champion-six-class-baseline

| Class | P | R | AP50 | AP50-95 | ΔP | ΔR | ΔAP50 | ΔAP50-95 | Boxes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| caries | 0.527 | 0.693 | 0.605 | 0.404 | +0.178 | -0.089 | +0.101 | +0.074 | 124 |
| calculus | 0.597 | 0.518 | 0.583 | 0.396 | +0.280 | -0.251 | +0.113 | +0.061 | 247 |
| hypodontia | 0.527 | 0.286 | 0.260 | 0.134 | +0.215 | +0.143 | +0.155 | +0.097 | 28 |
| mouth_ulcer | 0.586 | 0.522 | 0.507 | 0.229 | +0.056 | +0.147 | +0.082 | +0.038 | 245 |
| tooth_discoloration | 0.299 | 0.458 | 0.348 | 0.219 | +0.127 | -0.045 | +0.087 | +0.070 | 149 |
| gingivitis | 0.604 | 0.313 | 0.373 | 0.183 | -0.164 | +0.130 | +0.037 | +0.012 | 284 |

### family-balanced-sampling — compared with cross-class-negatives

| Class | P | R | AP50 | AP50-95 | ΔP | ΔR | ΔAP50 | ΔAP50-95 | Boxes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| caries | 0.460 | 0.774 | 0.605 | 0.398 | -0.067 | +0.081 | +0.000 | -0.007 | 124 |
| calculus | 0.439 | 0.632 | 0.594 | 0.425 | -0.158 | +0.113 | +0.011 | +0.029 | 247 |
| hypodontia | 0.598 | 0.266 | 0.282 | 0.122 | +0.071 | -0.020 | +0.022 | -0.011 | 28 |
| mouth_ulcer | 0.623 | 0.461 | 0.462 | 0.206 | +0.037 | -0.061 | -0.045 | -0.023 | 245 |
| tooth_discoloration | 0.377 | 0.409 | 0.387 | 0.218 | +0.078 | -0.049 | +0.040 | -0.002 | 149 |
| gingivitis | 0.487 | 0.320 | 0.359 | 0.171 | -0.117 | +0.007 | -0.014 | -0.011 | 284 |

### clahe — compared with cross-class-negatives

| Class | P | R | AP50 | AP50-95 | ΔP | ΔR | ΔAP50 | ΔAP50-95 | Boxes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| caries | 0.507 | 0.718 | 0.609 | 0.407 | -0.021 | +0.025 | +0.004 | +0.003 | 124 |
| calculus | 0.541 | 0.607 | 0.624 | 0.448 | -0.057 | +0.089 | +0.041 | +0.052 | 247 |
| hypodontia | 0.328 | 0.214 | 0.185 | 0.111 | -0.199 | -0.071 | -0.075 | -0.022 | 28 |
| mouth_ulcer | 0.486 | 0.514 | 0.476 | 0.210 | -0.099 | -0.008 | -0.031 | -0.019 | 245 |
| tooth_discoloration | 0.314 | 0.336 | 0.337 | 0.205 | +0.015 | -0.122 | -0.011 | -0.015 | 149 |
| gingivitis | 0.592 | 0.327 | 0.400 | 0.196 | -0.012 | +0.014 | +0.026 | +0.013 | 284 |

### illumination-normalization — compared with cross-class-negatives

| Class | P | R | AP50 | AP50-95 | ΔP | ΔR | ΔAP50 | ΔAP50-95 | Boxes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| caries | 0.537 | 0.692 | 0.629 | 0.411 | +0.010 | -0.001 | +0.023 | +0.006 | 124 |
| calculus | 0.536 | 0.583 | 0.553 | 0.381 | -0.061 | +0.065 | -0.029 | -0.015 | 247 |
| hypodontia | 0.457 | 0.214 | 0.237 | 0.092 | -0.069 | -0.071 | -0.022 | -0.042 | 28 |
| mouth_ulcer | 0.510 | 0.473 | 0.476 | 0.204 | -0.076 | -0.049 | -0.031 | -0.025 | 245 |
| tooth_discoloration | 0.262 | 0.383 | 0.322 | 0.205 | -0.037 | -0.075 | -0.026 | -0.014 | 149 |
| gingivitis | 0.596 | 0.356 | 0.400 | 0.198 | -0.009 | +0.042 | +0.027 | +0.015 | 284 |

### perspective-warp — compared with cross-class-negatives

| Class | P | R | AP50 | AP50-95 | ΔP | ΔR | ΔAP50 | ΔAP50-95 | Boxes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| caries | 0.510 | 0.694 | 0.569 | 0.340 | -0.017 | +0.001 | -0.036 | -0.064 | 124 |
| calculus | 0.559 | 0.470 | 0.555 | 0.374 | -0.038 | -0.049 | -0.028 | -0.023 | 247 |
| hypodontia | 0.332 | 0.195 | 0.163 | 0.082 | -0.195 | -0.090 | -0.097 | -0.051 | 28 |
| mouth_ulcer | 0.592 | 0.486 | 0.464 | 0.201 | +0.006 | -0.037 | -0.043 | -0.029 | 245 |
| tooth_discoloration | 0.390 | 0.416 | 0.406 | 0.219 | +0.091 | -0.042 | +0.059 | -0.001 | 149 |
| gingivitis | 0.647 | 0.264 | 0.356 | 0.170 | +0.043 | -0.049 | -0.017 | -0.013 | 284 |

### box-loss-emphasis — compared with cross-class-negatives

| Class | P | R | AP50 | AP50-95 | ΔP | ΔR | ΔAP50 | ΔAP50-95 | Boxes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| caries | 0.495 | 0.677 | 0.602 | 0.398 | -0.032 | -0.016 | -0.003 | -0.007 | 124 |
| calculus | 0.519 | 0.522 | 0.544 | 0.383 | -0.079 | +0.004 | -0.039 | -0.014 | 247 |
| hypodontia | 0.561 | 0.250 | 0.247 | 0.078 | +0.034 | -0.036 | -0.013 | -0.056 | 28 |
| mouth_ulcer | 0.606 | 0.426 | 0.482 | 0.210 | +0.020 | -0.096 | -0.025 | -0.020 | 245 |
| tooth_discoloration | 0.303 | 0.450 | 0.360 | 0.219 | +0.004 | -0.008 | +0.012 | +0.000 | 149 |
| gingivitis | 0.645 | 0.268 | 0.379 | 0.187 | +0.041 | -0.046 | +0.006 | +0.005 | 284 |

### dfl-loss-emphasis — compared with cross-class-negatives

| Class | P | R | AP50 | AP50-95 | ΔP | ΔR | ΔAP50 | ΔAP50-95 | Boxes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| caries | 0.483 | 0.726 | 0.603 | 0.397 | -0.045 | +0.033 | -0.003 | -0.007 | 124 |
| calculus | 0.580 | 0.565 | 0.610 | 0.426 | -0.017 | +0.047 | +0.028 | +0.029 | 247 |
| hypodontia | 0.389 | 0.250 | 0.194 | 0.099 | -0.138 | -0.036 | -0.066 | -0.034 | 28 |
| mouth_ulcer | 0.596 | 0.490 | 0.506 | 0.221 | +0.010 | -0.033 | -0.001 | -0.008 | 245 |
| tooth_discoloration | 0.417 | 0.309 | 0.342 | 0.205 | +0.118 | -0.149 | -0.005 | -0.014 | 149 |
| gingivitis | 0.709 | 0.257 | 0.380 | 0.197 | +0.105 | -0.056 | +0.007 | +0.014 | 284 |

### longer-training — compared with cross-class-negatives

| Class | P | R | AP50 | AP50-95 | ΔP | ΔR | ΔAP50 | ΔAP50-95 | Boxes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| caries | 0.582 | 0.702 | 0.731 | 0.464 | +0.055 | +0.009 | +0.126 | +0.060 | 124 |
| calculus | 0.535 | 0.652 | 0.592 | 0.427 | -0.063 | +0.134 | +0.009 | +0.031 | 247 |
| hypodontia | 0.317 | 0.179 | 0.136 | 0.083 | -0.210 | -0.107 | -0.124 | -0.051 | 28 |
| mouth_ulcer | 0.621 | 0.494 | 0.508 | 0.236 | +0.036 | -0.029 | +0.001 | +0.006 | 245 |
| tooth_discoloration | 0.485 | 0.315 | 0.438 | 0.263 | +0.186 | -0.142 | +0.091 | +0.043 | 149 |
| gingivitis | 0.592 | 0.398 | 0.448 | 0.238 | -0.013 | +0.085 | +0.075 | +0.055 | 284 |

## Image-level presence: all class confusion counts

At the recorded confidence threshold of 0.25. Positive support = TP+FN; negative support = TN+FP. `ΔF1` is versus the arm parent, except baseline where there is no comparable parent. These are image-presence scores, not box scores.

### champion-six-class-baseline — macro F1 0.823, parent delta —

| Class | P | R | F1 | ΔF1 | TP | FP | FN | TN | Pos support | Neg support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| caries | 0.931 | 0.982 | 0.956 | — | 54 | 4 | 1 | 32 | 55 | 36 |
| calculus | 0.980 | 0.961 | 0.970 | — | 49 | 1 | 2 | 35 | 51 | 36 |
| hypodontia | 1.000 | 0.316 | 0.480 | — | 6 | 0 | 13 | 36 | 19 | 36 |
| mouth_ulcer | 1.000 | 0.882 | 0.938 | — | 75 | 0 | 10 | 36 | 85 | 36 |
| tooth_discoloration | 1.000 | 0.857 | 0.923 | — | 30 | 0 | 5 | 36 | 35 | 36 |
| gingivitis | 1.000 | 0.504 | 0.670 | — | 61 | 0 | 60 | 36 | 121 | 36 |

### cross-class-negatives — macro F1 0.677, parent delta -0.146

| Class | P | R | F1 | ΔF1 | TP | FP | FN | TN | Pos support | Neg support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| caries | 0.716 | 0.873 | 0.787 | -0.169 | 48 | 19 | 7 | 280 | 55 | 299 |
| calculus | 0.636 | 0.549 | 0.589 | -0.381 | 28 | 16 | 23 | 287 | 51 | 303 |
| hypodontia | 0.667 | 0.421 | 0.516 | +0.036 | 8 | 4 | 11 | 331 | 19 | 335 |
| mouth_ulcer | 0.963 | 0.906 | 0.933 | -0.004 | 77 | 3 | 8 | 266 | 85 | 269 |
| tooth_discoloration | 0.500 | 0.486 | 0.493 | -0.430 | 17 | 17 | 18 | 302 | 35 | 319 |
| gingivitis | 0.986 | 0.595 | 0.742 | +0.072 | 72 | 1 | 49 | 232 | 121 | 233 |

### family-balanced-sampling — macro F1 0.670, parent delta -0.007

| Class | P | R | F1 | ΔF1 | TP | FP | FN | TN | Pos support | Neg support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| caries | 0.685 | 0.909 | 0.781 | -0.006 | 50 | 23 | 5 | 276 | 55 | 299 |
| calculus | 0.541 | 0.647 | 0.589 | -0.000 | 33 | 28 | 18 | 275 | 51 | 303 |
| hypodontia | 0.857 | 0.316 | 0.462 | -0.055 | 6 | 1 | 13 | 334 | 19 | 335 |
| mouth_ulcer | 0.974 | 0.871 | 0.919 | -0.014 | 74 | 2 | 11 | 267 | 85 | 269 |
| tooth_discoloration | 0.609 | 0.400 | 0.483 | -0.010 | 14 | 9 | 21 | 310 | 35 | 319 |
| gingivitis | 0.964 | 0.661 | 0.784 | +0.042 | 80 | 3 | 41 | 230 | 121 | 233 |

### clahe — macro F1 0.649, parent delta -0.027

| Class | P | R | F1 | ΔF1 | TP | FP | FN | TN | Pos support | Neg support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| caries | 0.683 | 0.745 | 0.713 | -0.074 | 41 | 19 | 14 | 280 | 55 | 299 |
| calculus | 0.673 | 0.647 | 0.660 | +0.071 | 33 | 16 | 18 | 287 | 51 | 303 |
| hypodontia | 0.667 | 0.316 | 0.429 | -0.088 | 6 | 3 | 13 | 332 | 19 | 335 |
| mouth_ulcer | 0.940 | 0.929 | 0.935 | +0.002 | 79 | 5 | 6 | 264 | 85 | 269 |
| tooth_discoloration | 0.565 | 0.371 | 0.448 | -0.044 | 13 | 10 | 22 | 309 | 35 | 319 |
| gingivitis | 0.971 | 0.562 | 0.712 | -0.030 | 68 | 2 | 53 | 231 | 121 | 233 |

### illumination-normalization — macro F1 0.651, parent delta -0.025

| Class | P | R | F1 | ΔF1 | TP | FP | FN | TN | Pos support | Neg support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| caries | 0.708 | 0.836 | 0.767 | -0.020 | 46 | 19 | 9 | 280 | 55 | 299 |
| calculus | 0.609 | 0.549 | 0.577 | -0.012 | 28 | 18 | 23 | 285 | 51 | 303 |
| hypodontia | 1.000 | 0.263 | 0.417 | -0.099 | 5 | 0 | 14 | 335 | 19 | 335 |
| mouth_ulcer | 0.927 | 0.894 | 0.910 | -0.023 | 76 | 6 | 9 | 263 | 85 | 269 |
| tooth_discoloration | 0.517 | 0.429 | 0.469 | -0.024 | 15 | 14 | 20 | 305 | 35 | 319 |
| gingivitis | 0.951 | 0.645 | 0.768 | +0.026 | 78 | 4 | 43 | 229 | 121 | 233 |

### perspective-warp — macro F1 0.688, parent delta +0.011

| Class | P | R | F1 | ΔF1 | TP | FP | FN | TN | Pos support | Neg support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| caries | 0.682 | 0.818 | 0.744 | -0.043 | 45 | 21 | 10 | 278 | 55 | 299 |
| calculus | 0.714 | 0.588 | 0.645 | +0.056 | 30 | 12 | 21 | 291 | 51 | 303 |
| hypodontia | 0.700 | 0.368 | 0.483 | -0.033 | 7 | 3 | 12 | 332 | 19 | 335 |
| mouth_ulcer | 0.940 | 0.929 | 0.935 | +0.002 | 79 | 5 | 6 | 264 | 85 | 269 |
| tooth_discoloration | 0.625 | 0.571 | 0.597 | +0.104 | 20 | 12 | 15 | 307 | 35 | 319 |
| gingivitis | 0.986 | 0.570 | 0.723 | -0.020 | 69 | 1 | 52 | 232 | 121 | 233 |

### box-loss-emphasis — macro F1 0.643, parent delta -0.034

| Class | P | R | F1 | ΔF1 | TP | FP | FN | TN | Pos support | Neg support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| caries | 0.688 | 0.800 | 0.739 | -0.047 | 44 | 20 | 11 | 279 | 55 | 299 |
| calculus | 0.604 | 0.569 | 0.586 | -0.004 | 29 | 19 | 22 | 284 | 51 | 303 |
| hypodontia | 0.667 | 0.316 | 0.429 | -0.088 | 6 | 3 | 13 | 332 | 19 | 335 |
| mouth_ulcer | 0.974 | 0.882 | 0.926 | -0.007 | 75 | 2 | 10 | 267 | 85 | 269 |
| tooth_discoloration | 0.474 | 0.514 | 0.493 | +0.000 | 18 | 20 | 17 | 299 | 35 | 319 |
| gingivitis | 1.000 | 0.521 | 0.685 | -0.057 | 63 | 0 | 58 | 233 | 121 | 233 |

### dfl-loss-emphasis — macro F1 0.662, parent delta -0.015

| Class | P | R | F1 | ΔF1 | TP | FP | FN | TN | Pos support | Neg support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| caries | 0.672 | 0.818 | 0.738 | -0.049 | 45 | 22 | 10 | 277 | 55 | 299 |
| calculus | 0.627 | 0.627 | 0.627 | +0.038 | 32 | 19 | 19 | 284 | 51 | 303 |
| hypodontia | 0.583 | 0.368 | 0.452 | -0.065 | 7 | 5 | 12 | 330 | 19 | 335 |
| mouth_ulcer | 0.939 | 0.906 | 0.922 | -0.011 | 77 | 5 | 8 | 264 | 85 | 269 |
| tooth_discoloration | 0.640 | 0.457 | 0.533 | +0.041 | 16 | 9 | 19 | 310 | 35 | 319 |
| gingivitis | 0.971 | 0.545 | 0.698 | -0.044 | 66 | 2 | 55 | 231 | 121 | 233 |

### longer-training — macro F1 0.721, parent delta +0.044

| Class | P | R | F1 | ΔF1 | TP | FP | FN | TN | Pos support | Neg support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| caries | 0.710 | 0.800 | 0.752 | -0.035 | 44 | 18 | 11 | 281 | 55 | 299 |
| calculus | 0.597 | 0.725 | 0.655 | +0.065 | 37 | 25 | 14 | 278 | 51 | 303 |
| hypodontia | 0.692 | 0.474 | 0.562 | +0.046 | 9 | 4 | 10 | 331 | 19 | 335 |
| mouth_ulcer | 0.953 | 0.953 | 0.953 | +0.020 | 81 | 4 | 4 | 265 | 85 | 269 |
| tooth_discoloration | 0.609 | 0.400 | 0.483 | -0.010 | 14 | 9 | 21 | 310 | 35 | 319 |
| gingivitis | 0.947 | 0.893 | 0.919 | +0.177 | 108 | 6 | 13 | 227 | 121 | 233 |

### Why the baseline image F1 is not a win over the challengers

Baseline macro F1 is high because its negative population is tiny: only the 36 known normal controls are counted as negatives, while other disease photographs with unannotated classes are left out. For example, baseline caries has 91 scored images (55 positives + 36 negatives); cross-class caries has all 354 images (55 positives + 299 negatives). The baseline number answers an easier question. It is not a fair comparator for the all-image closed-world arms.

## What the pixel transforms actually did

The contact sheet `augmentation_examples.png` in this run folder shows one annotated Sonata caries photograph as raw, standard geometry, perspective, CLAHE and illumination-normalized views. It contains a source dental photo and is intentionally not included in Git.

- **Shared baseline geometry in every arm:** random horizontal flip p=0.5, translation up to 0.1, scale range configured at 0.5. No rotation, vertical flip, shear, color jitter, HSV change, mosaic, mixup or copy-paste. This is not “no augmentation”: scale/translate/flip can move and crop the mouth substantially.
- **Cross-class negatives, family sampling, box gain and DFL gain:** none changes image pixels. Their visual augmentation is exactly the shared baseline. Any score shift comes from label supervision, sampling frequency, or loss weighting.
- **CLAHE:** deterministically boosts local contrast in LAB lightness. In the inspected sample, tooth fissures and gum texture become more pronounced; hue is mostly retained. The recorded +0.002 overall and +0.052 calculus AP50-95 are for preprocessing on both train and validation. They do not show whether CLAHE as train-only augmentation helps on raw validation images, so do not promote it from this result.
- **Illumination normalization:** divides lightness by a broad Gaussian field and targets 128. The sample looks flatter and more even, while local exposure/color differences are compressed. The train-plus-validation score fell about 0.012 overall; hypodontia and ulcer fell about 0.042 and 0.025 AP50-95. Since deployment currently uses raw photos, this is not a valid comparison for the current inference path either.
- **Perspective:** adds random perspective=0.001 on top of the shared scale/translation/flip. The inspected result visibly skews the mouth and introduces padded/cropped edges. Box AP fell about 0.030 overall; AP50-95 fell for five of six classes, while discoloration was essentially flat. Image-level macro F1 actually rose by 0.011, which says coarse presence survived better than box placement. The warp is a bad trade for localization in this run, not universally useless.
- **Family sampler:** no new synthetic views and no image duplication on disk. It changes which existing family images are sampled more often. At fixed N samples per epoch, it raised calculus presence recall, but also increased false positives and did not raise box AP.
- **Longer schedule:** same pixels and label policy as cross negatives; only the training duration changes. Best epoch 48 scored 0.28395 in training history. At epoch 50 it slipped to 0.27956 while train losses continued down and validation losses edged up, consistent with a small late overfit/plateau rather than a need to run indefinitely.

## Arm-by-arm readout

- **Cross-class negatives — the clear structural improvement.** Fresh AP50-95 rose from 0.202 to 0.261 (+0.059 vs baseline fresh pass). All six classes improved: caries +0.074, calculus +0.061, hypodontia +0.097, ulcer +0.038, discoloration +0.070, gingivitis +0.012. This is the result with the broadest coherent class benefit. Image F1 drops versus the artificially easy baseline population, which is expected when hundreds of actual disease images become negatives for other classes.
- **Family-balanced sampling — mixed, no aggregate win.** Relative to cross negatives, box AP50-95 is -0.004. Calculus gains +0.029 and its image recall rises, but calculus false positives also rise from 16 to 28. Caries is down 0.007, ulcer and gingivitis are down about 0.02 and 0.01, hypodontia is down 0.011, and discoloration is essentially flat. It may be useful only if calculus recall is the chosen priority; the current evidence does not support turning it on globally.
- **CLAHE — not answered as an augmentation experiment.** The train-plus-validation result is a small aggregate tie with a calculus-specific gain, but the validation images were transformed and current inference images are not. A proper train-only CLAHE arm with raw validation is still needed before deciding whether it helps the model we actually run.
- **Illumination normalization — not deployment-matched.** Its train-plus-validation score fell overall and it took 51.7 minutes versus about 22 minutes for most short arms. Those results argue against that always-preprocess recipe, but do not measure train-only augmentation.
- **Perspective warp — reject for localization in this recipe.** Overall -0.030 with clear caries, hypodontia and ulcer localization losses. Better image-level F1 does not compensate if the product needs boxes. The inspected skew/padded borders offer a plausible mechanism.
- **Box gain 9 — reject.** Overall -0.015; the largest class regression is hypodontia (-0.056). Simply pushing the box loss harder does not repair a target definition that is spatially difficult or inconsistent.
- **DFL gain 2 — near-tie with a calculus trade.** Overall -0.003; calculus improves +0.029, while hypodontia drops -0.034 and most other classes move slightly down. Not a general improvement; candidate only if calculus is prioritized and confirmed across seeds.
- **Longer training — strongest challenger.** Corrected AP50-95 is 0.285, +0.024 over cross negatives. Caries +0.060, calculus +0.031, discoloration +0.043, gingivitis +0.055, ulcer +0.006; hypodontia drops -0.051 and remains weak (0.083 AP50-95). Image F1 improves on cross by +0.044, especially gingivitis and ulcer. The gains are not uniform and are still one seed.

## Practical verdict

1. Keep cross-class closed-world negatives as the current training-objective champion; it improved all six box classes versus baseline.
2. Use the longer schedule as the current best candidate, pending seeds 43 and 44. It produces the best validation box score and stronger image presence, but hypodontia gets worse.
3. Do not globally enable family sampling, perspective, box-gain 9 or DFL-gain 2 from this screen. The illumination train-plus-validation recipe lost overall and was slow. CLAHE's train-plus-validation result is not a train-only augmentation result and is not promotion evidence for raw inference.
4. For the next run, investigate hypodontia separately through its boxes and error sheets; extra epochs did not solve it. Do not evaluate test until the three-seed champion is fixed.

## Reproducibility artifacts

- `session.json`: immutable run ledger, recipes, checkpoint hashes, image-presence metrics, promotion outcomes and known-negative counts.
- `metrics_rechecked.json`: common validation recheck with arm preprocessing applied.
- `per_class_box_metrics.csv`: P, R, AP50 and AP50-95 for all 54 arm/class pairs, plus deltas to parent.
- `image_presence_metrics.csv`: macro and per-class F1/confusion values plus parent deltas.
- `all_epoch_metrics.csv`: all 130 rows from all nine `results.csv` histories; includes train/validation losses, detector P/R/AP, and learning rates.
- `screen_results_corrected.svg`: corrected overall and selected-checkpoint per-class chart.
- `per_class_ap_delta_heatmap.svg`: per-class AP50-95 deltas for each challenger relative to its parent.
- `runs/<arm>_s42/results.csv`: original per-epoch records; `experiment.json`: exact command, dataset/checkpoint hashes and runtime.
- `final_validation/error_bank/`: selected longer-run checkpoint error counts and visual sheets. These are not per-arm contact sheets.
- No test score is present. Seeds 43 and 44 remain unrun.
