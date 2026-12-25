# ToothPic V2 YOLO challenge screen

- Seed: 42. One-seed screening results; not a final statistical promotion.
- Model: pretrained YOLO11s, 640px, batch 8, NVIDIA RTX 3060.
- Frozen V2 manifest SHA-256: b8b1e0d53068c29ff9cf2ee1a1e112b916a21895f6ddccabe7d557a78f43a044.
- Split: 2,895 train / 354 validation / 355 test images. The orchestrator did not evaluate test.
- Six active classes; plaque is excluded because the V2 training set has no plaque positives.
- Validation-only run; dataset labels, official split, and test population were not changed.

## Corrected headline results

A fresh pass evaluated all nine best checkpoints with the same validation population and each arm's own preprocessing. The older standalone per-class pass accidentally evaluated CLAHE and illumination-normalization checkpoints on raw validation images. `run_v2_yolo_challenges.py::write_class_metrics` now applies the configured view during future validation passes. Training-history scores remain the original recorded scores.

| Arm | Best epoch | History mAP50-95 | Rechecked mAP50-95 | Delta vs parent | Image-level macro F1 |
|---|---:|---:|---:|---:|---:|
| Baseline | 10 | 0.20130 | 0.20237 | — | 0.82283* |
| Cross-class negatives | 10 | 0.25773 | 0.26094 | +0.05857 | 0.67681 |
| Family-balanced sampling | 10 | 0.25398 | 0.25670 | -0.00424 | 0.66973 |
| CLAHE | 10 | 0.26495 | 0.26285 | +0.00191 | 0.64947 |
| Illumination normalization | 10 | 0.24754 | 0.24862 | -0.01231 | 0.65134 |
| Perspective warp | 10 | 0.22823 | 0.23087 | -0.03007 | 0.68769 |
| Box-loss emphasis | 10 | 0.24588 | 0.24578 | -0.01515 | 0.64296 |
| DFL-loss emphasis | 10 | 0.25423 | 0.25756 | -0.00337 | 0.66178 |
| Longer training | 48 | 0.28395 | 0.28506 | +0.02412 | 0.72073 |

`*` Baseline image F1 only scores positive images plus 36 normal controls as negatives. Later arms score all 354 validation images using the closed-world cross-condition rule. Do not compare baseline F1 to later F1.

## Readout

- Cross-class negatives improved all six detector classes over baseline; this is the broadest useful change.
- Longer training is the strongest candidate: +0.024 mAP50-95 over the cross-negative recipe, but hypodontia falls by about 0.050 AP50-95. This is still seed 42 only.
- CLAHE is nearly tied overall and gives a notable calculus gain, while other classes are flat/down. Candidate for targeted multi-seed confirmation, not a global promotion.
- Family sampling is mixed; illumination normalization, perspective, box gain 9 and DFL gain 2 do not improve aggregate localization here.
- Perspective improves image-level F1 a little while hurting box AP. Presence and localization are telling different stories.
- Test remains untouched. Seeds 43 and 44 are still needed.

## Detailed artifacts

- [Full per-arm, per-class and image-presence analysis](detailed_experiment_analysis.md)
- [Per-class detector metrics and challenger deltas](per_class_box_metrics.csv)
- [Per-class image-presence confusion metrics](image_presence_metrics.csv)
- [All epoch-level training/validation metrics](all_epoch_metrics.csv)
- [Corrected aggregate and final per-class plot](screen_results_corrected.svg)
- [Per-class AP50-95 challenger delta heatmap](per_class_ap_delta_heatmap.svg)
- `session.json`, `metrics_rechecked.json`, and each `runs/<arm>_s42/results.csv` retain the underlying records.
- `screen_results.png` is the older history-based plot; `screen_results_corrected.svg` uses the common recheck for arm comparisons.

The 50-epoch run selected epoch 48. The final validation pass reported mAP50 0.47566 and mAP50-95 0.28506; history selected 0.28395. This small pass-to-pass difference is normal. No test metrics are reported.


## Follow-up: train-only CLAHE with raw validation

The original CLAHE run already applied CLAHE to training images. This follow-up uses the same training recipe and explicitly leaves validation raw. Its fresh mAP50-95 is **0.24835**, compared with **0.26094** for the raw-validation cross-negative parent (-0.01259). The original CLAHE checkpoint had identical model parameter tensors; when that same checkpoint is scored on raw validation, it also gets 0.24835. The old 0.26285 CLAHE score came from transforming validation too. See the [follow-up report](clahe_train_only_comparison.md) and [raw-validation comparison plot](clahe_train_only_comparison.svg). Test was not evaluated.
