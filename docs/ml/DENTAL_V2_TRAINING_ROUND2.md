# ToothPic V2 YOLO training round 2

This round uses the locked V2 dataset and frozen family split. It screens three
training changes with 20 epochs each, against a matched 20-epoch control. Every
arm starts from the same pretrained YOLO11s checkpoint and changes one setting
from the cross-class-negative control. Validation selects candidates; test is
not used.

## Why these arms

The earlier V2 screen found a large validation gain from cross-class negatives
and a promising 50-epoch run, but tested most challengers for only 10 epochs.
The family sampler had mixed class tradeoffs, and V2 has only 76 training
families containing multiple images. It is not repeated in this round.

| Arm | Change from control | Question |
|---|---|---|
| Control | Cross-class negatives, 20 epochs | Matched reference for this round |
| Cosine schedule | cos_lr=true | Does cosine decay improve localization at the same training budget? |
| Class-weighted loss | cls_pw=0.5 | Does moderate class weighting help underrepresented V2 classes? |
| Mosaic | mosaic=0.25, closed for the last five epochs | Does low-probability mosaic help without sacrificing small-box localization? |

The control and all arms use 640px, batch 16, seed 42, four data-loader
workers and RAM image caching, explicit AdamW
(lr0=0.001, momentum 0.9, weight decay 0.0005), lrf=0.01, three warmup
epochs, and the existing translation, scale and horizontal-flip settings.
Color, perspective, shear, mixup and copy-paste remain unchanged.

## Evaluation

Primary score is validation box mAP50-95. The report also records AP50,
precision, recall, image-presence confusion counts at confidence 0.25 and
validation false-positive/false-negative sheets. Every arm uses the same 354
validation photos and the same cross-class closed-world image-presence rule.
The test split is not evaluated.

A one-seed 20-epoch result is a screen, not final proof. A challenger advances
only if its per-class results make the aggregate change useful and the gain is
not just a severe regression in another class. Any serious contender requires
multi-seed confirmation before the final run.

## Final training policy

Three-seed validation results (mean and sample standard deviation across
seeds) are:

| Recipe | Val mAP50-95 | Mean paired gain vs control | Image-presence macro F1 |
|---|---:|---:|---:|
| Control | 0.2745 +/- 0.0063 | reference | 0.6849 |
| Cosine schedule | 0.2804 +/- 0.0091 | +0.0059 +/- 0.0048 | 0.6889 |
| Mosaic 0.25, close last 5 | 0.2827 +/- 0.0055 | +0.0082 +/- 0.0016 | 0.7045 |

| Seed | Control | Cosine | Cosine delta | Mosaic | Mosaic delta |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.27271 | 0.28328 | +0.01057 | 0.28267 | +0.00996 |
| 43 | 0.28149 | 0.28763 | +0.00614 | 0.28818 | +0.00669 |
| 44 | 0.26923 | 0.27019 | +0.00096 | 0.27724 | +0.00801 |

The mosaic training sheets show hard seams and chopped mouth context. That is
the real cost of this augmentation, and it is visible rather than hypothetical.
Still, mosaic beats its same-seed control on all three seeds, has the larger
paired mean gain, and lifts image-presence macro F1 more than cosine. Its mean
class AP50-95 deltas are caries +0.0029, calculus +0.0029, hypodontia +0.0120,
mouth ulcer +0.0193, discoloration -0.0083 and gingivitis +0.0128. The
discoloration loss is real; the other five classes improve on the three-seed
mean. Use mosaic for the final model. Do not add cosine or class weighting.

The class-weighted single-seed screen scored 0.28069 mAP50-95 and 0.6682
image-presence macro F1, against 0.27271 and 0.6780 for its control. It helped
some classes while hurting others and did not beat the two better-supported
recipes. It is not part of the final recipe.

The final run uses mosaic 0.25, disables it for the last five configured
epochs, and is capped at 100 epochs. It cannot stop before epoch 50; after
epoch 50, it stops after 20 epochs without validation-fitness improvement. The
minimum is implemented in `ScopeTrainer` and recorded in experiment metadata.
The selected checkpoint is still the epoch with the best validation box
fitness.

Run it with the same orchestrator:

    $env:PYTHONPATH = "$PWD\ml\src"
    ml\.venv\Scripts\python.exe -B scripts\dental\run_v2_yolo_challenges.py --plan ml\configs\dental_v2_yolo_final.yaml --session ml\runs\detection\v2_yolo_final_mosaic_s42 --device 0 --seed 42 --batch 16

## Final run and frozen test result

The final mosaic run completed after 76 epochs: the 100-epoch cap was not
reached because validation fitness had not improved for 20 epochs after the
minimum-epoch gate. Best validation mAP50-95 was 0.29921 at epoch 56. The
checkpoint was selected using validation only. The frozen test was then scored
once, on 355 images and 1,189 reference boxes.

| Test measure | Result |
|---|---:|
| Box precision | 0.4934 |
| Box recall | 0.5047 |
| Box macro F1 | 0.4913 |
| Box AP50 | 0.4705 |
| Box AP50-95 | 0.2619 |
| Positive-only image recall | 0.7232 |
| Closed-world image F1 proxy at confidence 0.25 | 0.7301 |

The image F1 proxy treats every unlabelled condition as absent. That is the
experiment's deliberately aggressive cross-class-negative assumption, not a
fully verified diagnosis score. The stricter positive-only image evaluation
supports recall only. The 36 complete normal controls had a 4/36 any-class
false-alarm rate (11.1%); that is a small negative sample, so it does not
establish general-population specificity.

| Class | Test box AP50-95 | Test box AP50 | Box P / R / F1 | Reference boxes |
|---|---:|---:|---:|---:|
| Caries | 0.4446 | 0.6636 | 0.622 / 0.659 / 0.639 | 164 |
| Calculus | 0.3888 | 0.5409 | 0.491 / 0.626 / 0.550 | 256 |
| Hypodontia | 0.1635 | 0.4132 | 0.384 / 0.486 / 0.429 | 41 |
| Mouth ulcer | 0.1815 | 0.4590 | 0.573 / 0.445 / 0.501 | 247 |
| Tooth discoloration | 0.1488 | 0.2691 | 0.320 / 0.421 / 0.364 | 190 |
| Gingivitis | 0.2446 | 0.4769 | 0.570 / 0.392 / 0.465 | 291 |

The model is strongest on caries and calculus localization; discoloration,
hypodontia and ulcer remain weaker at stricter IoU thresholds. Prediction
overlays show many misses are near or on the annotated tooth/gum region but
disagree with the reference box extent. That is consistent with annotation
geometry still limiting box scores; it does not make those misses correct.

The final checkpoint, plots, full per-class metrics, confusion matrix and
validation error sheets are in
`ml/runs/detection/v2_yolo_final_mosaic_s42/`. The test metrics are in its
`test_evaluation/` directory. The chart files are local run artifacts and are
not committed with this report.

![Final training curve](figures/toothpic_v2_yolo_training_curve.png)

![Frozen test class metrics](figures/toothpic_v2_yolo_test_class_metrics.png)

![Frozen test confusion matrix](figures/toothpic_v2_yolo_test_confusion_matrix.png)

## Run

From the repository root, run:

    $env:PYTHONPATH = "$PWD\ml\src"
    ml\.venv\Scripts\python.exe -B scripts\dental\run_v2_yolo_challenges.py --plan ml\configs\dental_v2_yolo_20ep_challenges.yaml --session ml\runs\detection\v2_yolo_20ep_challenges_s42_fast --device 0 --seed 42 --batch 16

The session writes an atomic session.json, per-arm logs and checkpoints,
summary.md, per_class_metrics.csv, and generated training-batch images for
the mosaic arm. These outputs remain local and are not part of the dataset.
