# Dental detection training

## Current detector: ToothPic V2.1

V2.1 is the current six-class detection population. It has 2,880 training,
354 validation and 355 test images; all school-teacher boxes are removed.
Plaque has no positive examples and is not a model output. Validation selects
the checkpoint. The test split is reserved for the selected checkpoint and is
not used to tune the model or threshold. The
[V2.1 guide](data/DENTAL_CANONICAL_V2_1.md) and [dataset acquisition guide](data/DATASET_ACQUISITION.md)
describe the dataset, locks and current rebuild limits. A **photo family** is
a group of files that appear to show the same underlying photograph; keeping
its members in one split reduces known duplicate leakage, but does not prove
that two different photos show different patients.

The current best-supported recipe is YOLO11s with exact DFL and mosaic. Its
100-epoch cap and 20-epoch early-stopping patience ended at epoch 83. The
selected checkpoint reached validation AP50 0.506 and AP50-95 0.301; its test
scores were 0.477 and 0.259. It is a six-class research model, not a clinically
validated detector. See the [complete V2.1 run report](ml/results/dental_v2_1_final_champion/README.md).

## Verify and train V2.1

Run from the repository root. The commands below check the existing local
export and the supported training plan. Do not rebuild over an existing
export; its builder refuses replacement.

```powershell
$env:PYTHONPATH = "$PWD\ml\src"
ml\.venv\Scripts\python.exe -B scripts\dental\build_dental_v2_1.py --verify
ml\.venv\Scripts\python.exe -B scripts\dental\verify_dental_source_inputs.py --export data\detection\dental_canonical_v2_1\export.json
ml\.venv\Scripts\python.exe scripts\dental\run_v2_yolo_challenges.py --plan ml\configs\dental_v2_1_champion_final.yaml --session ml\runs\detection\new_v2_1_champion_run --device 0 --preflight-only
ml\.venv\Scripts\python.exe scripts\dental\run_v2_yolo_challenges.py --plan ml\configs\dental_v2_1_champion_final.yaml --session ml\runs\detection\new_v2_1_champion_run --device 0
```

The `--preflight-only` command checks the named plan without training. Use a
new session directory for a new run. The plan uses YOLO11s, seed 42, 640px
input, batch 16, AdamW, exact DFL and mosaic probability 0.25, closed for the
last five epochs. It allows 100 epochs, does not stop before epoch 50, and
uses patience 20. Training and checkpoint selection use validation only.
Training writes its full session record, run config, metrics and checkpoint
sidecars under the session directory. Weights and image predictions stay local.

## Evaluate

```powershell
ml\.venv\Scripts\python.exe -m aidl_ml.detection.evaluate --checkpoint ml\runs\detection\dental_v2_1_final_champion\runs\final-exact-dfl-mosaic_s42\weights\best.pt --data data\detection\dental_canonical_v2_1\dataset.yaml --split val --by-source --output ml\runs\detection\dental_v2_1_final_champion\final_validation --device 0
```

The evaluator checks checkpoint provenance and the frozen dataset. Box metrics
measure agreement with the available boxes. Image-level recall and unknown
counts are reported separately. Missing annotations are unknown, so image-level
precision and F1 remain unset in the positive-only report. The separate
`image_level_closed_world_proxy` treats every unlabelled class as absent and
reports F1 for comparison. It can count real unlabelled findings as errors.
The report also counts disease predictions on the complete all-zero normal
control set at the requested image confidence. It reports
`normal_control_scoped_image_classification`, which computes per-class and
macro F1 from annotated positive images plus these normal controls as negatives.
Disease images without a positive annotation for a class remain unknown and are
excluded. The macro averages classes with positive examples only, so V2's
unsupported plaque class is not included. Scores use each class's highest YOLO
box confidence (default threshold 0.25); they measure image presence, not box
localization. The report includes the positive and normal-negative counts per
class so this narrow negative population is visible.
Box F1 uses the Ultralytics validation operating point. Use validation for model selection. After
selection, add `--split test --confirm-final-test` and use a new output path for
the final test.

`--by-source` reports image subsets with exported boxes from each source. Its
class scope comes from that source's exported boxes in the selected split.
Box evaluation uses the merged labels on those images. The report records the
scope and any requested sources without boxes in the split.

## Earlier V2 and V1 results (historical)

Run `dental_v2_yolo11s_partial_s42_labelroutefix` used YOLO11s, partial-label
loss, seed 42, 640px inputs, batch 8 and 50 epochs on the locked V2 export.
Training resumed from `last.pt` at epoch 8 to attach image-presence logging;
the optimizer state, training recipe and data were retained. Box metrics cover
epochs 1-50. Image-presence metrics cover epochs 8-50 in
[`dental_v2_yolo11s_image_presence_epochs.jsonl`](data/dental_v2_yolo11s_image_presence_epochs.jsonl).
The box curve data is in
[`dental_v2_yolo11s_box_epochs.csv`](data/dental_v2_yolo11s_box_epochs.csv).
Epochs 1-7 have no image-presence rows. The chart is
[`dental_v2_yolo11s_epoch_metrics.png`](data/dental_v2_yolo11s_epoch_metrics.png).

The detector checkpoint was selected by box validation fitness at epoch 43.
The highest validation image macro F1 was 0.937 at epoch 49, so those are two
different checkpoints. The final test below uses the box-selected
`best.pt`; test was not used to select it.

| Metric | Validation | Test |
| --- | ---: | ---: |
| Box mAP50 | 0.413 | 0.428 |
| Box mAP50-95 | 0.245 | 0.238 |
| Image-presence macro F1 at confidence 0.25 | 0.918 | 0.933 |
| Normal controls with any disease prediction | 5 / 36 | 1 / 36 |

Image-presence F1 treats each class's strongest YOLO box as an image-level
prediction. Its only negatives are the 36 complete normal controls in each
split. Other disease images without that class label stay unknown. The macro
therefore covers six supported classes; plaque has no positive V2 supervision
and is excluded. These scores show strong separation from the included normal
controls, but do not measure false alarms on a broad, independently collected
healthy-mouth population.

| Class | Positive test images | Image F1 | Box AP50-95 |
| --- | ---: | ---: | ---: |
| Caries | 57 | 0.954 | 0.455 |
| Calculus | 52 | 0.980 | 0.311 |
| Hypodontia | 30 | 0.846 | 0.105 |
| Mouth ulcer | 78 | 0.901 | 0.191 |
| Tooth discoloration | 35 | 0.941 | 0.146 |
| Gingivitis | 120 | 0.974 | 0.219 |

The gap is now measured instead of guessed: image presence is strong across
these six labels, while box localization remains much weaker for hypodontia,
discoloration and gingivitis. Full per-source JSON reports remain in the local
run folders; the compact epoch series and the final per-class summary above are
the published result artifacts.

## Scan

Copy the selected checkpoint and its matching `best.provenance.json` to
`ml/checkpoints/toothpic_detector/`, or set `TOOTHPIC_DETECTOR_CHECKPOINT` to the
checkpoint path with its sidecar alongside it. Set `TOOTHPIC_ML_PYTHON` when the
ML interpreter is outside `ml/.venv`. `TOOTHPIC_DETECTOR_DEVICE` defaults to
`cpu` and may be set to `0` for CUDA.

Scan loads the checkpoint in the separate ML worker. Input is limited to JPEG,
PNG or WebP, 10 MiB and 25 million pixels. Scores are uncalibrated. An empty
result does not establish oral health. The app does not save the photo or send
it to the conversation provider.

## Historical V1 controlled runs

The two completed YOLO11s runs use the official manifest
`b897a7b5e246d9c770d73f909e5314493a9a6df2abde52fac5f256878c096cb4`, seed 42,
50 epochs, batch 8 and 640px images. Their epoch metrics and configurations
are in `ml/runs/detection/canonical_yolo11s_baseline/` and
`ml/runs/detection/canonical_yolo11s_standard/`.

| Validation metric | Partial loss | Standard loss |
| --- | ---: | ---: |
| Box mAP50 | 0.169 | 0.331 |
| Box mAP50-95 | 0.077 | 0.150 |
| Image micro recall at 0.25 | 0.677 | 0.611 |

The standard-loss checkpoint from epoch 44 was selected using validation
box mAP50-95. It improved AP50 for all seven classes and had lower image recall
at the fixed threshold. The selected checkpoint SHA-256 is
`00eac1b5e445f2e15e1447c8b0d4569a6b89bf3411c5bcf93768e1d190ff1446`.
Validation reports are in the corresponding `_val` directories. Positive-only
labels limit interpretation of false positives and image-level precision.

## Final test

The selected checkpoint was evaluated once on the frozen test split. Box mAP50
was 0.289 and mAP50-95 was 0.127. Image micro recall at confidence 0.25 was
0.596. The [test report](../ml/runs/detection/canonical_yolo11s_standard_test/metrics.json)
contains the full metrics and checkpoint hashes.

| Class | Validation AP50 | Test AP50 | Test image recall |
| --- | ---: | ---: | ---: |
| Caries | 0.344 | 0.312 | 0.643 |
| Calculus | 0.159 | 0.109 | 0.181 |
| Hypodontia | 0.149 | 0.221 | 0.471 |
| Mouth ulcer | 0.548 | 0.523 | 0.849 |
| Tooth discoloration | 0.411 | 0.191 | 0.537 |
| Gingivitis | 0.315 | 0.359 | 0.764 |
| Plaque | 0.389 | 0.308 | 0.759 |

The [epoch chart](../ml/results/canonical_yolo11s_comparison.png) can be regenerated
with `ml\.venv\Scripts\python.exe -B scripts\dental\plot_dental_training.py`.
Scan uses the selected checkpoint and its provenance sidecar in
`ml/checkpoints/toothpic_detector/`. The model remains experimental. Its scores
are uncalibrated and the results do not establish clinical performance.

## Investigation

The [validation metric snapshot](../ml/results/dental_metric_snapshot/image_recall.png)
shows image-level recall at confidence 0.25. The
[box confusion matrix](../ml/results/dental_metric_snapshot/box_confusion.png)
and [box metrics](../ml/results/dental_metric_snapshot/box_metrics.png) describe
localization and class agreement. Image-level precision and F1 are unavailable
because unlabelled classes are unknown. The snapshot uses saved validation
metrics without running inference. Regenerate it with
`ml\.venv\Scripts\python.exe -B scripts\dental\plot_dental_metric_snapshot.py`

The [validation prediction review](ml/CANONICAL_VISUAL_REVIEW.md) includes
contact sheets, source-level counts and examples of box disagreement. It uses
the selected checkpoint on validation only.

The [quality experiments](ml/DENTAL_SOURCE_QUALITY.md) compare source geometry,
label coverage, class sampling and input resolution on the fixed validation split.

The [box consistency audit](data/DENTAL_BOX_CONSISTENCY.md) compares aligned
source geometry and records a training-only repair preview. The frozen
population and the reported scores are unchanged.

- 8,076 of 8,889 training photos have one labeled class. Partial loss masks
  negative feedback for absent classes. Standard loss improved box AP50 for
  every class and reduced image recall at confidence 0.25.
- Calculus has 43 ODS training photos and 145 validation photos. At the
  standard model's epoch-28 checkpoint, only 1 of 185 ODS calculus boxes
  matched at confidence 0.25 and IoU 0.5. ODS validation boxes also cover
  substantially larger normalized regions than `dental_dataset` boxes.
- Of 605 hypodontia training photos, 532 have unverified preprocessing.
  Validation has 22 positive photos and 33 boxes. The epoch-28 audit matched
  3 boxes at the same operating point.
- At epoch 28, discoloration hit 30 of 42 positive validation photos and
  matched 156 of 353 boxes. Class presence and box agreement can diverge.
  The [interim audit](../ml/runs/detection/canonical_yolo11s_standard/validation_error_audit.json)
  records source counts and unmatched predictions. Unlabelled findings can
  produce unmatched predictions, so their correctness remains unknown.

## V1 and V2 test comparison

To compare the newer run with V1 under a closer setup match, the saved V1
`canonical_yolo11s_baseline` checkpoint was evaluated on its frozen test split
with the same evaluator as V2. Both runs use YOLO11s, partial-label mode, seed
42, 50 epochs, batch 8 and 640px inputs. V2 resumed its run at epoch 8 to add
image-presence tracking; the test comparison is descriptive, not a controlled
estimate of the effect of changing the dataset.

| Test result | V1 | V2 |
| --- | ---: | ---: |
| Test images | 1,049 | 355 |
| Box mAP50 | 0.167 | 0.428 |
| Box mAP50-95 | 0.076 | 0.238 |
| Image-presence macro F1 | unavailable | 0.933 across six supported classes* |

V2 has no plaque-positive test examples, so plaque is unscored. The frozen test
sets also have different sizes and source/class mixes; overlap between their
photo families has not been ruled out. The scores therefore show each model's
agreement on its own test population, not a paired result. V2's box AP increased
for each of its six supported classes, while mouth-ulcer image recall moved
from 0.848 to 0.821.

Checkpoint SHA-256: V1
`ca5d5ea0e72352c8b0dbadee000b437709697ac02736f53f99105dd5b8d26926`; V2
`c2ad80ba5e0623ae64baec2736fe06f5d5b1af9362c7224c4921ddf57d30aa4b`.

| Class | V1 AP50 / AP50-95 | V2 AP50 / AP50-95 | Image recall V1 / V2 |
| --- | ---: | ---: | ---: |
| Caries | 0.239 / 0.096 | 0.661 / 0.455 | 0.673 / 0.912 |
| Calculus | 0.086 / 0.037 | 0.439 / 0.311 | 0.380 / 0.962 |
| Hypodontia | 0.058 / 0.019 | 0.325 / 0.105 | 0.647 / 0.733 |
| Mouth ulcer | 0.325 / 0.140 | 0.468 / 0.191 | 0.848 / 0.821 |
| Tooth discoloration | 0.037 / 0.016 | 0.261 / 0.146 | 0.902 / 0.914 |
| Gingivitis | 0.293 / 0.148 | 0.416 / 0.219 | 0.851 / 0.950 |
| Plaque | 0.131 / 0.075 | unscored | 0.848 / unscored |

The V2 image F1 uses its annotated positive images and 36 complete normal
controls as negatives at confidence 0.25. V1 has no equivalent complete
negative population, so its positive-only image recall is not an F1 comparison.
The row-normalized box confusion plot includes unmatched predictions and boxes
at the validator operating point; incomplete annotations can make some apparent
false positives ambiguous.

- [Box AP comparison](data/dental_v1_v2_box_ap_test.png)
- [Image recall comparison](data/dental_v1_v2_image_recall_test.png)
- [Box confusion matrices](data/dental_v1_v2_box_confusion_test.png)
- [Per-class metrics CSV](data/dental_v1_v2_per_class_test_metrics.csv)

The inspected truth/prediction contact sheets are local-only because they
contain dental photographs. In the current checkout they are under
`ml/runs/detection/v1_v2_sameconfig_comparison/`.

*V2 image macro F1 is scoped to the six classes with test positives and the
complete normal controls; plaque is omitted because it has no positive test
examples.
