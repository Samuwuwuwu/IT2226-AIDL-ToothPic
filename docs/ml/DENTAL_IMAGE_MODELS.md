# Dental image and local-box pilots

These are research runs on the [frozen dental split](../data/DENTAL_CANONICAL.md).
They leave the official manifest, detector and Scan unchanged. The classifier
predicts seven image labels. The local-box pilot predicts caries, calculus and
mouth ulcer. Neither output is clinically verified.

## Source rules

[`label_harmonization.py`](../../ml/src/aidl_ml/detection/label_harmonization.py)
defines the proposed uses. The [source audit](../../ml/results/dental_label_harmonization_v1/source_policy.csv)
lists source labels, mappings, box counts, image counts and median area for
training and validation. Aligned evidence can appear under several sources.

- `dental_dataset` uses `calculustooth stain` for calculus. A combined label
  alone cannot tell us which finding is present. The image loss masks that
  calculus pair unless another aligned source supports it. The local-box view
  excludes photos with an unsupported local target.
- ODS calculus remains an image positive and is treated as coarse for boxes.
  Its sampled masks cover small patches or broad regions, and the selected
  detector had very low box agreement on ODS. `lesi`, `focused_calculus`,
  `teeth_calculus`, `oral_diseases_2` and `lna_v6` are local-box candidates.
- Caries and ulcer have source-specific local candidates in `LOCAL_SOURCES`.
  `yolo_dental` caries often marks a small tooth region. `dental_dataset`
  caries and `oral_detector` caries stay coarse in this pilot.
- Gingivitis and plaque cover variable gum or tooth regions. Tooth
  discoloration often marks a whole tooth. Keep their image labels and treat
  their boxes as coarse evidence. Hypodontia and missing-tooth labels stay
  image-level because their boxes can mark a gap or a broader region.
- School pseudo-labels can contribute image positives in training. They do not
  qualify as local-box evidence. No source rule establishes clinical truth.

The source choices came from training reference sheets and the existing source
audit. They are hypotheses about annotation style. The original annotations
and their provenance remain available in the canonical manifest.

## Image classifier

[`image_classifier.py`](../../ml/src/aidl_ml/detection/image_classifier.py) trains
an ImageNet-initialized ResNet18 with seven independent outputs. It uses 8,889
training photos, 224px letterboxing, training-only horizontal flips, AdamW,
seed 42 and 12 epochs. Class weights use training counts. Unrecorded pairs
receive weight 0.25 as weak negatives. Combined-only calculus pairs have zero
weight. The source data has no verified negative coverage, so these scores
measure agreement with recorded labels. They cannot establish disease absence.

The [metrics](../../ml/results/dental_image_classifier_pilot_v1.json) include
every epoch, class AP, threshold metrics and the detector comparison. Epoch 11
was selected on the same 1,059 validation photos. The [chart](../../ml/results/dental_image_classifier_pilot_v1.png)
shows harmonized image AP. The detector scores each class by its highest box
score on the photo, with a confidence floor of 0.001.

| Class | Classifier AP | Detector image AP |
| --- | ---: | ---: |
| Caries | 0.974 | 0.950 |
| Calculus | 0.452 | 0.335 |
| Hypodontia | 0.649 | 0.515 |
| Mouth ulcer | 0.993 | 0.977 |
| Tooth discoloration | 0.754 | 0.743 |
| Gingivitis | 0.968 | 0.968 |
| Plaque | 0.711 | 0.646 |
| Macro AP | 0.786 | 0.733 |

The [within-source comparison](../../ml/results/dental_classifier_sources_v1/within_source.csv)
has 17 source/class pairs with at least five positive and five unlabelled
photos. ODS calculus AUC was 0.681 for the classifier and 0.511 for the
detector. The detector won several other pairs. Many source/class pairs lack
both outcomes, so the overall AP gain may partly reflect source recognition.
One seed and validation checkpoint selection add uncertainty.

The [frozen test comparison](../../ml/results/dental_image_classifier_test_v1.json)
used all 1,049 test photos after checkpoint selection. Macro image AP was 0.788
for the classifier and 0.767 for the detector. Calculus and plaque improved,
while hypodontia fell from 0.758 to 0.660 and discoloration from 0.693 to 0.623.
The test split has been used in earlier project work, so it is not an independent
external benchmark.

The `ml/runs/classification/dental_resnet18_harmonized_s42/gradcam/` sheets
are local exploratory output. The highest-scoring positive and unlabelled
example for each class often activate broad regions or image cues. They provide
no validated lesion boundaries. Unlabelled examples may contain the finding.

The [research inference command](../../ml/src/aidl_ml/detection/image_inference.py)
checks the checkpoint hash and class order before returning uncalibrated scores.
It has no Scan or API integration.

## Local-box comparison

The question was whether the source-selected boxes would train a better local
detector. [`experiment_dental_localization.py`](../../scripts/dental/experiment_dental_localization.py)
compares three-class YOLO11s runs from the same pinned pretrained weights. The
mixed run used 8,889 unique photos. The source-selected run used 4,061 photos
from 3,938 families, repeated to 8,889 presentations per epoch. Both ran 10
epochs with seed 42, batch 16 and the same 1,059 validation photos and original
local-class boxes. Training views were temporary.

| Box metric | Mixed val | Selected val | Mixed test | Selected test |
| --- | ---: | ---: | ---: | ---: |
| mAP50-95 | 0.1083 | 0.1115 | 0.0884 | 0.1000 |
| Caries AP50-95 | 0.0939 | 0.1106 | 0.0760 | 0.1059 |
| Calculus AP50-95 | 0.0444 | 0.0144 | 0.0386 | 0.0047 |
| Mouth ulcer AP50-95 | 0.1866 | 0.2094 | 0.1507 | 0.1893 |

The [metrics and epoch histories](../../ml/results/dental_localization_pilots_v1.json)
and [curves](../../ml/results/dental_localization_pilots_v1.png) show a small
overall gain with a large calculus loss. The [frozen test scores](../../ml/results/dental_localization_test_v1.json)
use the same 1,049 photos as the classifier test. At confidence 0.25 and IoU 0.5, the
[source breakdown](../../ml/results/dental_localization_sources_v1/source_metrics.csv)
found 499 of 1,792 caries boxes with the selected run versus 268 with mixed.
For ODS calculus the runs matched 0 and 1 of 185 boxes respectively. For
`oral_diseases_2` calculus they matched 6 and 1 of 72. These counts describe
reference agreement at one threshold. They do not establish precision.

The paired sheets in `ml/runs/detection/dental_local_visual_pair_v1/` show
the same 24 family-distinct validation photos for each run. On one
`oral_diseases` ulcer example, the selected run's box overlaps the reference
closely while the mixed box lands beside it. The ODS calculus examples often
have no matching prediction in either run. Some photos without a local label
receive predictions, and their correctness is unknown.

The selected run also changed the source mix, class counts and number of
background-only photos. This comparison cannot isolate box quality from those
changes. Keep the source rules as an experimental view and retain the official
detector. The classifier is a promising parallel research model, and its
source-level results need independent validation before Scan integration.

## Visual sample

The local `ml/runs/detection/dental_unverified_review_sample_v1/` contains 140
family-distinct selections, 15 recorded positives per class and 35 additional
photos. The sheets were visually inspected. Some `oral_diseases_2` hypodontia
examples had strong white clipping and tilted views despite their
`source_unaugmented` status. Four examples and their recorded white fractions
are in the local `visual_notes.json`. The existing 0.90 white-fraction rejection
threshold did not reject them. The source status cannot establish the complete
upstream processing history. No frozen split was changed.

This sample has no clinician-verified positive or negative labels. It cannot
serve as an independent clinical benchmark. No diagnosis or corrected box was
assigned during visual inspection.

## Reproduce

Run from the repository root in the ML environment. Obtain the pinned
torchvision ResNet18 weights at the path below before training. The SHA-256 is
recorded in the metrics. Use fresh output paths.

```powershell
$env:PYTHONPATH = "$PWD\ml\src"
ml\.venv\Scripts\python.exe -m aidl_ml.detection.image_classifier --weights ml\checkpoints\torch\hub\checkpoints\resnet18-f37072fd.pth --output ml\runs\classification\dental_resnet18_new --detector ml\checkpoints\toothpic_detector\best.pt --workers 2
ml\.venv\Scripts\python.exe -B scripts\dental\review_dental_image_classifier.py --policy-audit --output ml\results\dental_policy_new
ml\.venv\Scripts\python.exe -B scripts\dental\review_dental_image_classifier.py --sample --output ml\runs\detection\dental_review_new
ml\.venv\Scripts\python.exe -B -m aidl_ml.detection.image_inference --run ml\runs\classification\dental_resnet18_new --image path\to\photo.jpg
ml\.venv\Scripts\python.exe -B scripts\dental\experiment_dental_localization.py --mode mixed --output ml\runs\detection\local_mixed_new
ml\.venv\Scripts\python.exe -B scripts\dental\experiment_dental_localization.py --mode gold --output ml\runs\detection\local_gold_new
ml\.venv\Scripts\python.exe -B scripts\dental\review_canonical_predictions.py --local-pair ml\runs\detection\local_mixed_new ml\runs\detection\local_gold_new --output ml\runs\detection\local_visual_new
ml\.venv\Scripts\python.exe -B scripts\dental\plot_dental_training.py --runs ml\runs\detection\local_mixed_new ml\runs\detection\local_gold_new --output ml\results\local_new.png
ml\.venv\Scripts\python.exe -B -m aidl_ml.detection.image_inference --test --run ml\runs\classification\dental_resnet18_new --detector ml\checkpoints\toothpic_detector\best.pt --device cuda --output ml\results\image_test_new.json
ml\.venv\Scripts\python.exe -B scripts\dental\review_canonical_predictions.py --local-test ml\runs\detection\local_mixed_new ml\runs\detection\local_gold_new --output ml\results\local_test_new.json
ml\.venv\Scripts\python.exe -B scripts\dental\audit_dental_source_quality.py --pilot mixed=ml\runs\detection\local_mixed_new --pilot gold=ml\runs\detection\local_gold_new --output ml\results\local_sources_new
```

The [lint-only revision patch](../archive/data/dental_image_classifier_before_lint.patch)
restores the exact training script used for the recorded hash. Apply it with
`git apply` in a clean working copy if exact file bytes are needed.
