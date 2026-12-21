# Multi-condition detection training

The current source-only dataset is built and verified with the
[canonical dental pipeline](data/DENTAL_CANONICAL.md). The commands and metrics
below describe earlier experiments and their original populations.

The [independent split audit](data/DENTAL_FAMILY_SPLITS.md#cross-split-copies-found)
found transformed copies across earlier splits. Previous metrics and localization
reviews describe the existing checkpoint and references. Their generalization
estimates may be inflated. No training has been run on the canonical dataset.

The historical standard and partial-label runs reached validation mAP50:95 of 0.240 and 0.170
respectively. Their [comparison metrics](../ml/results/detection_v1/standard_comparison_metrics.json)
and [partial metrics](../ml/results/detection_v1/partial_validation_metrics.json)
are available for reference. Commands below preserve the earlier protocol for
reproduction. Use the canonical guide for the new dataset.

ToothPic trains a seven-class YOLO11 detector from spatial annotations. The
six-class school CNN remains a separate image-classification baseline.
Detection is experimental and requires independent clinical evaluation.

## Disagreement-filtered view and image-level evaluation

The agreement filter removes a whole photo family from its assigned split when
different sources give a possible conflicting class at IoU 0.75 or greater, or
matched boxes differ in area by at least 3x with at least 80% containment of
one box. The class pairs checked are listed in `detection/quality.py`.
Reasons can overlap. These are geometric review signals. Some overlapping
conditions can coexist, and the filter cannot find every incorrect label.
No source images are deleted, no families move between splits, and the filtered
test set has a different population from the parent test set. Patient separation
remains unverified. Training stays paused pending a decision on dataset quality.

Build the view from the frozen v3 registry and existing source export. The
commands require new output paths if these directories already exist.

```powershell
$env:PYTHONPATH = "$PWD\ml\src"
ml\.venv\Scripts\python.exe -m aidl_ml.detection.agreement_split build --output data\splits\dental_family_agreement_v1
ml\.venv\Scripts\python.exe -m aidl_ml.detection.agreement_split view --split-dir data\splits\dental_family_agreement_v1 --base data\detection\v3_source --output data\detection\v3_family_agreement
ml\.venv\Scripts\python.exe -m aidl_ml.detection.image_metrics --data data\detection\v3_family_agreement\dataset.yaml --checkpoint ml\runs\detection\source_baseline\weights\best.pt --output ml\runs\detection\agreement_image_validation_new --device 0 --batch 16 --confidence 0.25 --by-source
```

Image-level multilabel evaluation counts a class once per photo when any box
reaches the confidence threshold. It ignores box position and number of boxes.
Precision, recall and F1 compare this set of classes with the available labels.
An absent label within the union of source scopes is an assumed negative.
Outside that scope it is unknown and excluded. Even within scope, unmarked
findings can exist, so these are agreement proxies. The report includes counts
of unknown pairs and predictions and per-source summaries. Sources may share
photos. The [validation report](../ml/results/detection_agreement_v1/image_validation_metrics.json)
uses the existing standard checkpoint, 640px and confidence 0.25.
Its micro F1 is 0.811 and macro F1 is 0.792. The same checkpoint scored
0.499 mAP50 and 0.252 mAP50:95 on the filtered validation boxes in the
[box report](../ml/results/detection_agreement_v1/box_validation_metrics.json).
The reference set changed, so this does not show a model improvement.

The regular evaluator also reports image-level metrics by default. Use
`--skip-image-level` to omit the extra prediction pass. Test evaluation requires
`--split test --confirm-final-test` after model selection.

### Image-level threshold selection

The [calibration results](../ml/results/detection_calibration_v1/frozen.json)
freeze the standard checkpoint by SHA-256 and select one threshold per class
using validation F2. The checkpoint copy is in
`ml/checkpoints/detection_calibration_v1/best.pt`. F2 gives recall more weight
than precision. The [validation comparison](../ml/results/detection_calibration_v1/validation_metrics.json)
includes fixed 0.25, F1-selected and F2-selected thresholds. The
[sweep](../ml/results/detection_calibration_v1/validation_sweep.csv) uses
0.01 increments from 0.01 to 1.00 and favors the higher threshold on ties.
Classes with no achievable true positives fall back to 0.25.

Scores are the maximum confidence per class after class-aware NMS. A null
in the local score files means no box for that class survived the 0.01 floor
and postprocessing. Thresholds cannot recover detections below the floor.
The fixed and tuned scores use the same predictions. Unknown image-class pairs
are excluded, and missing labels within assumed source coverage count as
negatives. These estimates depend on incomplete annotations.

The [single test comparison](../ml/results/detection_calibration_v1/test_metrics.json)
was run after the freeze. The test-start record prevents a repeat with this
frozen artifact. Filtered test families were selected using annotation
disagreements, and patient independence is unverified. Do not use test results
to select new thresholds. A new comparison needs a fresh independent holdout.

The commands below record the run. The output directories already exist locally.
For a new experiment, use new output paths and a fresh holdout for final testing.

```powershell
$env:PYTHONPATH = "$PWD\ml\src"
ml\.venv\Scripts\python.exe -m aidl_ml.detection.image_metrics --data data\detection\v3_family_agreement\dataset.yaml --checkpoint ml\runs\detection\source_baseline\weights\best.pt --output ml\runs\detection\calibration_validation_v1 --device 0 --batch 16 --imgsz 640 --confidence 0.01 --by-source
ml\.venv\Scripts\python.exe -m aidl_ml.detection.calibration freeze --validation ml\runs\detection\calibration_validation_v1 --checkpoint ml\runs\detection\source_baseline\weights\best.pt --output ml\results\detection_calibration_v1 --objective f2 --device 0 --batch 16
ml\.venv\Scripts\python.exe -m aidl_ml.detection.calibration test --frozen ml\results\detection_calibration_v1\frozen.json --checkpoint ml\checkpoints\detection_calibration_v1\best.pt --output ml\runs\detection\calibration_test_v1
```

Local per-image scores are in `ml/runs/detection/calibration_validation_v1/validation_scores.jsonl`
and `ml/runs/detection/calibration_test_v1/test_scores.jsonl`.

### Localization review

The [validation audit](../ml/results/localization_audit_v1/summary.json) compares
the standard checkpoint at 0.25 with the frozen image-level F2 thresholds on
the same 1,185 photos. The [chart](../ml/results/localization_audit_v1/localization_tradeoff.png)
shows box-level recall and scope-adjusted precision by class. The
[coverage chart](../ml/results/localization_audit_v1/localization_coverage.png)
separates strict, center-only and unmatched references. The
[source chart](../ml/results/localization_audit_v1/localization_sources.png)
attributes each merged reference to its recorded source. The
[local contact sheets](../ml/runs/detection/localization_review_v3/index.html)
show selected references and predictions. Green marks references and orange
marks the selected prediction. Other predictions are hidden for readability.

Strict agreement requires the same class and IoU of at least 0.50, with
one-to-one matching by descending IoU. The center check additionally pairs
remaining boxes when either center lies inside the other box. A large box can
pass this check. Source coverage is assumed, and unmatched predictions outside
that coverage are excluded from scope-adjusted precision. Even within scope,
annotations may be incomplete. These measures describe agreement with the
available references. They cannot establish clinical correctness.

At 0.25, 2,738 predictions matched 1,780 of 3,774 references strictly. At the
F2 thresholds, 9,635 predictions matched 2,652. Strict recall rose from 47.2%
to 70.3%, while scope-adjusted precision fell from 66.4% to 29.0%. The center
check recovered another 273 and 564 references respectively. Of the 564 F2
center-only pairs, 295 predictions had over twice the reference area. Image
recognition improved on the same predictions, from 71.9% to 95.7% recall.
The F2 thresholds target presence in a photo and are unsuitable as default
box-display thresholds without further validation.

The two visual passes covered 224 cards from 151 distinct photos. Samples were
stratified by class and outcome, with source diversity preferred. They include
strict matches, low-score matches, center-only matches, unmatched predictions,
out-of-scope predictions and missed references. The final gallery contains 168
cards. The first pass is retained locally in `localization_review_v2`. Examples
show broad gumline boxes against smaller references, ambiguous stains and
deposits, and occasional predictions away from the mouth. This review was
qualitative and has no clinician adjudication. The sample cannot estimate the
frequency of genuine clinical errors.

Examples in the gallery include `img_e692cd5ef80d` (caries, score 0.221,
IoU 0.86), where a low-score prediction closely follows the reference, and
`img_e657e826e752` (calculus, IoU 0.01), where a broad prediction covers a
tiny reference near the crop edge. In `img_b42e30bbe151` a gingivitis box spans
several teeth while the selected reference is much smaller. The caries image
`img_ac12852f3c13` is a teaching illustration. The ulcer prediction in
`img_4800cdc720e5` falls on the cheek outside the mouth. These are visual
observations and carry no independent clinical labels.

Reproduce from the repository root using new output paths. The checkpoint
must match the frozen calibration hash. Analysis verifies the agreement view
and reuses the saved predictions without training or evaluating the test set.

```powershell
$env:PYTHONPATH = "$PWD\ml\src"
ml\.venv\Scripts\python.exe -m aidl_ml.detection.localization_audit infer --checkpoint ml\checkpoints\detection_calibration_v1\best.pt --output ml\runs\detection\localization_audit_new --device 0 --batch 16
ml\.venv\Scripts\python.exe -m aidl_ml.detection.localization_audit analyze --checkpoint ml\checkpoints\detection_calibration_v1\best.pt --run ml\runs\detection\localization_audit_new --output ml\runs\detection\localization_review_new --per-group 4
ml\.venv\Scripts\python.exe scripts\plot_localization_audit.py --report ml\runs\detection\localization_review_new\summary.json --output ml\runs\detection\localization_review_new\localization_tradeoff.png --coverage-output ml\runs\detection\localization_review_new\localization_coverage.png --source-output ml\runs\detection\localization_review_new\localization_sources.png
```

Use separate validation criteria for image alerts and displayed boxes. Review
source-specific annotation coverage and box conventions before choosing box
thresholds. Training remains paused.

## Data and supervision

The frozen parent protocol is [dental_family_v3](data/DENTAL_FAMILY_SPLITS.md),
seed 42. It contains 9,981 training, 1,248 validation and 1,248 test photo families.
The default working view, `v3_family_agreement`, excludes whole families with
cross-source label or extent disagreements. It retains 9,532 training, 1,185
validation and 1,180 test families. The parent assignments and source files are
unchanged. The [filter summary](../ml/results/detection_agreement_v1/split_summary.json)
records exclusion reasons, which can overlap.
Original source splits remain in the registry as provenance. The pooled split
can place original source-test images in training, so those source tests are
no longer independent. Known photo families stay together. Patient identity
is unavailable and patient separation is unverified.

The stable class order is `caries`, `calculus`, `hypodontia`, `mouth_ulcer`,
`tooth_discoloration`, `gingivitis`, `plaque`. Missing tooth maps to
hypodontia. The registry retains original names, geometry, excluded findings,
source references and original splits. The exporter validates frozen manifest
hashes and source image hashes. The agreement view references the existing v3
images and writes separate labels under `data/detection/`. Original images and
archives remain unchanged.
The [export audit](../ml/results/detection_export_v3.json) records counts,
source scopes and the cross-split family check. V1 and v2 remain historical.

Source annotations take priority over school proposals. The source-only
export excludes school pseudo-labels. A separate supplement references the
source working copy and adds the 165 training-only pseudo families. It
requires explicit opt-in. Pseudo-labels remain secondary supervision and never
enter validation or test.

## Loss and evaluation

The standard YOLO baseline uses its usual background classification loss.
This can penalize unannotated findings. The experimental partial loss masks
classification negatives for classes outside the source scope or absent from
the image's annotations. Assigned positives always contribute. Within an
annotated class, other anchors still act as negatives, so incomplete marking
of individual instances remains a limitation. Box regression and assignment
follow the pinned Ultralytics implementation. Multi-image augmentation is
disabled so each image retains its coverage mask. Source scopes are explicit
assumptions in `ml/src/aidl_ml/detection/data.py`; they do not establish
exhaustive annotations.

Use validation to select the model. The evaluator reports per-class precision,
recall, AP50 and AP50:95, and can evaluate source-containing subsets with
class scopes. Images can belong to several sources. Missing reference boxes
can make correct predictions appear false positive. The local review gallery
shows reference and predicted boxes and ranks apparent mismatches. Its
unmatched predictions are not confirmed errors. Test evaluation requires an
explicit final-test flag after selection.

The [standard validation audit](../ml/results/detection_v1/standard_validation_audit.md)
includes per-source AP, annotation coverage and examples. Generate a local
class-stratified gallery with `python -m aidl_ml.detection.diagnostics` using
the checkpoint and output arguments in the audit. The gallery can contain
private dental images and stays outside Git.

The [box geometry audit](../ml/results/detection_v1/standard_box_geometry.md)
compares source extents on shared photos and measures center agreement at a
fixed confidence. Center agreement can reward oversized boxes. Tooth-level
evaluation requires tooth-instance or arch-position references.

## Family-merged annotations

The separate `v3_family_merged` view combines aligned source annotations for
each photo family. One representative per source and class supplies training
targets. Other copies remain linked evidence or are saved in
`unresolved_source_evidence`. This avoids counting augmented copies as new
findings. Separate instances stay separate. A broad box can be replaced by
multiple mostly contained, spatially distinct boxes from another source.
Strong one-to-one matches can combine extents. Ambiguous matches remain in
`related_evidence`. Geometry alone cannot establish tooth identity or clinical
correctness. The original registry and v3 splits remain unchanged. Test labels
are excluded from this view.

The merge retained 1,349 training and 179 validation variant boxes as unresolved
evidence. A further 185 training and 26 validation representative boxes had
ambiguous matches. These boxes do not become separate targets. Visual samples
still showed overlapping gingivitis regions and uncertain gap boundaries.

The [export summary](../ml/results/detection_family_merge_v2/export.json) records
34,921 training and 4,465 validation boxes across 9,981 and 1,248 images.
The unchanged standard checkpoint scored 0.475 mAP50 and 0.237 mAP50:95 on
these labels, compared with 0.483 and 0.240 on the original labels. Changing
references changes the score. This comparison cannot establish which labels
are clinically correct. Training remains paused.

The earlier [instance merge](../ml/results/detection_family_instances/export.json)
is reproducible with `--policy instances-v1`. Its validation metrics remain
available as a historical comparison.

Generate and evaluate the earlier merged view from the repository root. It reuses v3
images and requires the ToothPic entrypoints to load its separate labels.

```powershell
$env:PYTHONPATH = "$PWD\ml\src"
ml\.venv\Scripts\python.exe -m aidl_ml.detection.family_merge --output data\detection\v3_family_merged
ml\.venv\Scripts\python.exe -m aidl_ml.detection.evaluate --checkpoint ml\runs\detection\source_baseline\weights\best.pt --data data\detection\v3_family_merged\dataset.yaml --output ml\runs\detection\family_merged_by_source_eval --device 0 --batch 16 --by-source
```

Use new output names when rerunning. The merged view is experimental and is not
the default training input. Inspect source disagreements before resuming training.

## Box conventions and quality gate

These are the intended units for reviewing boxes. Source annotations still vary
in extent and completeness. The exporter does not infer clinical labels or
rewrite every source box to fit these conventions.

| Class | One box covers |
| --- | --- |
| Caries | One visible lesion on a tooth surface. |
| Calculus | One distinct deposit on a tooth surface. |
| Hypodontia | One visible missing-tooth gap or identifiable arch position. The image alone does not establish the cause. |
| Mouth ulcer | One visible ulcer. Separate ulcers remain separate. |
| Tooth discoloration | One visibly discolored tooth crown. |
| Gingivitis | One contiguous visibly inflamed gum region. |
| Plaque | One contiguous visible plaque region on a tooth surface. |

`v3_family_quality` reuses the family-merged images and consolidates six
near-identical same-class training targets. Their original records remain in
`deduplicated_targets`. Separate findings and cross-class disagreements remain.
The [quality audit](../ml/results/detection_family_quality_v1/audit.json) checks
split and file integrity, box geometry, possible class conflicts, alignment,
source extent differences and missing references within source scopes. Counts
are flags or evidence events and can repeat within a photo. Missing references
do not prove that a condition is absent.

The audit found 11 high-overlap cross-source class disagreements across 8 photos,
all in training. Examples include caries versus discoloration and calculus
versus discoloration. The [critical cases](../ml/results/detection_family_quality_v1/critical.json)
identify the affected families and source labels. The audit also flagged 1,025 alignment events and 1,528 unresolved
source variants. These are review signals, not confirmed errors. The structural
checks passed, but the training gate failed. Source coverage and clinical
correctness remain unverified. The gate blocks invalid labels, near-identical
same-class targets and high-overlap confusable classes without shared source
support. It cannot certify complete annotation or patient separation.

The unchanged checkpoint was evaluated on validation only. The
[strict metrics](../ml/results/detection_family_quality_v1/metrics.json) give
0.475 mAP50 and 0.237 mAP50:95. At confidence 0.25, strict IoU 0.50 recall was
44.7%. Allowing mutual center containment raised it to 49.0%. The
[location comparison](../ml/results/detection_family_quality_v1/agreement.json)
also reports per-class and source subsets. Center agreement can reward oversized
boxes and cannot prove that the correct tooth was found. Source subsets overlap.

Build the view and generate local contact sheets from the repository root. Choose
new output paths if they already exist. The sheets contain private images and
stay outside Git.

```powershell
$env:PYTHONPATH = "$PWD\ml\src"
ml\.venv\Scripts\python.exe -m aidl_ml.detection.quality_view --output data\detection\v3_family_quality
ml\.venv\Scripts\python.exe -m aidl_ml.detection.quality --output ml\runs\detection\quality_audit_new --examples 12
ml\.venv\Scripts\python.exe -m aidl_ml.detection.location_agreement --checkpoint ml\runs\detection\source_baseline\weights\best.pt --output ml\runs\detection\quality_location_new
ml\.venv\Scripts\python.exe -m aidl_ml.detection.evaluate --checkpoint ml\runs\detection\source_baseline\weights\best.pt --data data\detection\v3_family_quality\dataset.yaml --output ml\runs\detection\quality_eval_new --device 0 --batch 16 --by-source
```

Open `quality_audit_new/critical_review/index.html`, `quality_audit_new/review/index.html`
and the location run's `review` directory locally. Resolve critical disagreements and investigate alignment and
coverage before rebuilding and auditing. Merged training requires a passing
`--quality-report` matching the current files and images. The current report
cannot be used to start training.

## Windows setup and export

Run these PowerShell commands from the repository root. Existing local source
archives and the [registry](data/DENTAL_REGISTRY.md) are required. Downloaded
weights and generated data stay gitignored.

```powershell
$env:PYTHONPATH = "$PWD\ml\src"
ml\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
ml\.venv\Scripts\python.exe -m pip install -e "ml[detector,test]"
ml\.venv\Scripts\python.exe scripts\build_dental_pooled_splits.py --verify --verify-images
ml\.venv\Scripts\python.exe -m aidl_ml.detection.data --output data\detection\v3_source
ml\.venv\Scripts\python.exe -m aidl_ml.detection.audit --report ml\results\detection_export_v3.json
```

Export refuses to overwrite an existing directory. For a fresh export choose
another output path and pass its `dataset.yaml` to training and its directory
to the audit. The source images are read from their existing archives.

Download the official YOLO11 weights once into `ml/checkpoints/yolo11/`.

```powershell
New-Item -ItemType Directory -Force ml\checkpoints\yolo11 | Out-Null
Invoke-WebRequest https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt -OutFile ml\checkpoints\yolo11\yolo11n.pt
Invoke-WebRequest https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.pt -OutFile ml\checkpoints\yolo11\yolo11s.pt
```

## Historical training commands

These reproduce the earlier source-only experiments. Training remains paused
pending the quality checks above.

```powershell
ml\.venv\Scripts\python.exe -m aidl_ml.detection.train --data data\detection\v3_source\dataset.yaml --model ml\checkpoints\yolo11\yolo11n.pt --epochs 1 --batch 4 --imgsz 416 --sample-train 64 --sample-val 16 --name smoke
ml\.venv\Scripts\python.exe -m aidl_ml.detection.train --data data\detection\v3_source\dataset.yaml --model ml\checkpoints\yolo11\yolo11s.pt --mode standard --epochs 15 --batch 16 --imgsz 640 --name source_baseline
ml\.venv\Scripts\python.exe -m aidl_ml.detection.train --data data\detection\v3_source\dataset.yaml --model ml\checkpoints\yolo11\yolo11s.pt --mode partial --epochs 15 --batch 16 --imgsz 640 --name source_partial
ml\.venv\Scripts\python.exe -m aidl_ml.detection.evaluate --data data\detection\v3_family_agreement\dataset.yaml --checkpoint ml\runs\detection\source_baseline\weights\best.pt --output ml\runs\detection\baseline_eval --by-source
ml\.venv\Scripts\python.exe -m aidl_ml.detection.evaluate --data data\detection\v3_family_agreement\dataset.yaml --checkpoint ml\runs\detection\source_partial\weights\best.pt --output ml\runs\detection\partial_eval --by-source
ml\.venv\Scripts\python.exe -m aidl_ml.detection.compare ml\runs\detection\baseline_eval\metrics.json ml\runs\detection\partial_eval\metrics.json --output ml\runs\detection\comparison.json
ml\.venv\Scripts\python.exe -m aidl_ml.detection.review --checkpoint ml\runs\detection\source_baseline\weights\best.pt --output ml\runs\detection\baseline_review
```

Use a new run name for each experiment. Defaults include seed 42, early
stopping patience 15 and checkpoint interval 10. Set `--device cpu` for CPU.
The run directory contains `args.yaml`, `results.csv`, checkpoints and
`experiment.json` with hardware, hashes and elapsed time. Resume an interrupted
run with `--resume <run>\weights\last.pt` and the original mode, dataset,
epochs, batch, resolution, seed, patience and save interval.
Ultralytics resumes from the saved training state. A finished checkpoint may
have its optimizer stripped.

Plot recorded validation metrics by epoch with the local Pillow installation.

```powershell
ml\.venv\Scripts\python.exe scripts\plot_detection_epochs.py --run "Standard=ml/runs/detection/source_baseline/results.csv" --run "Partial=ml/runs/detection/source_partial/results.csv" --output ml/results/detection_v1/epoch_metrics.png
```

After the dataset review and a new validation decision, the optional supplement
can be tested using the selected source-only mode. The previous selection
favored standard mode.

```powershell
ml\.venv\Scripts\python.exe -m aidl_ml.detection.supplement --output data\detection\v3_supplement
ml\.venv\Scripts\python.exe -m aidl_ml.detection.train --data data\detection\v3_supplement\dataset.yaml --allow-pseudo --model ml\checkpoints\yolo11\yolo11s.pt --mode standard --epochs 15 --batch 16 --imgsz 640 --name school_supplement
```

Evaluate the supplement against the same source-only validation set. Only
after model selection, use `--split test --confirm-final-test` with a new
evaluation output directory. Avoid repeated test evaluations.

## Local Scan inference

Set `TOOTHPIC_DETECTOR_CHECKPOINT` to the absolute path of a trusted selected
checkpoint before starting the API. Set `TOOTHPIC_ML_PYTHON` if the ML
interpreter is outside `ml/.venv`. `TOOTHPIC_DETECTOR_DEVICE` defaults to
`cpu` and may be set to `0` for CUDA. The default checkpoint location is
`ml/checkpoints/toothpic_detector/best.pt`. Only load trusted checkpoints.

```powershell
$env:TOOTHPIC_DETECTOR_CHECKPOINT = "$PWD\ml\runs\detection\source_baseline\weights\best.pt"
$env:TOOTHPIC_DETECTOR_DEVICE = "0"
.\start-dev.bat
```

Scan sends the selected image to the local API, which starts the separate ML
worker and returns normalized boxes, scores and checkpoint provenance.
The worker loads the model per request. Inputs are limited to JPEG, PNG or
WebP, 10 MiB and 25 million pixels. Scores are uncalibrated. An empty result
does not establish oral health. The app does not save photos or send them to the
conversation provider. The assistant does not yet receive photo findings.
