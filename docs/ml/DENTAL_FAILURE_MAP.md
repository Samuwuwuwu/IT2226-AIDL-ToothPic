# Dental failure map

This study tests which dental findings transfer to another source and which
errors come from missing labels or inconsistent boxes. It leaves the frozen
dataset, selected Scan checkpoint and product behavior unchanged. The study
uses the manifest identified by `b897a7b5e246d9c770d73f909e5314493a9a6df2abde52fac5f256878c096cb4`.

## What was tested

[`failure_map.py`](../../ml/src/aidl_ml/detection/failure_map.py) trains
seven-label image heads on cached ResNet18 features. Each fold holds out a
source and every family carrying its raster or merged annotation evidence.
The source challenge contains its directly linked train and validation images.
The official test split is excluded. At least 20 positive families in the
source and 20 remaining training families are required for an eligible cell.
Positive-only cells report recall and omit AP, AUC and F1. Unrecorded findings
are uncertain negatives, so apparent false positives need visual inspection.

The recipes compare baseline, full-weight normal examples, full-weight
cross-class negatives, source-balanced sampling, augmentation, and combinations.
The healthy recipes add an eighth image output. MIO healthy and school-normal
examples receive seven zero targets in the normal recipes. The eighth output
is positive on these examples and negative on recorded gingivitis. Other
healthy targets are masked. MIO gingivitis is included for the healthy recipes
and masked for the other seven findings. This is an experimental label
assumption. [MIO's dataset description](https://zenodo.org/records/22047269)
defines its image labels as healthy gingiva, gingivitis and periodontitis.
A healthy gum label does not certify every tooth or every condition.
One [clinical study](https://www.frontiersin.org/journals/immunology/articles/10.3389/fimmu.2021.716359/full)
enrolled 190 people with clinically healthy periodontium and occlusal caries.
This establishes that the labels can coexist, without establishing the caries
rate in MIO.
See the [CDC descriptions of cavities](https://www.cdc.gov/oral-health/about/cavities-tooth-decay.html)
and [gum disease](https://www.cdc.gov/oral-health/about/gum-periodontal-disease.html).

The matrix uses 25 epochs and seeds 42, 43 and 44. Its image heads share a frozen
encoder. The separate full ResNet18 runs use six epochs, 2,400 training
presentations per epoch and the same three seeds on ODS, oral_diseases_2 and
dental_dataset. All recipes use the same held images and non-held validation
selection. The combined and combined-healthy full CNN runs use the same sampled
images for each seed. Checkpoints are selected using non-held validation AP.
Training-only flips are shared, and the combined recipe adds mild rotation and
photometric changes. The `domain` command compares source-seen and source-held
heads on the same original validation rows with matched training counts.

[`failure_detector.py`](../../ml/src/aidl_ml/detection/failure_detector.py)
runs five source-held YOLO11s pilots for five epochs, 1,600 training images
and seed 42. The same 400 non-held validation images select the checkpoint
within each fold. Box AP50 uses confidence-ordered, one-to-one matching and
is an experimental metric. It differs from the official interpolated mAP50-95.
The fusion experiment reranks fixed boxes with image scores. The teacher pilot
replaces matched local boxes on training images only and retains every unmatched
box. Its teacher is the corresponding source-held detector and has seen the
training photos, so it cannot supply independent ground truth.

## Experiment log

The frozen-head comparisons below use the same source folds and three seeds.
The summary averages the six classes with scored transfer sources, after
averaging sources within each class. Plaque has no independent transfer AP.
Per-source values and seed variation are in `recognition.csv` and
`recognition_summary.csv`.

| Suspected problem | Change | Mean AP | What happened and what to do |
| --- | --- | ---: | --- |
| Reference | Baseline labels | 0.660 | Starting point for every comparison. |
| Too few normal mouths | Add full-weight normal labels | 0.650 | Ulcer and gingivitis fell. Normal labels alone did not solve transfer. |
| Other conditions trigger false positives | Give single-condition images full-weight negative targets | 0.661 | Caries rose 0.008 and gingivitis fell 0.009. Inspect matched pairs before expanding. |
| Both negative types are missing | Combine normals and cross-class negatives | 0.653 | Calculus fell 0.020. Keep the two changes separable. |
| Large sources dominate training | Balance source sampling | 0.668 | Gingivitis rose 0.011. Worth a full-CNN check. |
| Camera appearance drives predictions | Add geometry and photometry | 0.664 | Small gains and losses by class. Avoid aggressive color changes. |
| Sampling and appearance interact | Combine sampling, negatives and augmentation | 0.668 | Caries and ulcer each rose 0.019. Check against full-CNN source results below. |
| Healthy gums provide a useful separate target | Add normals, hard targets and an eighth output | 0.652 | Most disease classes fell. The output also co-fired with disease predictions. Keep it experimental. |
| Healthy supervision may help the combined recipe | Add the eighth output to the combined recipe | 0.668 | Gingivitis rose 0.006 against baseline, but hypodontia fell 0.005. Full-CNN results remain source dependent. |

## Recognition results

These are mean image AP across eligible sources with both positive and unknown
examples. Each source has equal weight. The variation is the standard deviation
of the three seed-level means. Positive-only sources are excluded from AP.

| Finding | Baseline | Combined | Combined with healthy output | Scored sources |
| --- | ---: | ---: | ---: | ---: |
| Caries | 0.706 +/- 0.009 | 0.725 +/- 0.001 | 0.725 +/- 0.004 | 9 |
| Calculus | 0.539 +/- 0.012 | 0.538 +/- 0.011 | 0.538 +/- 0.001 | 3 |
| Hypodontia | 0.640 +/- 0.009 | 0.639 +/- 0.003 | 0.635 +/- 0.015 | 4 |
| Mouth ulcer | 0.836 +/- 0.007 | 0.856 +/- 0.010 | 0.855 +/- 0.002 | 5 |
| Tooth discoloration | 0.440 +/- 0.012 | 0.451 +/- 0.008 | 0.446 +/- 0.012 | 3 |
| Gingivitis | 0.802 +/- 0.004 | 0.798 +/- 0.011 | 0.808 +/- 0.001 | 6 |
| Plaque | No independent transfer source | | | 0 |

The gains are modest and do not justify a blanket promotion. Source balancing
alone reaches 0.812 for gingivitis. The source-held ODS caries AP on the same
validation rows is 0.493 versus 0.780 with source-linked training. The equivalent
ODS calculus comparison is 0.618 versus 0.627. The dental_dataset discoloration
comparison is 0.412 versus 0.603 on only 12 positive and 36 unknown images.
These differences mix visual domain and label conventions. See `domain.csv`
for counts and all source comparisons.

On matched, same-source other-condition pairs, mean ranking accuracy rose from
0.769 to 0.796 for caries and 0.808 to 0.830 for gingivitis with the combined
healthy recipe. Discoloration fell from 0.637 to 0.619. These pairs use nearby
frozen image features and distinct families. An unrecorded condition can still
be present in the partner.

The healthy output is a separate sigmoid and can fire alongside a disease.
Across the 21 source folds and three seeds, the healthy recipe without source
balancing or augmentation averaged
0.646 MIO AP and 0.546 F1 at 0.5. The combined healthy recipe averaged 0.589 AP
and 0.119 F1. The same held MIO families recur across folds, so these averages
are descriptive. School-normal recall was 0.962 and 0.926 respectively. The
combined output also fired with a disease on 31.3% of school-normal examples on
average. This is a reason to keep the assumption in research views for now.

### Full CNN check

The full ResNet18 runs compare six epochs and three seeds. These are mean APs
over the held source's eligible classes with both positive and unknown examples.
The variation is the sample standard deviation across seed-level means.

| Held source | Baseline | Combined | Combined with healthy output |
| --- | ---: | ---: | ---: |
| ODS | 0.398 +/- 0.016 | 0.384 +/- 0.030 | 0.396 +/- 0.016 |
| oral_diseases_2 | 0.663 +/- 0.039 | 0.705 +/- 0.008 | 0.713 +/- 0.012 |
| dental_dataset | 0.445 +/- 0.024 | 0.483 +/- 0.028 | 0.479 +/- 0.045 |

The combined recipe helps on two held sources and loses ground on ODS. On
oral_diseases_2, caries rises from 0.543 to 0.623 with the healthy output.
On dental_dataset, hypodontia rises from 0.293 to 0.355, while caries stays at
0.690. These are bundled changes, so the gain cannot be attributed to the
healthy output alone. The combined and combined-healthy runs used identical
sampled image IDs for each seed.

The full CNN's MIO healthy AP was 0.563 +/- 0.097, 0.557 +/- 0.065 and
0.546 +/- 0.042 for the ODS, oral_diseases_2 and dental_dataset folds,
respectively. School-normal recall at 0.5 ranged from 0.913 to 0.957. MIO
families were held out, but MIO was present in training, so these scores do
not measure transfer to a new healthy-teeth source. Keep the healthy output
experimental until a suitable independent evaluation supports it.

## Box experiments

The five held-source YOLO pilots used one seed. The teacher student changed only
matched local training boxes. On held `oral_diseases_2`, caries AP50 moved from
0.087 to 0.105, calculus from 0.037 to 0.031, ulcer from 0.210 to 0.194 and
discoloration from 0.132 to 0.086. ODS calculus moved from 0.012 to 0.013.
This does not support replacing all boxes. The teacher saw the student training
photos, and a single seed cannot establish a reliable gain.

Reranking fixed detector boxes with image scores raised `dental_dataset`
discoloration AP50 from 0.026 to 0.073 with the combined healthy head, while
`oral_diseases_2` discoloration fell from 0.132 to 0.106. Reranking cannot fix
the box geometry. See `detector.csv` and `fusion.csv` in the results folder.

## What the pictures show

The local [detector sheets](../../ml/runs/failure_map_v1/detector_bank) show
reference boxes in green and predictions in orange. TP, FP and FN are relative
to recorded boxes. LOC pairs have a center match but miss IoU 0.5. Several
caries FP examples cover a visibly dark tooth without a reference box, while
some LOC examples put a small lesion inside a whole-tooth reference. Gingivitis
predictions often span a gum band when the reference marks one small area.
Ulcer FP examples include bright saliva reflections and other plausible lesions.
One `dental_dataset` caries prediction lands on an eye in a full-face image
(`0deb6ec093e6dfb1`). Several gingivitis FP boxes span an upper gum band while
the recorded references are on the lower gum or a smaller site. The sheets draw
other same-class references in muted green to make these cases visible.
These observations do not establish clinical labels.

The [image sheets](../../ml/runs/failure_map_v1/image_bank) show the head's
source-held predictions. The [MIO sheets](../../ml/runs/failure_map_v1/mio_full_review)
cover the family-distinct healthy and gingivitis examples. Most healthy views
look plausible as negatives. SANO/368 has visible yellow patches, SANO/073 has
an apparent restoration and a pale patch, and SANO/516 and SANO/524 look like
prosthetic teeth. These are reasons to track the assumption, not confirmed
caries diagnoses. Front views also hide many tooth surfaces. School-normal
samples sometimes show mostly tongue or palate, so their label is less useful
as a teeth-specific negative.

[`failure_review.py`](../../ml/src/aidl_ml/detection/failure_review.py) also
compares visually similar, different-family pairs within each source. The
`matched.csv` ranking accuracy measures how often a positive scores above its
nearest unlabelled or other-condition partner. The same pairs are used for all
recipes and seeds. These partners can contain unrecorded findings. The
`cross_class.csv` and `confusion_at_0.5.csv` files show the corresponding
apparent false positives and binary confusion counts.

[`failure_geometry.py`](../../ml/src/aidl_ml/detection/failure_geometry.py)
measures box width, height, area, aspect, count, overlap and image position.
It compares source boxes on shared images. Image position is a 3x3 grid and
normalized coordinates, without tooth segmentation. The local
[geometry sheets](../../ml/runs/failure_map_v1/geometry_complete) show the
source boxes. Median caries area is 0.003 for HI BOGI and 0.046 for
dental_dataset. For 121 shared dental_dataset and LESI caries images, matched
boxes have median IoU 0.351 and area ratio 2.76. ODS calculus has median area
0.157 versus 0.006 for LESI. The same photo can receive different extents.

The [geometry sheets](../../ml/runs/failure_map_v1/geometry_complete) also
show what those boxes cover. These are visual descriptions of the samples.

- Caries boxes range from small tooth areas to most of a tooth. HI BOGI also
  includes full-face views with a tiny target.
- ODS calculus examples cover several front teeth. LESI often marks individual
  deposits or small patches near the gumline.
- Hypodontia examples mark a narrow gap, a larger empty region, or a stretch of
  the arch. The photo alone cannot establish why a tooth is absent.
- Ulcer examples usually mark a local soft-tissue lesion, with different amounts
  of surrounding tissue included across sources.
- Discoloration examples range from a patch on a tooth to most of its surface.
- Gingivitis examples alternate between a gum band and a small site near a tooth.
- Plaque examples mark either the gumline or a larger tooth surface. Independent
  source coverage is too small for a reliable transfer comparison.

## What to change next

- **Caries** - test the combined recipe further. Keep separate lesions and
  distinguish lesion boxes from whole-tooth boxes. Inspect dark fissures and
  stains among apparent false positives before mining negatives.
- **Calculus** - compare source balancing and local deposit boxes. ODS often
  covers a broader region. Combined calculus/stain evidence remains ambiguous.
  Keep it for image experiments where supported and avoid asserting exact
  deposit geometry.
- **Hypodontia** - use image presence as the first target. A visible gap cannot
  establish congenital absence. Retain source gap and region boxes separately
  until a controlled localization comparison supports one convention.
- **Mouth ulcer** - the combined recipe helps across scored sources. Retain
  local lesion boxes and add matched healthy soft-tissue views when available.
- **Discoloration** - preserve color and compare tooth-level with broad-region
  labels. Strong color normalization can remove the signal.
- **Gingivitis** - source-balanced sampling is worth a matched full-CNN test.
  Compare broad gum bands with small site boxes. Evaluate healthy and inflamed
  gingiva within MIO as well as across sources.
- **Plaque** - ODS dominates the usable positives. A second independent
  positive source and matched negatives are needed to measure transfer.

Do not replace the frozen manifest or promote a recipe based on one seed.
Review held-source scores, seed variation, the error bank and the teacher pilot
together. The [source quality guide](DENTAL_SOURCE_QUALITY.md) records earlier
source decisions. The [shortcut study](DENTAL_SHORTCUT_STUDY.md) contains the
source probes and earlier experiments.

## Reproduce locally

The [shortcut study](DENTAL_SHORTCUT_STUDY.md) explains how to create the
`ml/runs/shortcut_study_v1` cache. The following commands use new output folders.
The generated images and checkpoints stay local. GPU runs require the optional
ML environment and pinned weights.

~~~bat
set PYTHONPATH=ml\src
set CUBLAS_WORKSPACE_CONFIG=:4096:8
set PY=ml\.venv\Scripts\python.exe
set CACHE=ml\runs\shortcut_study_v1
set STUDY=ml\runs\failure_map_reproduce
mkdir %STUDY%
%PY% -m aidl_ml.detection.failure_map augment --cache %CACHE% --output %STUDY%\aug.npz
%PY% -m aidl_ml.detection.failure_map matrix --cache %CACHE% --augmentation %STUDY%\aug.npz --output %STUDY%\matrix
%PY% -m aidl_ml.detection.failure_map domain --cache %CACHE% --augmentation %STUDY%\aug.npz --matrix %STUDY%\matrix --output %STUDY%\domain
%PY% -m aidl_ml.detection.failure_detector --output %STUDY%\detector
%PY% -m aidl_ml.detection.failure_detector --teacher-detector %STUDY%\detector --sources ods oral_diseases_2 --output %STUDY%\teacher_student
%PY% -m aidl_ml.detection.failure_detector --fusion-detector %STUDY%\detector --matrix %STUDY%\matrix --cache %CACHE% --output %STUDY%\fusion.json
%PY% -m aidl_ml.detection.failure_map finetune --cache %CACHE% --output %STUDY%\finetune
%PY% -m aidl_ml.detection.failure_map finetune --healthy --cache %CACHE% --output %STUDY%\finetune_healthy
%PY% -m aidl_ml.detection.failure_geometry --output %STUDY%\geometry_complete
%PY% -m aidl_ml.detection.failure_geometry --teacher-preview --output %STUDY%\teacher_preview
%PY% -m aidl_ml.detection.failure_review image --cache %CACHE% --matrix %STUDY%\matrix --output %STUDY%\image_bank
%PY% -m aidl_ml.detection.failure_review detector --detector %STUDY%\detector --output %STUDY%\detector_bank
%PY% -m aidl_ml.detection.failure_review matched --cache %CACHE% --matrix %STUDY%\matrix --output %STUDY%\matched.json
%PY% -m aidl_ml.detection.failure_review confusions --cache %CACHE% --matrix %STUDY%\matrix --output %STUDY%\confusions.json
%PY% -m aidl_ml.detection.failure_review normal --cache %CACHE% --source mio --limit 300 --output %STUDY%\mio_full_review
%PY% -m aidl_ml.detection.failure_review tables --root %STUDY% --output ml\results\dental_failure_map_reproduce
~~~

The tracked [results](../../ml/results/dental_failure_map_v1) contain CSV
metrics and compact reports. The local `matrix_prelink`, `domain_prelink` and
`detector_prelink` outputs preserve the earlier pass that missed merged source
links. They should not be used as strict source-held results.
