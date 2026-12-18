# HI Bogi teacher evaluation

## Data and provenance

The project Drive [external_hibogi_caries.zip](https://drive.google.com/file/d/1FZm9jUuUtLSr3-1pihW4h5x9sC52ez9R/view)
contains 345 JPEGs and a provenance text file. It has no boxes. Its SHA-256 is
`4ffd7891ae23b0b4946536f51e12a712f50ed08a201575b233d30fb4d48ee047`.

The matching [public archive](https://huggingface.co/datasets/Frallex/Caries_Bounding_Box/tree/61973c6676ba45a6d51a5e09559c4d9a29dca767)
contains a Roboflow COCO export with 3,221 images and D0 through D6 boxes.
The pinned ZIP SHA-256 is
`c32abf9e851714c8eb62e03bcb93416b24b1517a77f9ce5d3e60e635a1a7567a`.
The export README identifies [Deteksi Dini Karies ICDAS](https://universe.roboflow.com/research-ncd8x/deteksi-dini-karies-icdas)
and CC BY 4.0. The mirror's dataset card says MIT. Preserve the upstream attribution
and verify terms before redistributing any assets. The preparation script checks
the bytes of every Drive image against the matching source image.

The existing [Member 4 notebook](../ml/notebooks/01_Htet%20Aung_Custom%20CNN.ipynb)
uses the curated images for classification. The new
[evaluation notebook](../ml/notebooks/05_hibogi_teacher_evaluation.ipynb) drives
the same scripts used locally. The original six-class dataset and training splits
remain unchanged. All image files, model weights and generated reports stay in
gitignored local folders.

## Protocol

- Evaluate all 345 Drive images, which were selected for at least one D5 or D6
  box. Add 60 images containing only D1 through D4 positives and 60 D0-only
  images from the same source export. Controls are seeded, balanced across source
  splits where possible, and screened against selected images using SHA-256 and
  eight-orientation dHash at distance 6. This is a heuristic duplicate screen.
- Treat all D1 through D6 boxes as one binary caries class. D0 boxes are excluded
  from positives. Every unmatched prediction counts as a false positive, including
  on D0-only images. The source boxes are the reference for this experiment.
- Run both pinned teachers on every image with `dental caries` and the same
  descriptive query. Run `tooth decay` on a fixed 120-image pilot. Florence also
  receives a natural caption on the pilot. Pilot membership is fixed before inference.
  Report the pilot and remaining images separately. Prompt selection is exploratory.
- Query-assigned proposals treat every emitted box for a single query as a caries
  proposal. Strict proposals require an exact canonical caries phrase. The caption
  uses strict selection because it also generates anatomy phrases. A third policy
  applies class-agnostic NMS at IoU 0.5 to query-assigned proposals.
- DINO uses token scores with a 0.05 output floor and a 0.20 text threshold.
  Threshold sweeps are applied to the saved output. Florence uses greedy decoding
  and records the geometric mean of its four location-token probabilities as an
  experimental ranking proxy. This proxy measures token likelihood and is not a
  calibrated probability of caries. Missing proxy scores rank at zero and are counted.
  Inference timing includes preprocessing and scoring. Some resumed passes share
  the GPU, so their elapsed times are not a controlled speed comparison.
- For each full-cohort prompt and policy, choose a score threshold from 0.05 to
  1.00 in 0.05 increments by pilot F1 at IoU 0.5. Break ties by precision and
  then the higher threshold. Apply the selected threshold unchanged to the
  remaining 345 images. This split is image-level and may share patients.
- COCO bbox evaluation reports AP averaged over IoU 0.50 to 0.95, AP50, AP75
  and average recall at 1, 10 and 100 detections per image. There is one merged
  class, so AP and mAP across classes coincide. Fixed-point precision, recall, F1,
  TP, FP, FN, mean matched IoU and recall by ICDAS grade use one-to-one matching.
  The report also includes mean best IoU per reference and image-level presence
  sensitivity and specificity. Presence metrics ignore box location.
  The maximum is 100 predictions per image. The D0-only cohort has no positive
  references, so its AP and recall are undefined.

## Local results

The run used the pinned DINO Base and Florence-2 Large models on an RTX 3060
with float32. The 465-image benchmark contains 1,434 positive reference boxes.
The Drive cohort contributed 1,310 boxes. The mild-only cohort contributed 124.
The 60 D0-only images contributed no positive boxes. The reference box median
area was 1,966 pixels on 640 by 640 images.

The table shows query-assigned proposals over all 465 images. Values are
percentages. AP uses the COCO score ordering and up to 100 boxes per image.
Precision and recall use all emitted boxes at IoU 0.5. DINO emits down to 0.05.
Florence uses the uncalibrated location-token ranking described above.

| Teacher and prompt | AP50:95 | AP50 | AP75 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| DINO, dental caries | 0.07 | 0.20 | 0.03 | 1.59 | 11.16 |
| Florence, dental caries | 0.004 | 0.008 | 0.002 | 0.78 | 0.28 |
| DINO, dark or brown area on a tooth | 3.66 | 11.66 | 1.29 | 2.81 | 73.15 |
| Florence, dark or brown area on a tooth | 0.88 | 2.33 | 0.51 | 23.34 | 7.60 |

The descriptive DINO query yielded many boxes, often on generic tooth tokens.
Its strict canonical phrase policy returned zero caries boxes. Florence also
returned zero strict caries boxes for this query. The query-assigned results
therefore measure proposal overlap under an assumed target label. They do not
establish that the model recognized caries.

For a more practical operating point, thresholds were selected on the fixed
120-image pilot and applied to the remaining 345 images. The table uses the
descriptive prompt, IoU 0.5 and NMS at IoU 0.5. Values are percentages.

| Teacher | Selected score | Precision | Recall | F1 | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DINO | 0.20 | 19.65 | 29.12 | 23.46 | 334 | 1,366 | 813 |
| Florence | 0.10 | 27.76 | 6.80 | 10.92 | 78 | 203 | 1,069 |

DINO emitted at least one box on all 30 remaining D0-only images at the selected
threshold. Florence emitted boxes on 21 of those 30. These are image-level
presence results. They do not require a box to overlap a reference.

On the pilot, `tooth decay` gave AP50 of 0.81% for DINO and 0.017% for Florence.
Florence's caption grounding gave AP50 of 0.15% with strict phrase selection.
The corresponding descriptive-query AP50 values on the pilot were 9.51% and
2.12%. These results are exploratory and share the source dataset.

The local [baseline sheets](../data/annotations/hibogi_benchmark_v1/review_caries/index.html)
and [descriptive-query sheets](../data/annotations/hibogi_benchmark_v1/review_visual/index.html)
show the reference boxes and proposals. Image #13 shows a closer DINO proposal
with the descriptive prompt. On #360 Florence selects a region outside the mouth.
Both teachers also propose boxes on D0-only image #453.

The [precision-recall chart](../data/annotations/hibogi_benchmark_v1/precision_recall.svg)
shows COCO interpolated curves at IoU 0.5. It uses query-assigned boxes without NMS.

The full [metrics JSON](../data/annotations/hibogi_benchmark_v1/metrics.json)
contains per-cohort and grade recall, NMS and strict variants, threshold sweeps,
image-level presence, mean IoU and runtime totals. Generated data stays
local. The descriptive DINO proposals may assist a reviewer, but the observed
false positives and missed boxes make automatic acceptance unsuitable. Next,
review a small sample of its proposals and compare a supervised caries detector
trained on the source training split. The source validation and test images were
included in this exploratory evaluation. Reserve a new independent, patient-level
holdout for a final estimate. Check overlap with the required six-class dataset
separately.

## Reproduce locally

Install the ML extras in `ml/.venv` as described in [ML setup](../ml/README.md),
including `ml[evaluation]`. Put the Drive ZIP at
`data/external/hibogi/external_hibogi_caries.zip` and download the pinned public
archive above as `data/external/hibogi/source_mirror.zip`. The notebook includes
the download and checksum steps. The models must be cached at the revisions in
`ml/configs/annotation/` before running the offline inference scripts.

~~~powershell
$python = 'ml/.venv/Scripts/python.exe'
$bench = 'data/external/hibogi/benchmark_v1'
$out = 'data/annotations/hibogi_benchmark_v1'
& $python scripts/prepare_hibogi_benchmark.py --drive-zip data/external/hibogi/external_hibogi_caries.zip --source-zip data/external/hibogi/source_mirror.zip --output $bench
& $python scripts/run_hibogi_benchmark.py --benchmark $bench --teacher dino --output "$out/dino.jsonl"
& $python scripts/run_hibogi_benchmark.py --benchmark $bench --teacher florence --output "$out/florence.jsonl"
& $python scripts/evaluate_hibogi_benchmark.py --benchmark $bench --run "dino=$out/dino.jsonl" --run "florence=$out/florence.jsonl" --output "$out/metrics.json"
& $python scripts/make_hibogi_review.py --benchmark $bench --dino "$out/dino.jsonl" --florence "$out/florence.jsonl" --output "$out/review"
& $python scripts/plot_hibogi_pr.py --benchmark $bench --dino "$out/dino.jsonl" --florence "$out/florence.jsonl" --output "$out/precision_recall.svg"
~~~

Use new output paths for fresh runs. Add `--resume` to an interrupted inference
command when its JSONL and metadata are intact. Each line is flushed after an
image and variant. The evaluation checks run coverage and the manifest hash.

The local [baseline contact sheets](../data/annotations/hibogi_benchmark_v1/review_caries/index.html)
show source references alongside both teachers. The first 12 images are seeded
samples from the three cohorts. The remaining images have high box error for one
teacher. Only the top five predictions are drawn. For example, image #13 has a
small reference on a lower tooth while both baseline teachers cover much larger
regions. Image #453 is D0-only in the source and both teachers emit boxes.
The contact sheets contain dental images and should remain local.

## Limits

The [supervised dental detector study](HIBOGI_DENTAL_TEACHERS.md) compares
YOLO11m and DINOv3 ToothVLM on the same benchmark.

The selected Drive cohort is enriched for severe disease. The controls do not
represent population prevalence. Source splits may share patients, and this
experiment has no independent patient identifiers or newly verified clinical
review. Source train, validation and test images were all used in this study.
The references describe the source annotation policy, which can differ
from a visible lesion boundary. Results concern caries boxes only and do not
validate the other ToothPic classes. Both teachers and the source data may have
unknown pretraining overlap. A clinician should review promising and failed cases
before any boxes are used for student training.
