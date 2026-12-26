# ML and teacher annotations

The current detector uses the six-class, teacher-free [ToothPic V2.1 dataset](../docs/data/DENTAL_CANONICAL_V2_1.md).
Its source links, access limits and current rebuild status are in the
[dataset acquisition guide](../docs/data/DATASET_ACQUISITION.md). The
[detection guide](../docs/DETECTION_TRAINING.md) covers YOLO11 training,
evaluation and optional Scan inference. The final 100-epoch V2.1 run is still
in progress; its validated result will be added when it has finished.

The six-class image classifier remains a separate earlier baseline. V1, V2
and V2.1 are different datasets; compare results only when the dataset version
and test population match.

The [dental image and local-box pilots](../docs/ml/DENTAL_IMAGE_MODELS.md)
compare a seven-label classifier with the selected detector and test source rules.
The [shortcut study](../docs/ml/DENTAL_SHORTCUT_STUDY.md) tests source transfer,
candidate negatives and teacher-proposed boxes without changing the frozen split.
The [failure map](../docs/ml/DENTAL_FAILURE_MAP.md) compares held-source
recognition, healthy-class supervision and box errors across three seeds.

The [full school teacher pipeline](../docs/ml/SCHOOL_TEACHER_PIPELINE.md) runs
independent media screening, detection and automated pseudo-label selection.

For the HI Bogi caries bounding-box benchmark, see
[HI Bogi teacher evaluation](../docs/ml/HIBOGI_TEACHER_EVALUATION.md). The notebook
and local scripts share the same evaluation code.
The HI BOGI evaluation includes crop comparisons. The
[school experiments](../docs/ml/SCHOOL_TEACHER_EXPERIMENTS.md) summarize ToothVLM,
DINO, Qwen, confidence and crop findings.

The existing six-class classification notebooks remain in `ml/notebooks/` as
a baseline. The target direction is multi-condition analysis. A detector can
propose several findings and locations in one image. Hypodontia and missing
tooth share one canonical detection class. Normal and zero predictions do not
establish a negative example.

The [dataset register](../docs/DATASETS.md) records source rights and label limits. The [canonical dataset](../docs/data/DENTAL_CANONICAL.md) defines the frozen detection split. Earlier detector runs are historical. Existing school teacher labels enter training only.

## Local setup

Run `setup-dev.bat` from the repository root for the lightweight ML environment
and tests. GPU packages are optional and stay in `ml/.venv`. The commands below
use Windows Command Prompt syntax.

~~~bat
ml\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
ml\.venv\Scripts\python.exe -m pip install -e "ml[grounding-dino]"
~~~

This CUDA build was tested on an RTX 3060. For CPU use the PyTorch CPU wheel
index instead. Choose `--device cpu --precision float32` if needed. To enable
Florence-2, also install its optional dependencies.

~~~bat
ml\.venv\Scripts\python.exe -m pip install -e "ml[florence2]"
~~~

Grounding DINO Base uses the native Transformers processor and model. Florence-2
uses Microsoft's pinned custom code. Review that code before enabling
`trust_remote_code` in the configuration. The adapter uses eager attention and
disables generation caching for compatibility with Transformers 4.57.3.
Florence does not supply calibrated per-box confidence here, so its scores are
null. Its open-vocabulary and phrase-grounding tasks are configurable in
`ml/configs/annotation/florence2.yaml`. The `<OD>` task is also available in
open mode with combined prompts and uses the model's generic object vocabulary.

CUDA float16 and bfloat16 use autocast with float32 weights. This avoids
mixed-dtype failures in the DINO text encoder. Float32 is the default.

The first model run downloads public weights into `ml/artifacts/huggingface/`.
Subsequent runs can use `--offline`. Revisions, thresholds, device and precision
are recorded with each image. Model caches and generated data stay out of Git.

## Run a pilot

The supplied `data/dataset.zip` contains an `oral dataset/` folder with six
class folders and unrelated documents. It has no split folders. The loader
reads images directly from the ZIP and records the split as unspecified. Use
the original versioned split folders or an authoritative split manifest before
training or held-out evaluation. Do not infer the coursework splits from this
archive.

~~~bat
ml\.venv\Scripts\python.exe scripts\annotate_images.py --teacher grounding-dino --input data\dataset.zip --source school_oral --mode both --stratified --classes caries calculus tooth_discoloration mouth_ulcer normal --limit 25 --seed 42 --preview --output data\annotations\grounding_dino_pilot
~~~

Use a new or empty output directory for each run. A file, directory or ZIP is
accepted. For a single unlabelled file, use `--label caries` for class-guided
annotation. Existing `train/`, `val/` and `test/` folders retain their split.
Use `--split` to select one or `--source-split` to declare a known split.

Class-guided prompts use the image label for supported findings. Normal and
hypodontia are skipped in this mode. Open mode queries all configured findings
without using the image label. Add `--prompt-style per-class` to query each
finding separately. Edit `ml/configs/labels.yaml` for explicit phrase aliases
and prompts. DINO thresholds can be set with `--box-threshold` and
`--text-threshold`. Start with batch size 1 and increase it if memory permits.

Each mode writes `annotations.json`, `coco.json` and `summary.json`. Optional
galleries are local HTML and images. The summary includes skipped images,
counts of unmapped phrases, detection counts, score distributions, disagreements,
elapsed time and peak GPU memory. Use `--screen-duplicates` to report SHA-256
and dHash neighbours across the input before sampling. This report never
moves images or changes splits. Inspect near matches manually.
Add `--record-raw` to save the original teacher phrases and clipped boxes before
class filtering. Raw outputs are for local review and may contain unmapped or
invalid predictions.

## Optional review and export

Review boxes against the source images. In a separate copy of the annotation
JSON, set each finding's status to `accepted`, `rejected` or `corrected`.
For corrections, edit the pixel-space `box` and set `origin` to
`human-reviewed`. Set `review_complete` only after reviewing the whole image,
including missed findings. A completed review may contain no boxes. A teacher
with no proposals has no completed review.

~~~bat
ml\.venv\Scripts\python.exe scripts\export_annotations.py --input data\annotations\reviewed.json --format yolo --images data\dataset.zip --output data\annotations\yolo_reviewed
ml\.venv\Scripts\python.exe scripts\export_annotations.py --input data\annotations\reviewed.json --format coco --output data\annotations\reviewed_coco.json
~~~

This optional review path applies to the annotation CLI. The full school
pipeline has its own automated pseudo-label policy and requires no human
review. YOLO export copies only completed reviews by default. The class order
follows `labels.yaml`. A dataset YAML is written only when both train and validation
splits exist. `--include-proposed` explicitly permits proposal export for
inspection. Exported images are lossless PNG copies of the stored raster, with
orientation metadata removed to match the teacher's coordinates. Review all
labels and splits before training.

For external COCO data, provide a YAML mapping of the actual category names to
the four finding classes or null for excluded categories. For example, a
verified ICDAS mapping may map D1 through D6 to caries and D0 to null. Check the
source's definitions and annotation coverage first.

~~~bat
ml\.venv\Scripts\python.exe scripts\import_coco.py --input data\hibogi\annotations.json --source hibogi --source-split train --category-map data\hibogi\category_map.yaml --output data\annotations\hibogi_import.json
ml\.venv\Scripts\python.exe scripts\compare_teacher_annotations.py --predictions data\annotations\hibogi_predictions.json --other data\annotations\hibogi_reference.json --reference --iou 0.5
~~~

Imported boxes remain proposed unless `--reference-accepted` explicitly
declares the mapped reference annotations verified and complete. Use the same
source ID and relative filenames for both files when comparing. The comparison
uses one-to-one, same-class IoU matching on completed references. Without
`--reference` it reports teacher agreement. The supplied ZIP contains no
verified boxes or Hibogi annotations.

## Observed pilot

See [Local teacher study](../docs/ml/TEACHER_STUDY.md) for visual review, prompt and
threshold experiments, crop results and limitations.

On this machine, the pinned DINO Base checkpoint ran in float32 on CUDA with
seed 42 and thresholds 0.25/0.20. The sample had five images from each of
caries, calculus, discoloration, mouth ulcer and normal.

| Mode | Processed | Proposals | No proposals | Time |
| --- | ---: | ---: | ---: | ---: |
| Class-guided | 20 | 42 | 5/20 | 11.7 s |
| Open | 25 | 68 | 2/25 | 14.6 s |

Class-guided skipped the five normal images. Open mode proposed a class other
than the image label on 22 images. Peak allocated GPU memory was about
2.23 GiB. The local outputs are under
`data/annotations/grounding_dino_pilot_v1/`. These counts and scores do not
measure localization accuracy. No verified reference boxes were available
for this pilot.

The pinned Florence-2 Large checkpoint also ran on one caries-labelled image.
Its one mapped proposal covered nearly the entire image. See
`data/annotations/florence2_smoke_v1/` for the smoke output. A single
generated region provides no evidence of dental accuracy.

## Tests

~~~bat
validate-local.bat
~~~

The ordinary ML tests use synthetic images and mocked teachers. They do not
download weights. The YOLO11 detection student is implemented in
`aidl_ml.detection`. Tooth-instance segmentation and numbering remain planned.
