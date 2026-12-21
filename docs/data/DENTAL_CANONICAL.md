# Canonical dental detection dataset

The pipeline builds one frozen manifest and one YOLO export in
`data/detection/dental_canonical/`. Historical registries, splits, screening
outputs, reports and run metadata remain available. Old detector weights were
removed. Existing school teacher boxes are used in training only. The build
does not call Qwen or run a teacher.

## Build and verify

Run from the repository root with the ML environment installed.

```powershell
$env:PYTHONPATH = "$PWD\ml\src"
ml\.venv\Scripts\python.exe -B scripts\build_dental_dataset.py --refresh-official
ml\.venv\Scripts\python.exe -B scripts\build_dental_dataset.py --verify
```

The builder refuses to overwrite an existing export unless you explicitly use
`--refresh-official`. That command archives the previous export and lock under
`data/detection/history/`, then replaces the official export and lock after
validation. The YAML records the absolute output path, so moving the directory
requires rebuilding the export. The build reads the existing
registry, photo queries, candidate archives and audit outputs. Their hashes and
the code and library versions are recorded in `export.json`.

The output contains `manifest.jsonl`, `leakage_links.jsonl`, `dataset.yaml`,
`provenance.json`, `export.json`, split lists and the `images/` and `labels/` trees. The
manifest records accepted and excluded photo groups, source memberships,
quality decisions, merged boxes and unresolved evidence. YOLO files are
derived from accepted rows only. Where an identical raster already exists in
the v3 export, the split list references that file directly. Other images are
materialized once. The ToothPic label adapter maps each image to its canonical
labels during training and evaluation. Use the ToothPic entry points so this
mapping is active. The builder creates no image feature cache or augmented files.
The retired plotting and review helpers can be recovered from Git revision
`8c6faf2` for historical reproduction.

The [official lock](dental_canonical_v1.lock.json) pins the manifest, split
counts, class order, leakage links and portable image and annotation provenance.
Verification, training and evaluation check the lock. Changing the official
population requires an explicit lock change.

The current export contains 8,860 training, 1,051 validation and 1,048 test
photos. The allocator targets 80/10/10 by group, so photo counts vary. The
independent check grouped 34 additional cross-split links. The export reuses
6,540 existing rasters and stores 4,419 locally. `export.json` records class
counts, source hashes and build details. The previous frozen snapshot is
retained in local history with its original lock.

## How records are selected

- The frozen registry and all candidate match records supply the photo graph.
  Candidate annotations are read again from the pinned archives, including
  candidates outside the old shortlist. Boxes, polygon bounds and mask bounds
  are supported. A generic `Tooth` box cannot tell us where a disease is.
- `CariesTooth Decay` and `Cavity` map to caries. `CalculusTooth Stain` maps to
  calculus as a noisy proxy. It can include stain without calculus. The original
  label and mapping are retained in the manifest. Numeric and generic tooth
  labels remain unmapped without a source class definition.
- `no_projectable_source_boxes` means the indexed group has no mapped spatial
  label. It can still contain polygon or mask annotations for other classes,
  whole-tooth boxes, or school folder labels. The old 8,600-group bucket included
  3,593 groups with source labels now in the seven-class vocabulary, 3,456 with unmapped spatial labels,
  56 with school pseudo-boxes only and 1,495 without indexed spatial labels.
  Mapping alone does not guarantee that a box can be projected onto the chosen
  photo.
- Strong matches form photo groups. Broader verified links join split groups
  only. Annotation projection requires an existing verified transform or a
  newly verified strong alignment. Failed projections stay in the evidence.
- Existing pixel, color, padding and recorded visual evidence drive automatic
  rejection. Extreme exposure, near-uniform frames, guarded warm clipping and
  recorded severe media are rejected. Mild blur and uncertain cases survive.
  There is no manual queue or new Qwen run. Mechanical checks cannot identify
  every illustration or unusable photo. Existing school teacher results retain
  their historical screening decisions.
- Source-native and source-declared unaugmented images are eligible for
  validation and test when no known padding or declared stretch/contrast
  processing is present. Unknown upstream history remains unknown. Known
  transformed images are excluded. Unverified images can enter training.
- `merge_family_refined` preserves distinct instances and links supporting
  evidence. Existing duplicate and critical-box checks run afterwards.
  Unresolved projections remain recorded. Critical conflicts exclude the image.
- Existing school teacher boxes can add distinct training targets. Matching
  source boxes take precedence and keep the teacher box as evidence. Teacher-only
  images stay in training. The current training export contains 1,692 teacher
  targets. Validation and test use source boxes only. Teacher boxes that cannot
  be aligned to the selected photo remain in the manifest as unresolved evidence.
- The pooled allocator targets 80/10/10 by split group with seed 42. Groups
  without an eligible original stay in training. An independent in-memory ORB
  check adds newly discovered cross-split links and reallocates before freezing.
  The link search can miss copies and does not establish patient independence.

## Training and evaluation

The training entry point defaults to this export and the existing partial-label
loss. Geometric augmentation runs in the training loader. Color jitter, mosaic,
mixup and copy-paste are disabled for this view. Validation and test use the
original exported images without augmentation. Training has not been run as
part of the dataset build.

Completed official runs record checkpoint provenance beside the weights. The
official evaluator and Scan worker require the matching sidecar. See the
[detection guide](../DETECTION_TRAINING.md) for the current commands.

Labels are positive-only, with school pseudo-labels in training. An unlabelled class is unknown, and missing
instances of a labelled class may still affect training and box metrics. Image
evaluation reports recall and unknown counts. Precision and F1 require negative
evidence and are left unset for this export. Automatic F1/F2 threshold freezing
is unavailable for this positive-only view. Historical calibration remains
available for its original datasets.

Previously inspected images may overlap this split. Account for that when
making generalization claims. See the [source register](../DATASETS.md) for
source rights and limitations.
