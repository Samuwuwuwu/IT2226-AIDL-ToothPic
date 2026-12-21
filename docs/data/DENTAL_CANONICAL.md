# Canonical dental detection dataset

The source-only pipeline builds one frozen manifest and one YOLO export in
`data/detection/dental_canonical/`. Historical registries, splits, screening
outputs, reports and model runs remain unchanged. Qwen and school pseudo-labels
are excluded from this build.

## Build and verify

Run from the repository root with the ML environment installed.

```powershell
$env:PYTHONPATH = "$PWD\ml\src"
ml\.venv\Scripts\python.exe -B scripts\build_dental_dataset.py
ml\.venv\Scripts\python.exe -B scripts\build_dental_dataset.py --verify
```

The builder refuses to overwrite an existing export. Use `--output <new-path>`
for a deliberate rebuild. The YAML records the absolute output path, so moving
the directory requires rebuilding the export. The build reads the existing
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

The local build contains 5,871 training, 725 validation and 732 test images.
The independent check found 20 additional cross-split links, all grouped before
the split was frozen. The manifest SHA-256 is
`95551addd180ce89a0fd7fc2aef07779b410b0f10ce73d4f28c25894de6c6ee1`.
All seven classes appear in each split. The export reuses 6,549 existing rasters
and stores 779 locally. Its build metadata retains the original and current
rebuild code hashes after the storage change.

## How records are selected

- The frozen registry and all candidate match records supply the photo graph.
  Candidate labels follow the existing shortlist in `merge_dental_candidates.py`.
  Other candidate records can connect families but do not supply targets.
- Strong matches form photo groups. Broader verified links join split groups
  only. Annotation projection requires an existing verified transform or a
  newly verified strong alignment. Failed projections stay in the evidence.
- Existing pixel, color, padding and recorded visual evidence drive automatic
  rejection. Extreme exposure, near-uniform frames, guarded warm clipping and
  recorded severe media are rejected. Mild blur and uncertain cases survive.
  There is no manual queue or Qwen dependency. Mechanical checks cannot
  identify every illustration or unusable photo.
- Source-native and source-declared unaugmented images are eligible for
  validation and test when no known padding or declared stretch/contrast
  processing is present. Unknown upstream history remains unknown. Known
  transformed images are excluded. Unverified images can enter training.
- `merge_family_refined` preserves distinct instances and links supporting
  evidence. Existing duplicate and critical-box checks run afterwards.
  Unresolved projections remain recorded. Critical conflicts exclude the image.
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

Labels are source-positive-only. An unlabelled class is unknown, and missing
instances of a labelled class may still affect training and box metrics. Image
evaluation reports recall and unknown counts. Precision and F1 require negative
evidence and are left unset for this export. Automatic F1/F2 threshold freezing
is unavailable for this positive-only view. Historical calibration remains
available for its original datasets.

Previously inspected images and checkpoints may overlap this new split. Check
their provenance before making generalization claims. See
[detection training](../DETECTION_TRAINING.md) for historical commands and
[the source register](../DATASETS.md) for source rights and limitations.
