# Canonical dental detection dataset

## Current dataset: V2.1

[ToothPic V2.1](DENTAL_CANONICAL_V2_1.md) is the current six-class training
population. It uses the V2 split, removes every school-teacher box and omits
15 training images that had no source box after removal. The current export
contains 2,880 training, 354 validation and 355 test images. The test split
remains reserved for final evaluation.

V2 remains frozen for comparison with earlier runs. V1 remains frozen as the
older dataset. Their manifests and scores must not be mixed with V2.1 results.

V2 is the earlier training/evaluation export at
`data/detection/dental_canonical_v2/`, with lock
[`dental_canonical_v2.lock.json`](dental_canonical_v2.lock.json). V1 is frozen
and retained separately at `data/detection/dental_canonical/` with its own
lock and historical runs.

V2's export is preserved unchanged for historical comparisons. V2.1 is a
derived view with the same validation and test images and source annotations.

V2 has 3,604 images: 2,895 train, 354 validation and 355 test. Its source
ownership, family split, quality decisions and actual class counts are in the
[V2 source decision](DENTAL_V2_SOURCE_DECISION.md). There are 317 school-normal
and MIO healthy-gingiva all-zero controls. Plaque has no positive families;
the export keeps the seven-name interface for compatibility, but plaque is
not supported for training or evaluation. Use the partial-label trainer for
V2 so unrecorded classes on disease-positive images are not treated as
verified negatives.

Verify V2 with:

```powershell
$env:PYTHONPATH = "$PWD\ml\src;$PWD\scripts"
ml\.venv\Scripts\python.exe -B scripts\build_dental_dataset.py --verify --v2
```

## Frozen V1 dataset (historical)

The pipeline builds one frozen manifest and one YOLO export in
`data/detection/dental_canonical/`. Historical registries, splits, screening
outputs, reports and run metadata remain available. Old detector weights were
removed. Existing school teacher boxes are used in training only. The build
does not call Qwen or run a teacher.

## Build and verify

Run from the repository root with the ML environment installed.

```powershell
$env:PYTHONPATH = "$PWD\ml\src;$PWD\scripts"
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

The current export contains 8,889 training, 1,059 validation and 1,049 test
photos. The allocator targets 80/10/10 by group, so photo counts vary. The
independent check grouped 35 additional cross-split links. The export reuses
6,534 existing rasters and stores 4,463 locally. `export.json` records class
counts, source hashes and build details. The previous frozen snapshot is
retained in local history with its original lock.

The refresh changed evaluation membership. Comparing selected raster SHA-256
identities with the previous snapshot, validation retained 825 photos, gained
234 and lost 226. Test retained 818, gained 231 and lost 230. These changes
include photos moving between splits. Scores from the previous snapshot are
not directly comparable. The class-positive image counts changed from 663 to
661 for hypodontia and from 574 to 589 for tooth discoloration. All 50 former
hypodontia rasters that disappeared have another selected family representative
with hypodontia. The new source labels also contribute to existing families.

The [distribution chart](../../ml/results/dental_canonical_distribution.png)
shows positive-image counts by split and selected photo sources. Regenerate it
with `ml\.venv\Scripts\python.exe -B scripts\dental\plot_dental_canonical.py` from
the repository root after setting `PYTHONPATH` as above.

The [box consistency audit](DENTAL_BOX_CONSISTENCY.md) measures source geometry
and previews a narrow merge repair without changing the frozen export.

The regenerable 361 MiB `dental_photo_families_v1/features.npz` cache was
removed to save disk space. Saved match results and configuration remain.
The historical cache can be rebuilt into an empty temporary directory with
`scripts\match_dental_photo_families.py --output <temporary-directory> --stop-after 1`.
Check that its `features.json` matches the saved configuration before copying
`features.npz` back. The canonical build does not need this cache.

The saved candidate audits are pinned inputs. To investigate or regenerate a
source audit, restore the feature cache first and run
`scripts\audit_new_dental_source.py --source dentalmodel_v2 --output <new-directory>`
or use `--source lna_v6`. Compare the resulting matches before replacing any
pinned input. Audit configuration records the current script hash, so a fresh
audit can require a deliberate lock refresh.

## How records are selected

- The frozen registry and all candidate match records supply the photo graph.
  Candidate annotations are read again from the pinned archives, including
  candidates outside the old shortlist. Boxes, polygon bounds and mask bounds
  are supported. A generic `Tooth` box cannot tell us where a disease is.
- DentalModel v2 and Dental Data LnA v6 are included in the graph. Their
  separate audits and `data/audits/dental_new_source_links_v1/links.jsonl`
  connect them to the older candidates and registry. The cross-source audit
  records its input and code hashes in `config.json`. The two stretched exports
  supplied 76 and 31 selected training photos, respectively. Verified boxes
  can also be projected onto eligible original siblings in any split. Neither
  new export supplies validation or test rasters. See the [source register](../DATASETS.md)
  for archive hashes, label mappings and license limits.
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
  images stay in training. The current training export contains 1,814 teacher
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
