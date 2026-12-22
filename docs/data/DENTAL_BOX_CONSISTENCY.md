# Dental box consistency

This audit measures the [locked dental export](DENTAL_CANONICAL.md). It reads
the manifest and leaves images, labels, splits, checkpoints and the lock alone.
The report is in [ml/results/dental_box_consistency](../../ml/results/dental_box_consistency/summary.json).

## What the boxes look like

Training labels from the actual export, including school pseudo-labels. Area is
the percentage of the full photo covered by one box. The range is p10 to p90.
Tiny counts use a shorter side below 4 pixels after scaling the photo's longest
side to 640 pixels.

| Class | Positive photos | Boxes | Area p10 / median / p90 | Median boxes per positive photo | Tiny boxes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Caries | 4,813 | 13,808 | 0.03% / 0.51% / 12.91% | 2 | 639 |
| Calculus | 1,783 | 7,753 | 0.33% / 1.90% / 11.31% | 2 | 31 |
| Hypodontia | 605 | 1,097 | 0.73% / 2.75% / 8.27% | 1 | 0 |
| Mouth ulcer | 736 | 2,105 | 0.08% / 0.55% / 4.42% | 1 | 6 |
| Tooth discoloration | 506 | 3,011 | 0.74% / 2.60% / 16.57% | 4 | 1 |
| Gingivitis | 1,120 | 3,343 | 0.41% / 2.52% / 12.55% | 2 | 0 |
| Plaque | 497 | 964 | 0.36% / 5.92% / 33.16% | 2 | 14 |

The [class chart](../../ml/results/dental_box_consistency/class_distribution.png)
shows all splits. The [source chart](../../ml/results/dental_box_consistency/source_class_heatmap.png)
counts positive photos by their selected photo source. Each
`boxes_<class>.png` shows source geometry with train, valid and test legends.
Thin lines show p10 to p90, thick lines show p25 to p75, and dots show medians.
The [source comparison chart](../../ml/results/dental_box_consistency/source_disagreement.png)
shows the largest training counts of broad boxes containing distinct boxes from
another source. Full measurements are in `boxes.csv`, `agreement.csv`,
`geometry_actions.csv` and `evidence_labels.csv`.
The [saved validation AP50 chart](../../ml/results/dental_box_consistency/validation_source_ap50.png)
shows the selected checkpoint on source subsets. Cells include the number of
merged reference boxes. Subsets can overlap and use merged labels.

## What needs attention

- Calculus differs substantially by source. Training ODS evidence has a median
  box area of 13.85% across 66 boxes, compared with 2.46% across 3,909
  `dental_dataset` boxes and 0.64% across 1,957 `lesi` boxes. These can
  describe a region or several smaller deposits. A detector gets different
  instructions for the same kind of finding. Saved validation calculus AP50
  is 0.025 on the ODS subset and 0.317 on the `dental_dataset` subset.
  The subsets have different photos and overlapping source memberships, so
  this comparison cannot isolate box size as the cause.
- Discoloration has a similar scale problem. `sultan` has a median of 18.55%
  and `oral_diseases_2` 1.81%. On 50 shared training photos, the
  `dental_dataset` and `sultan` pair has 51 broad `sultan` boxes containing
  separate boxes. This is geometry evidence, and it cannot establish which
  source is clinically right.
- Caries ranges from tiny lesions to large regions. The `yolo_dental` median
  is 0.18%, while `dental_dataset` is 4.76%. Some 639 exported training
  caries boxes have a short side below 4 pixels at the measurement scale.
- Hypodontia labels can mark a missing-tooth site or a wider region. Keep the
  source geometry. There is no tooth to draw around, and we cannot infer a
  precise site from a broad label.
- Of 605 hypodontia training photos, 532 are marked unverified and 460 come
  from sources declaring a stretch. Across training, 5,098 photos are
  unverified and 4,966 come from sources declaring a stretch. The remaining
  132 include 125 school photos with no declaration and 7 `seer` photos
  from a source declaring a fit with black edges.
- Ulcers often have smaller boxes than gum findings. Preserve distinct ulcer
  instances and the existing gum regions. Plaque is dominated by ODS evidence,
  so its wide boxes have little independent source support.

## Policy and action

Keep the existing `merge_family_refined` policy. It already preserves distinct
instances and links broad evidence when another source provides separate boxes.
Replaying it from recoverable manifest evidence reproduced all 10,997 photos'
serialized source targets. School pseudo-labels remain training-only.

There is one edge case in the fallback. A broad target can be restored after
other merges expand the final child boxes, even though the original children
survived separately. `repair_restored_coarse` checks the original linked
children with the existing thresholds and retains the broad annotation as
related evidence. Its training-only preview found 8 removable coarse targets
on 7 photos, including 2 calculus targets. The function is tested and used by
the audit. It is not wired into the frozen export. Changing even these labels
would invalidate the manifest and checkpoint provenance, so the official
dataset and model remain unchanged.

For broad-only labels, keep the source box. Do not invent individual teeth or
lesions. For one-to-one disagreements, keep the existing geometry and linked
evidence. For multiple supported instances, use the refined merge. Box size
alone is no reason to shrink a label. The source coverage is positive-only, so
unmarked classes remain unknown.

The saved source-stratified validation confirms that calculus performance varies
sharply across subsets. Prioritize checking source geometry and image transforms
for calculus and discoloration before changing training. Keep the frozen
validation and test memberships. A future label change needs a deliberate lock
refresh, new provenance and a fresh training run before comparing model scores.

## Reproduce

Run from the repository root with the ML environment installed.

~~~powershell
$env:PYTHONPATH = "$PWD\ml\src;$PWD\scripts"
ml\.venv\Scripts\python.exe -B scripts\dental\audit_dental_box_consistency.py --replace-report
ml\.venv\Scripts\python.exe -B scripts\dental\plot_dental_box_consistency.py
ml\.venv\Scripts\python.exe -B scripts\dental\plot_dental_validation_sources.py
~~~

The first command checks the manifest hash and class order against the lock.
`export` rows describe actual targets, `photo_primary` groups them by selected
photo source, and `source_representative` rows use one aligned source image per
source and class. Source rows can overlap. Pseudo-labels are excluded from
source evidence comparisons. `agreement.csv` uses the existing same-region
rule and one-to-one greedy matching. Geometry agreement cannot establish label
accuracy. The source comparison is restricted to recoverable projected
annotations on accepted photo families.
The last command reads the saved validation metrics and records their hash and
checkpoint identity in `validation_source_provenance.json`. It runs no inference.

Run the following command to compare photo status with the pinned source
declarations. It checks the source archive and declaration hashes before reading
the published preprocessing text.

~~~powershell
ml\.venv\Scripts\python.exe -B scripts\summarize_dental_source_declarations.py
~~~

The resulting `source_preprocessing.csv` includes class counts and the original
declaration text. A stretch declaration describes the source export. It cannot
prove the history of each photo. The dataset quality checks select photos using
measurements. They do not stretch or recolor them. The export preserves raster
coordinates, with a PNG conversion when needed for materialization. YOLO
resizing and training augmentation happen later.
