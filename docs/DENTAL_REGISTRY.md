# Dental annotation registry and cleanup

The [official v3 split](DENTAL_FAMILY_SPLITS.md) uses the seven active findings
caries, calculus, hypodontia, mouth ulcer, tooth discoloration, gingivitis and
plaque. Missing tooth maps to hypodontia. Erythroplakia, leukoplakia and
lichen planus remain in the registry as excluded findings. Source names and
geometry remain available for each annotation. The
[detection exporter](DETECTION_TRAINING.md) uses source boxes first and keeps
school pseudo-labels in a separate optional experiment.

![Selected annotation families by finding and source](figures/dental_registry_balance.png)

[Vector chart](figures/dental_registry_balance.svg)

## What is counted

The chart counts retained image families with at least one selected box for
each finding. An image can count for several findings. The source legend
identifies the selected annotation source. School teacher proposals are
secondary and appear only when the family has no downloaded spatial labels.
School normal folder labels are shown separately as image-level labels.
Unannotated regions and absent boxes remain unknown.

The completed pass grouped 35,365 source entries into 21,386 retained image
families. It linked 2,104 entries by SHA-256, 2,060 by aligned image comparison
and 9,815 by image homography. These are estimated image families, not
verified patient identities. The table counts families once per finding.

| Finding | Families | Selected source counts |
| --- | ---: | --- |
| Calculus | 1,469 | Lesi Intraoral 537, Oral Diseases 2 396, ODS 362, school pseudo 110, focused calculus 64 |
| Caries | 4,717 | HI BOGI 2,224, Kaggle 807, Oral Diseases 2 785, Lesi 429, ODS 422, school pseudo 50 |
| Hypodontia / missing tooth | 1,868 | Oral Diseases 2 1,141, Dental Dataset 655, Hypodontia export 72 |
| Mouth ulcer | 2,398 | Oral Diseases 2 1,461, Autooral 393, Kaggle 225, OralTriD 199, Lesi 118, school pseudo 2 |
| Tooth discoloration | 2,002 | Dental Dataset 845, Oral Diseases 2 817, Kaggle 169, focused discoloration 113, school pseudo 33, Tooth Discoloritation 25 |
| Gingivitis | 1,705 | GingivitisSeg 915, Oral Diseases 2 356, Lesi 347, Kaggle 87 |
| Erythroplakia | 261 | Lesi 261 |
| Leukoplakia | 580 | Lesi 314, OralTriD 266 |
| Lichen planus | 274 | OralTriD 274 |
| Plaque | 679 | ODS 679 |
| Normal, folder label only | 284 | School image-level labels without downloaded positive boxes |

The chart combines source splits. It includes candidate annotations with
usage restrictions. The original six-class school CNN remains separate.

Hypodontia and missing tooth are one canonical detection class, `hypodontia`.
The original label and annotation reference remain available as provenance.
Missing-tooth labels have the same source priority as other labels from the
same source. The visual class makes no claim about the cause of absence.
Combined calculus/stain and caries/decay labels remain source-specific.
Other source-only labels are retained in the registry and `balance.csv`.

## Local outputs

The gitignored directory `data/curated/dental_registry_v1/` contains

- `manifest.jsonl` with one retained image per family, selected boxes,
  original and projected annotations, source names, source splits, hashes,
  mapping decisions and match evidence.
- `images.zip` with retained images from the four newly downloaded Roboflow
  exports. Other retained images reference the existing local source archives
  or Kaggle directory through `image_ref`.
- `source_metadata.zip` with the original non-image members of the four
  exports, including label files and dataset metadata. A member is stored as
  `<source>/<original member path>`.
- `source_members.jsonl` with a record for every image in those exports,
  including its original hash, retained image ID and coordinate transform.
- `sources.json` with original archive hashes and member counts.
- `summary.json`, `balance.csv`, `balance.svg` and `complete.json` with
  the selection counts and build status. `cleanup.json` records removed
  archives after cleanup.

Boxes use normalized `[x1, y1, x2, y2]` coordinates in the retained image.
The original geometry and reference are retained in each evidence entry.
Masks are converted to connected-component bounds using the original mask
archives. Polygon bounds are axis-aligned. Source masks and polygons remain
available in the original archives or the preserved source label files.

## Source provenance

| Registry source | Annotation and mapping |
| --- | --- |
| Kaggle Oral Diseases | YOLO boxes for caries, ulcer, discoloration and gingivitis. Preferred on overlap. See [dataset register](DATASETS.md). |
| HI BOGI | COCO D1-D6 boxes mapped to caries. D0 is excluded from positives. See [benchmark](HIBOGI_TEACHER_EVALUATION.md). |
| Lesi Intraoral | Instance polygons converted to bounds. See [segmentation audit](LESI_V2_AUDIT.md). |
| GingivitisSeg | Gingivitis masks. See [annotated source audit](ANNOTATED_DATASET_AUDIT.md). |
| ODS | Masks for calculus, caries and plaque. Source permission needs confirmation. |
| Autooral | Aphthous ulcer masks mapped to mouth ulcer. Other labels remain separate. Academic-use restriction applies. |
| OralTriD | Polygon bounds, with OBU mapped to mouth ulcer, OLK to leukoplakia and OLP to lichen planus. |
| Oral Diseases 2 | YOLO boxes for five school findings and gingivitis. |
| Dental Dataset | Mixed boxes and polygons. Missing tooth maps to hypodontia. Combined labels stay separate. |
| Hypodontia export | Polygon bounds. The public listing and export disagree on terms, so usage rights need confirmation. |
| Tooth Discoloritation | Boxes and polygon bounds for discoloration. |
| Focused calculus and discoloration | Polygon bounds from the earlier Roboflow exports. |
| School teacher | Accepted pseudo-labels used as fallback only. Original school folder labels remain in evidence. |

The [Roboflow detection audit](ROBOFLOW_DETECTION_AUDIT.md) links the original
versions and records the earlier source-level checks. Source provenance and
licensing remain relevant before training or redistribution.

## Cleanup result

The four recent Roboflow ZIPs, totaling 541,271,673 bytes, were removed after
verifying all 17,902 source image records and 17,913 distinct metadata
members. The registry, packed images, metadata and local visual checks occupy
422,850,989 bytes at cleanup, for a net saving of approximately 118 MB.
The school and earlier source archives remain intact for provenance and
existing experiments. Duplicate copies can still exist inside those original
archives. The working registry selects one retained image per verified family.

## Matching and selection

Exact SHA-256 copies are grouped first. Candidate visual matches use
orientation-aware perceptual hashes, followed by strict image alignment.
Aligned images require grayscale correlation of at least 0.985 and edge
correlation of at least 0.95. Homographies require at least 30 inliers,
65 percent inlier support, 12 percent feature coverage in each image,
92 percent mutual image coverage and 0.96 grayscale correlation. Boxes are
projected only when at least 95 percent of their bounding area remains in
frame. Unverified or substantially clipped variants remain separate.

For each finding, the registry selects one source's boxes per family.
Kaggle is preferred, followed by the source order in the builder. Hypodontia
and missing tooth use the same class and source priority rules. All source alternatives
remain in the evidence. Downloaded labels supersede school pseudo-labels for
the whole family when downloaded spatial labels exist.

Matching can miss crops and other transformed copies or link similar images.
Patient independence is unverified. Source splits remain in the evidence and
can cross a family. This registry is candidate supervision and has not been
used to train or evaluate a model.

See the [balance and quality audit](DENTAL_REGISTRY_ANALYSIS.md) for measured
split conflicts, source overlap, class counts, teacher scores and limitations.
The [family-safe splits](DENTAL_FAMILY_SPLITS.md) keep known photo copies
together and compare training samples. Both the v2 source-holdout and v3
pooled splits exclude erythroplakia, leukoplakia and lichen planus from active
detection targets. The registry and its chart retain the original annotations.

## Windows commands

From the repository root, with the ML environment installed and the source
archives present, run

```powershell
ml\.venv\Scripts\python.exe scripts\build_dental_registry.py
ml\.venv\Scripts\python.exe -m unittest discover -s scripts -p test_dental_registry.py -v
ml\.venv\Scripts\python.exe scripts\audit_dental_registry.py --output ml\results\dental_registry_v1\analysis.json
ml\.venv\Scripts\python.exe scripts\audit_school_confidence.py --output ml\results\dental_registry_v1\school_confidence_analysis.json
```

The full build can take several minutes. A smoke build uses
`--limit-per-source 20 --output data\curated\dental_registry_smoke` and
cannot delete originals. If a build was made before mask component conversion,
run `--refresh-mask-boxes` on the full output before using it.
For an older completed registry, run `--refresh-canonical-aliases` to remove
the former selection preference between hypodontia and missing tooth.

After a complete build, `--clean-originals` validates the replacement
archives, every original metadata member and each retained image reference
before deleting the four original Roboflow exports. Visually matched variants
are intentionally omitted, so their exact original image bytes and ZIP hashes
cannot be reconstructed from the compacted registry. Download the pinned
versions again to reproduce the original archive audits. The school archive
and earlier source archives remain unchanged.

```powershell
ml\.venv\Scripts\python.exe scripts\build_dental_registry.py --clean-originals
```
