# Annotated dental dataset audit

> Historical archive. This document records a past experiment or audit.
> Its commands, counts and recommendations may be outdated. Use [Dataset register](../../DATASETS.md), [dental registry](../../data/DENTAL_REGISTRY.md) and [photo splits](../../data/DENTAL_FAMILY_SPLITS.md) for current guidance.
> Original file `docs/ANNOTATED_DATASET_AUDIT.md` at `a7516bc`.

## Findings

Gingivitis is a useful additional target with a substantial public mask dataset.
The original targets remain imbalanced. Dedicated spatial labels for hypodontia
and normal were not found in the audited sources. No model was trained.

| School class | School images | Unique school image hashes |
| --- | ---: | ---: |
| Calculus | 1,296 | 829 |
| Caries | 219 | 201 |
| Hypodontia | 1,251 | 1,242 |
| Mouth ulcer | 265 | 243 |
| Normal | 286 | 284 |
| Tooth discoloration | 1,058 | 1,051 |

School folders contain image-level labels. Each unique count is calculated
within its folder, and a hash can appear in more than one folder. The raw
largest-to-smallest ratio is 5.92, or 6.18 using unique hashes within folders.
These ratios describe the school archive only.

The following counts measure unique image hashes with positive spatial
annotations across the audited sources and all source splits. They describe
potential coverage before patient and near-duplicate grouping, permission checks
and training split construction. A photo can contribute to multiple classes.

| Finding | Unique positive hashes | Source |
| --- | ---: | --- |
| Caries | 3,724 | HI BOGI 2,928 and Kaggle 796 |
| Calculus | 358 | ODS, subject to permission |
| Mouth ulcer | 832 | Kaggle 227, Autooral 393 and OralTriD 212 |
| Tooth discoloration | 169 | Kaggle |
| Hypodontia | 0 | No dedicated spatial annotations audited |
| Normal | 0 | No explicitly confirmed normal spatial supervision audited |
| Gingivitis | 1,071 | Kaggle 110 and GingivitisSeg 961 |
| Plaque | 717 | ODS, optional and subject to permission |

![Spatially annotated positive images by finding](../figures/spatial_class_balance.svg)

The largest-to-smallest positive spatial count among classes with available
annotations is 3,724 / 169, or 22.04. Hypodontia and normal have no dedicated
spatial support, so a ratio across every original target is undefined. Adding
gingivitis leaves the original imbalance unresolved. These counts are not a
merged training split or a measure of model performance.

The table uses exact byte hashes. A separate geometric check of the new
gingivitis source found seven likely re-encoded pairs, confirmed visually in
the generated sheet. Grouping those pairs gives an estimated 954 source
lineages and 1,064 combined gingivitis examples. One lineage crosses training
and validation. Keeping all cross-split groups out of training leaves 665
train-only GingivitisSeg lineages. Patient independence remains unverified.

The script excludes Kaggle image-hash groups with conflicting box rows and
excludes ambiguous ODS and OralTriD groups. It counts nonempty positive
annotations. The original folder counts remain separate. The original six-class
CNN remains separate from the planned multi-label detection or segmentation
student.

## Downloaded sources

All archives remain local under `data/external/research_candidates/` and are
gitignored. The files are kept zipped to avoid duplicating the images.

| Source | Local archive | Observed annotation coverage | Terms and use |
| --- | --- | --- | --- |
| [ODS](https://github.com/LintaoPeng/Oralformer) | `ODS_dataset.zip` | 2,602 image and mask pairs. Calculus 396 nonempty of 606, caries 432 of 703, plaque 717 of 1,293. | No explicit dataset license was found in the source listing. Confirm permission before training or redistribution. |
| [Autooral](https://github.com/wurenkai/HF-UNet-and-Autooral-dataset) | `Autooral.zip` | 420 image and mask pairs. 393 aphthous, 11 traumatic ulcer or blood blister, 16 cancerous. | Authors limit use to academic research. Keep cancerous lesions separate from the mouth-ulcer target. |
| [OralTriD](https://zenodo.org/records/15702341) | `OralTriD.zip` | 808 images with LabelMe annotations. 227 benign ulcers, 288 leukoplakia and 293 lichen planus. | CC BY 4.0 in the [source record](https://doi.org/10.5281/zenodo.15702341). Attribute the authors and record modifications. |
| [GingivitisSeg](https://zenodo.org/records/21098897) | `GingivitisSeg.zip` | 961 image and binary mask pairs. The study reports 432 clinical images and 529 public-source images. | The Zenodo record lists CC BY 4.0. Cite Ozdemir et al. and verify downstream rights for the secondary images before product use. |

The [ODS download](https://drive.google.com/file/d/1xqWbVBtGSA4nAQE6MYJpy37sj8O6wms5/view)
and [Autooral download](https://drive.google.com/file/d/1n29L25N4H0XFfyWxle95PqS6lyQwNv64/view)
are linked by the authors. ODS plaque is not calculus. Empty ODS masks are
not evidence of healthy tissue. ODS has no patient or split metadata in the
archive. Its calculus folder has 364 unique nonempty hashes before excluding
conflicting duplicate groups and 358 after exclusion.

Autooral supplies train, validation and test folders with 377, 15 and 28
images. The source provides patient IDs within the split spreadsheets and
describes a patient-based split. IDs repeat across splits, so independence
cannot be independently established from the IDs alone. Preserve the
original split and source categories.

OralTriD supplies 645 train and 163 validation entries. Its 808 entries contain
766 unique image hashes. Ten duplicate groups cross the supplied split.
The benign-ulcer folder contains 212 unique hashes. One leukoplakia annotation
contains a line strip without a valid polygon. Three other images contain
at least one invalid polygon alongside valid polygons. The benign-ulcer
folder uses `OBC` in polygon labels and `OBU` in filenames. Verify the
mapping when converting. Other lesion classes remain separate.

Archive SHA-256 values

- ODS `0432d90ad73548daa4082739a899f1848a146294b501ec3e911a033a4fa76c3c`
- Autooral `b415fe2c7449e8a1ccf44e32c44b697f336e9a7e5e6d58d10c4e8a665dae8d9d`
- OralTriD `c2c9106aac10c4eb3b153de0538c92f93cf9677f3ad58c752ebe8ad535a1d562`
- GingivitisSeg `8d986fdecc762f63b193ef3d7ada41ad8bcfb4f28c303aea728a14f1f3afbcf5`

The GingivitisSeg archive was checked against the Zenodo record's MD5
`89038026d10bffb9af5a9531bde9e35e`. It contains 672 training, 144 validation
and 145 test images. All 961 masks are nonempty and match image dimensions.
All are positive examples. The source does not establish healthy controls or
patient-disjoint splits for the complete collection. Preserve its held-out
partitions during any integration.

Gingivitis is common in children and adolescents, with prevalence varying by
population and measurement in this [clinical review](https://pubmed.ncbi.nlm.nih.gov/41140336/).
It is a strong additional target. Plaque is an optional hygiene finding with
717 nonempty ODS masks. Its use depends on ODS permission and visibility in
ordinary photographs. Plaque, calculus and gingivitis require separate labels.

## Checks and limits

The audit checked image and mask dimensions, nonempty masks, polygon geometry,
exact SHA-256 matches and eight-orientation dHash candidates at Hamming
distance 5 or less. There were no exact byte matches to the school archive,
paired Kaggle subset or HI BOGI mirror. Visual inspection found two clear
re-encoded ODS caries matches to HI BOGI. Other flagged pairs included obvious
false matches. The perceptual check can miss resized crops, augmentations and
related patient views.

Across ODS, 55 exact duplicate groups included six with conflicting mask
presence and two with different folder labels. Keep duplicate groups together
and investigate conflicts before training. Across OralTriD, ten duplicate
groups cross the supplied split. Re-group them before evaluation. Patient
identifiers were not established for ODS or OralTriD.

Seeded overlay sheets were inspected for each source. Some ODS masks cover
broad or cropped areas and some ulcer boundaries are difficult to assess from
the photographs. These checks establish file and annotation properties and
provide visual examples. They do not establish clinical accuracy, model
precision, recall or mAP.

GingivitisSeg has 961 distinct byte hashes. An eight-orientation dHash check
flagged 118 within-source candidate matches, including 56 nearest earlier
matches across splits. It also flagged 26 school, 23 Kaggle and 16 HI BOGI
candidate matches. These are similarity candidates and can be false positives.
SIFT feature matching with a RANSAC homography flagged seven strong internal
pairs and no strong cross-source pairs among those candidates. The strong-pair
threshold was at least 20 inliers, 35% of ratio-test matches and 2% convex-hull
coverage in both images. The check can miss crops and related views. A seeded
mask sheet showed broadly plausible gingival regions with some boundaries
extending onto teeth. This is a visual spot check.

Local outputs are under `data/external/research_candidates/audit/`

- `records.jsonl` records source paths, hashes, split, geometry and duplicate candidates.
- `summary.json`, `quality_summary.json` and `coverage_estimate.json` contain counts.
- `autooral_overlay_sample.jpg`, `ods_overlay_sample.jpg` and
  `oraltrid_overlay_sample.jpg` show seeded annotation samples.
- `reference_matches.jpg` shows cross-source perceptual candidates.

Run the audit from the repository root with the local ML environment and the
three downloaded archives, school ZIP, Kaggle paired subset and HI BOGI mirror
in their documented locations.

```powershell
.\ml\.venv\Scripts\python.exe scripts\audit_annotated_dental_sources.py
.\ml\.venv\Scripts\python.exe scripts\audit_dental_class_balance.py
.\ml\.venv\Scripts\python.exe scripts\archive\dental\audit_dental_visual_matches.py
```

The script requires Pillow and writes generated files under `data/`. It reads
the source archives without extracting or altering them.

The second script also requires `GingivitisSeg.zip`. It writes `summary.json`,
`gingivitis_records.jsonl`, an overlay sheet and seeded similarity comparison
sheets under `data/external/research_candidates/balance/`. It counts exact
hashes across classes and preserves the source split information in the records.
The reported class counts include source validation and test images. Recount
after constructing a leakage-controlled training split.

The third script requires OpenCV and NumPy in the local ML environment. It
writes `geometric_matches.jsonl` and `geometric_summary.json` in the same folder.
The generated `spatial_class_balance.svg` shows the exact-hash counts. The
`gingivitis_geometric_strong.jpg` sheet contains the seven inspected pairs from
this audit.

## Next priorities

- Confirm ODS usage terms and use only unambiguous nonempty calculus masks.
- Use the benign ulcer subset from OralTriD with grouped splits. Consider
  Autooral aphthous masks for academic work within its stated terms.
- Seek spatial discoloration labels and clinically confirmed hypodontia
  evidence. A visible gap alone cannot establish congenital absence.
- Consider gingivitis as the next additional finding. Obtain explicitly assessed
  negatives and evaluate it on independent images. Use class-aware sampling
  or loss weighting for the student and report per-class precision, recall and
  AP on held-out data. Treat unlabeled findings as unknown.
- Use [IOP-Compass](https://ditto.ing.unimore.it/iop-compass/) for tooth
  anatomy when access is available. Tooth masks do not establish a normal
  diagnosis or a missing-tooth cause.
- Keep healthy labels explicit. Do not infer normal from absent masks.
- The [MultiDentNet paper](https://www.nature.com/articles/s41598-026-52264-6)
  links its dental data to the already audited Kaggle Oral Diseases source.
  Its reported image count does not establish independent new examples.
