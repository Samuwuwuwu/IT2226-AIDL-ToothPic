# Dataset register

## Current detection protocol

The official source-only training split is
[dental_family_v3](DENTAL_FAMILY_SPLITS.md), with 9,981 training, 1,248
validation and 1,248 test photo families. Its seven active classes are caries,
calculus, hypodontia including missing tooth, mouth ulcer, tooth discoloration,
gingivitis and plaque. The registry preserves excluded labels and source
provenance. Original source splits are retained as provenance only. Photo
families can still share patients across splits.

The [training guide](DETECTION_TRAINING.md) describes the YOLO exporter,
source-scope masking and optional training-only school supplementation. The
original six-class CNN remains a separate baseline. The historical audits
below describe the sources at the time they were examined.

## Local annotated dataset audit

The [annotated dataset audit](ANNOTATED_DATASET_AUDIT.md) records the downloaded
ODS, Autooral, OralTriD and GingivitisSeg archives, measured coverage, usage
restrictions and duplicate checks. Gingivitis is an active v3 target.
Selected source annotations are included in the v3 registry and split.
The [Roboflow segmentation audit](LESI_V2_AUDIT.md) records the local Lesi,
calculus and discoloration exports, derived boxes and overlap estimates.
The [detection export audit](ROBOFLOW_DETECTION_AUDIT.md) covers Oral Diseases 2,
focused hypodontia and discoloration, and the broad Dental Dataset.
The [consolidated registry](DENTAL_REGISTRY.md) now holds their selected
annotations and image references after duplicate cleanup. The
[balance audit](DENTAL_REGISTRY_ANALYSIS.md) records current counts and split risks.

## Supervision priorities

The target is multi-condition analysis. Use source-annotated datasets
as primary supervision after checking their definitions, coverage and splits.
The school archive and teacher outputs remain supplementary. The external
sources below are candidates for training. Selected annotations are indexed
locally in the registry and exported to the v3 detection dataset.
Historical source audit figures below describe their original audit stages.

| Priority | Source | Target and annotation | Status |
| --- | --- | --- | --- |
| 1 | [HI BOGI / Deteksi Dini Karies ICDAS](https://universe.roboflow.com/research-ncd8x/deteksi-dini-karies-icdas) | Caries, COCO boxes with D0-D6 grades in the [pinned public mirror](https://huggingface.co/datasets/Frallex/Caries_Bounding_Box/tree/61973c6676ba45a6d51a5e09559c4d9a29dca767) | Caries boxes included in v3. |
| 2 | [Lesi_Intraoral](https://universe.roboflow.com/oelya-s/lesi_intraoral/dataset/2) | Calculus, caries, erythroplakia, gingivitis, leukoplakia and ulcer, with instance segmentation | Selected polygon bounds included in v3. Rare targets remain in the registry. |
| 3 | [IOP-Compass](https://ditto.ing.unimore.it/iop-compass/) | Tooth-instance masks with FDI numbers and view labels | Later anatomy work, patient-disjoint source splits reported |
| Supplementary | School oral dataset | Six image-level labels, plus experimental teacher proposals | Baseline and local teacher run exist |
| Additional | [GingivitisSeg](https://zenodo.org/records/21098897) | 961 pixel-level gingival inflammation masks, 672/144/145 source splits | Selected mask bounds included in v3. Positive-only; confirm rights before redistribution. |
| Additional | [Kaggle Oral Diseases v3](https://www.kaggle.com/datasets/salmansajid05/oral-diseases) | YOLO boxes for caries, ulcer, tooth discoloration and gingivitis in one subset | Selected annotations included in v3. Substantial school overlap and original split leakage. |
| Additional | [Oral Diseases 2, 14ThLab](https://universe.roboflow.com/14thlab/oral-diseases-2-2atky/dataset/1) | YOLO boxes for calculus, caries, gingivitis, hypodontia, tooth discoloration and ulcer | Selected annotations included in v3. Substantial duplicate and original split overlap. |
| Additional | [Hypodontia](https://universe.roboflow.com/hypodontia/hypodontia-wb6lf/dataset/1) | Hypodontia polygons | Selected annotations included in v3. Export terms say Private. |
| Additional | [Tooth discoloritation](https://universe.roboflow.com/skripsi-yolo11-sdj44/tooth-discoloritation-i8nq2/dataset/1) | Discoloration boxes and polygons | Selected derived boxes included in v3. |
| Additional | [Dental Dataset](https://universe.roboflow.com/dental-dataset-6wcff/dental-dataset-wq8vm/dataset/1) | Boxes and polygons for discoloration, missing tooth and other findings | Selected boxes included in v3. Missing tooth maps to hypodontia. Combined labels remain source-specific. |

The pinned HI BOGI mirror used in the existing benchmark contains 3,221
images with D0-D6 boxes. Preserve the original grades. The existing binary
benchmark maps D1-D6 to caries and excludes D0 from positives. Check source
coverage before treating any image or region as a negative. The Roboflow
listing identifies CC BY 4.0, while the mirror card lists MIT. Retain upstream
attribution and verify the applicable terms before redistribution. See the
[HI BOGI evaluation](HIBOGI_TEACHER_EVALUATION.md) for the pinned archive and
benchmark protocol.

The [Lesi_Intraoral v2 export](LESI_V2_AUDIT.md) contains 3,119 images and
normalized instance polygons. The audit found substantial duplicate and
cross-split risk. Boxes were derived from the polygons while preserving the
original archive. Patient independence and annotation coverage remain unverified.
The
[IOP-Compass project](https://lorenzoborghi.it/iop-compass/) reports 5,000 photographs
from 1,000 patients, five views per patient, expert-verified FDI masks and
frozen patient-disjoint splits. Verify its access and licensing terms before
integration. Tooth masks support localization and numbering. They do not
establish the reason for an absent tooth.

## Class imbalance and Lesi_Intraoral

The school counts below are image-level folder labels. External sources can
contain multiple instances or classes per image, so their box or mask counts
cannot be added directly to the school class totals.

| School class | School images | Share | Lesi contribution |
| --- | ---: | ---: | --- |
| calculus | 1,296 | 29.6% | Same named target, definitions to check |
| caries | 219 | 5.0% | Same named target, definitions to check |
| hypodontia | 1,251 | 28.6% | No dedicated annotation |
| mouth_ulcer | 265 | 6.1% | Candidate mapping from ulcer |
| normal | 286 | 6.5% | No dedicated annotation |
| tooth_discoloration | 1,058 | 24.2% | No dedicated annotation |

The largest school class has 5.92 times as many images as the smallest.
The [Lesi audit](LESI_V2_AUDIT.md) estimates 296 calculus, 261 caries,
159 gingivitis and 92 ulcer train-only image lineages without a match in the
audited references. It also provides erythroplakia and leukoplakia. The focused
calculus and discoloration exports are audited there as well. Source and school
counts remain separate. Hypodontia and normal have no dedicated Lesi labels.
Do not infer negative labels from missing annotations or treat these estimates
as patient-safe training splits.

### Oral Diseases 2 and other detection exports

The [detection export audit](ROBOFLOW_DETECTION_AUDIT.md) records the four
downloaded versions, class counts, derived boxes, visual samples, provenance
and overlap checks. Oral Diseases 2 includes five school finding names and
gingivitis. Normal has no dedicated annotation. The [GILANG listing](https://universe.roboflow.com/gilang-yxktz/oral-diseases-2)
has the same name and listed image count as 14ThLab's project. One public
[example](https://universe.roboflow.com/gilang-yxktz/oral-diseases-2/images/00ljSiEcEKtLMubXjK50)
matched a school image. The relationship between the projects remains unverified.

The audit finds substantial cross-split and school overlap. Missing tooth and
hypodontia share the canonical detection class `hypodontia`. Source labels
remain in the registry for provenance. The exports have not been integrated
into training.

### Local Kaggle Oral Diseases v3 audit

The [Kaggle archive](https://www.kaggle.com/datasets/salmansajid05/oral-diseases)
contains 13,862 image files, including augmented images and several folders
without box labels. The paired YOLO subset has 1,508 images and 3,547 boxes.
Only paired, nonempty image and label files were copied to
`data/external/kaggle_oral_diseases_annotated_v3/`. After verifying every copied
file against the source ZIP, the ZIP was removed to reclaim space. Original
YAML and label lists are retained in `source_metadata/`. The subset's
`manifest.jsonl` records source paths, split and SHA-256 hashes. These local
files are gitignored.
The source YAML lists four class names but sets `nc: 1`. The subset YAML sets
`nc: 4` and preserves the listed class order. The Kaggle license is listed as
unknown. Check permission before reuse or redistribution.

| YOLO class | Paired images with class | Boxes | Unique image hashes | Unique hashes absent from school ZIP |
| --- | ---: | ---: | ---: | ---: |
| Caries | 843 | 2,086 | 817 | 612 |
| Ulcer | 265 | 369 | 242 | 21 |
| Tooth Discoloration | 192 | 333 | 176 | 0 |
| Gingivitis | 217 | 759 | 150 | 115 |

Images can contain multiple classes, so class totals do not sum to the number
of pairs. The source split has 1,465 training and 43 validation pairs. The
1,508 pairs contain 1,373 unique image hashes, of which 630 also occur in the
school ZIP. There are 30 image hashes in both source splits. For 79 repeated
image hashes, the sorted box annotations differ across copies. All copied
labels parse as nonempty, normalized YOLO boxes inside the image bounds.
The exact-hash audit cannot detect resized, flipped or otherwise augmented
copies. The counts therefore do not establish independent new images or a
safe evaluation split. No patient identifiers were established in this audit.

The local visual sample at
`data/external/kaggle_oral_diseases_audit/annotated_sample.jpg` includes
examples of text overlays, stretched augmentation and uncertain box placement.
It is a seeded, class-stratified visual check of 16 images and has no clinical
verification. The archive has no paired boxes for calculus or hypodontia.
It adds potential caries and gingivitis examples, with limited exact-hash-new
ulcer examples and no exact-hash-new discoloration examples. Compared with
Lesi, it supplies discoloration boxes while Lesi lists additional tissue
targets and masks. The [Lesi audit](LESI_V2_AUDIT.md) reports estimated unique
class counts. Deduplicate
across sources and group related images before measuring class balance or
creating evaluation splits.

The downloaded archive SHA-256 is
`0f17eb5efff8ceba5ecb00b2667cebaa6d014c0e1ae44d160ecc30a9de64a367`.

The local `data/external/kaggle_oral_diseases_audit/source_preference.jsonl`
indexes exact image hashes and prefers Kaggle annotations over school images.
It retains references to all copies and flags conflicting Kaggle annotations.
For repeated Kaggle images, the first source path is the deterministic
representative. Review the flagged alternatives before using those labels.
The school ZIP remains unchanged. The index contains 1,373 unique Kaggle
images and 3,192 school-only hashes, for 4,565 preferred hashes in total.
It does not resolve near-duplicates or establish patient-safe splits.

### Public example inspection

The following observations come from selected public annotation views.
They are a small, non-random visual check and have no independent clinical
verification. They cannot establish precision, recall or mAP.

| Source | Visible example | Observation |
| --- | --- | --- |
| Lesi | [Calculus and gingivitis](https://universe.roboflow.com/oelya-s/lesi_intraoral/images/06BUjDK2DMD3iuKbly4E) | Two calculus regions and a larger gingivitis region show how multiple labels can coexist. |
| Lesi | [Caries](https://universe.roboflow.com/oelya-s/lesi_intraoral/images/0DPr6qThH1a61Xo7gbgi) | Three outlines include a dark posterior area whose interpretation is unclear from the image. |
| Lesi | [Leukoplakia](https://universe.roboflow.com/oelya-s/lesi_intraoral/images/048NStZWU6lNsJgiPCkw) | A broad tongue region is outlined, illustrating the need for oral tissue coverage. |
| oral-diseases 2 | [Caries](https://universe.roboflow.com/gilang-yxktz/oral-diseases-2/images/00IOng8ZNNjtaczbrRYY) | Four boxes cover discolored tooth areas. The image alone cannot distinguish stain from caries. |
| oral-diseases 2 | [Gingivitis](https://universe.roboflow.com/gilang-yxktz/oral-diseases-2/images/01alp6J2zNFt6lX4C7oM) | Eleven small boxes cover gum regions in a strongly saturated image. |
| oral-diseases 2 | [Ulcer](https://universe.roboflow.com/gilang-yxktz/oral-diseases-2/images/01dpf4uhrOtd435Sc6o6) | One box encloses a visible pale patch on oral tissue. |

Prioritize Lesi for its additional tissue targets and masks after checking
the export and provenance. Treat oral-diseases 2 as a candidate for boxes,
especially hypodontia, only after checking overlap, label definitions and
split leakage. Source annotations are useful for evaluation once their
coverage and quality have been assessed.

## Planned unified annotation registry

Keep a stable source and image ID, original relative path, source version,
image hash, original class and annotation ID, geometry and coordinate
convention, annotation type, mapped target and mapping version. Retain
patient or examination IDs and original split when provided, with access
controls for sensitive metadata. Record annotation coverage, exclusions and
unknown targets explicitly. Store teacher provenance, scores and acceptance
decisions separately from source annotations.

Keep all views from one patient in the same split and preserve authoritative
source splits where possible. Screen exact and near duplicates across sources
before creating training and evaluation partitions. If patient IDs are
unavailable, document that patient independence is unverified and keep
duplicate groups together. Resolve cross-source conflicts before evaluation.
Keep original archives local under gitignored `data/`, index paths and
hashes without copying images, and materialize only the selected split or
format needed for a run. Store large masks and generated exports locally.
Commit source citations, mappings, counts and reproducibility instructions.
See the [architecture](ARCHITECTURE.md) for the planned model boundaries.

## Shared school dataset

The dataset contains 4,375 images in six classes:

| Canonical class | Files |
| --- | ---: |
| calculus | 1,296 |
| caries | 219 |
| hypodontia | 1,251 |
| mouth_ulcer | 265 |
| normal | 286 |
| tooth_discoloration | 1,058 |

The local `data/dataset.zip` supplied for the annotation pilot contains these
class folders under `oral dataset/` and has no train/validation/test split.
It also contains unrelated documents, which the image loader ignores. Its
images remain split-unspecified. The fixed coursework split used in the Colab
notebooks must be sourced separately before held-out evaluation or training.
No Hibogi COCO annotations were present in this archive.

## External training additions (Member 4)

### 1. Caries-Spectra (Run 6 contrast experiment — removed from shared Drive)
- **Source:** *Caries-Spectra: A dataset of Enamel Caries* (Mendeley Data, DOI: `10.17632/9jnf2jvghy.2`), **CC BY 4.0**.
- **Subset tested:** `AdvanceEnamel_Caries` (`800` raw `224×224` macro crops → `261` flip/rot-unique → `240` train / `20` `external_test`, `1` near-dup dropped). Excluded `EarlyStageEnamel_Caries` and `NoEnamel_Caries`.
- **Outcome & status:** Kept `v1/test` `caries` F1 nearly flat (`75.00% → 75.68%`, Macro-F1 `92.15% → 90.88%`) due to tight single-tooth macro-crop framing vs. `v1` full-mouth shots. Removed `dataset/external_raw.zip` from shared Drive after Run 6 while retaining the run in `ml/notebooks/01_Htet Aung_Custom CNN.ipynb` (Drive: `04_member_4.ipynb`) as a documented domain-mismatch ablation.

### 2. HI BOGI AI — ICDAS Dental Caries (Run 7 wide-mouth ablation — evaluated)
- **Source:** Roboflow Universe `research-ncd8x/deteksi-dini-karies-icdas` (mirrored on Hugging Face `Frallex/Caries_Bounding_Box`), **CC BY 4.0** (`3,221` un-augmented `640×640` clinical/smartphone intraoral RGB photos with COCO `D0–D6` bounding boxes).
- **Included subset:** `345` flip/rotation-unique (`dHash <= 6`), non-grayscale `caries` photos staged in shared Drive at `dataset/external_hibogi_caries.zip` (`caries/`):
  - **Pool A (`265`):** numeric clinical intraoral stems (`^\d+(_|-Copy)?(_jpe?g|_png)?$`) with `>= 1` severe cavitated box (`D5`/`D6`).
  - **Pool B (`80`):** `HIBOGI_AI_*` wide-mouth smartphone shots (`seed=42`) with `>= 3` severe cavitated boxes (`D5`/`D6`).
- **Excluded subsets:** Hex/UUID-prefixed stems (visual audit flagged overlap with Kaggle/school `v1` photos) and `D0_only` (far-away child portraits / missing primary teeth colliding with `hypodontia`).
- **Evaluation invariant:** `school_oral_training_v1/val` (`n=378`) and `school_oral_training_v1/test` (`n=382`) remain completely untouched; Run 7 applies strict flip/rotation-invariant `dHash <= 10` + SHA-256 screening against all of `v1/{train,val,test}` and holds out `20` images into `external_test`.
- **Outcome & status:** Strict sym-`dHash <= 10` screening dropped **`55`** cross-dataset near-duplicates against `v1` (`dropped_near_dup_ref_sym`) and **`3`** intra-external near-duplicates (`dropped_near_dup_ext_sym`), keeping **`267`** train images (`caries` `155` → `422`) and **`20`** `external_test` holdout images. On untouched `v1/test` (`n=382`), Run 7 scored **`94.50%` accuracy / `89.01%` macro-F1** (best Epoch 38) vs. Run 5's `95.55%` / `92.15%` (`caries` F1 `75.00% → 65.12%` at `60.9%` precision / `70.0%` recall; `normal` F1 `92.86% → 87.27%`). On `HI BOGI external_test` (`n=20`), Run 5 (`v1`-only) scored **`45.0%` (`9/20`)** vs. Run 7's **`100.0%` (`20/20`)**. Kept **Run 5** as champion and retained Run 7 as a documented ablation showing that even framing-matched external clinical photos expose real `v1` generalization gaps, while single-class external additions introduce source-to-class shortcut bias without matching multi-class external data.

The Drive ZIP contains images only. The matching public COCO export and the
caries-box evaluation protocol are documented in
[HI Bogi teacher evaluation](HIBOGI_TEACHER_EVALUATION.md).
The [dental detector study](HIBOGI_DENTAL_TEACHERS.md) records the separate
checkpoint sources and their training data. No additional data was added to the
school training set.
