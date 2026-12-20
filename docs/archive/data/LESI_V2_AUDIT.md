# Roboflow segmentation export audit

> Historical archive. This document records a past experiment or audit.
> Its commands, counts and recommendations may be outdated. Use [Dataset register](../../data/DATASETS.md), [dental registry](../../data/DENTAL_REGISTRY.md) and [photo splits](../../data/DENTAL_FAMILY_SPLITS.md) for current guidance.
> Original file `docs/LESI_V2_AUDIT.md` at `a7516bc`.

## Lesi_Intraoral v2

The [Lesi_Intraoral v2](https://universe.roboflow.com/oelya-s/lesi_intraoral/dataset/2)
YOLOv8 export is available locally as
`data/external/roboflow/Lesi_Intraoral.v2i.yolov8.zip`. It contains normalized
polygons in YOLO text files, 3,119 images (2,339 train, 468 validation, 312 test)
and six classes. The export records CC BY 4.0, auto-orientation and a stretch
to 640x432. Preserve attribution, source metadata and original masks. Verify
upstream image rights before product use or redistribution.

The ZIP passed a CRC check. All image labels parsed with valid normalized
geometry. `data/external/roboflow/lesi_v2_audit/detection_labels.zip` contains
the derived YOLO boxes and a dataset YAML. Each box uses the polygon's minimum
and maximum x and y coordinates. The ZIP contains labels only, so images are
not duplicated. The original segmentation archive is unchanged.

| Class | Positive image hashes | Polygon instances | Candidate lineages | No annotated reference match | Train-only, no reference match |
| --- | ---: | ---: | ---: | ---: | ---: |
| Calculus | 602 | 2,941 | 531 | 477 | 296 |
| Caries | 854 | 3,661 | 653 | 419 | 261 |
| Erythroplakia | 310 | 327 | 259 | 251 | 170 |
| Gingivitis | 615 | 1,799 | 422 | 280 | 159 |
| Leukoplakia | 385 | 431 | 310 | 302 | 201 |
| Ulcer | 490 | 861 | 322 | 152 | 92 |

Class counts overlap. The export contains 2,891 distinct image hashes. The
audit grouped exact copies and strong visual matches into 2,120 candidate
lineages. Of these, 311 cross the supplied splits. Keep those groups out of
evaluation until splits are rebuilt. A lineage is a probable image family,
not a verified patient identity.

The reference set includes school, HI BOGI, Kaggle, ODS, Autooral, OralTriD and
GingivitisSeg. "No annotated reference match" permits a school-only match
because school folder labels are not source spatial annotations. "No reference
match" excludes school matches too. The train-only column excludes groups
crossing source splits. These are estimates of possible additions, not proof
of independent patients or completed training data. The matching procedure
uses exact SHA-256, orientation-aware perceptual hashes and SIFT/RANSAC checks.
It can miss crops, rotations and other copies. Patient IDs were unavailable.

Seeded contact sheets and matched-pair sheets were visually inspected locally.
They show plausible lesion regions and also broad or ambiguous outlines,
especially for calculus and gingivitis. Some images show tongue or other oral
tissue. The visual check does not establish clinical correctness or model
accuracy. The local audit folder contains the sheets and per-image records.

## Effect on imbalance

The [previous spatial audit](ANNOTATED_DATASET_AUDIT.md) counted 3,724 caries,
358 calculus, 1,071 gingivitis, 832 ulcer and 169 discoloration positive hashes.
Lesi could add useful calculus, ulcer and gingivitis coverage. It also adds
erythroplakia and leukoplakia. It has no dedicated discoloration, hypodontia or
normal class.

For a conservative illustration, adding the train-only lineages with no
reference match gives approximately 654 calculus, 3,985 caries, 1,230 gingivitis
and 924 ulcer examples. Across those four shared targets the largest-to-smallest
ratio changes from about 10.4 to 6.1. Including unchanged discoloration leaves
the ratio around 23.6, compared with 22.0 previously. The comparison mixes
previous exact hashes with candidate lineages and all-split baseline counts.
It is not a final merged split or a measure of model performance. Rebuild the
registry with patient and duplicate groups before making a training claim.

## Focused segmentation exports

The [calculus v1](https://universe.roboflow.com/image-segmentation-ltmbq/calculus-dataset/dataset/1)
and [tooth discoloration v1](https://universe.roboflow.com/image-segmentation-ltmbq/tooth-discoloration-dataset-6lviy/dataset/1)
exports are also stored under `data/external/roboflow/`. Both record CC BY 4.0,
one class and a 640x640 stretch. Their versions include random rotations up to
20 degrees and two versions per source image. The exported totals therefore
overstate the number of independent images. The focused audit and derived box
labels are under `data/external/roboflow/focused_audit/`.

| Export | Images | Polygons | Candidate lineages | Same-class spatial match | No same-class match | Train-only, no same-class match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Calculus | 164 | 1,119 | 81 | 78 | 3 | 3 |
| Tooth discoloration | 285 | 1,187 | 143 | 135 | 8 | 7 |

The calculus split is 156/8 train/validation, with three candidate lineages
crossing the split. Discoloration is 270/15, with no crossing lineage detected.
Neither export has a test split. All polygons parsed and the derived boxes
passed a full geometry check. The actual YAML has one condition class per
export. The group estimates combine source filename variants and strong visual
matches. Same-class matches were checked against the available spatial labels,
including Lesi for calculus and Kaggle for discoloration. All 81 calculus
lineages matched an audited reference image. For discoloration, 8 had no
reference match. Existing images can have different annotations, so retain
source provenance and prefer Kaggle on overlapping same-class labels.

With both focused exports, the conservative illustration above reaches about
657 calculus and 176 discoloration examples, with caries still at 3,985.
The largest-to-smallest ratio for the four spatially supported original
findings plus gingivitis is about 22.6, compared with 22.0 before these additions.
The small discoloration gain leaves the imbalance largely unresolved. No dedicated
hypodontia or normal spatial labels were found. These figures remain provisional
and do not define a merged training split.

![Spatial coverage before and after estimated additions](../figures/roboflow_spatial_balance.svg)

The focused contact sheets show some whole-tooth outlines and some broad
gum-adjacent regions. Matched-pair sheets show repeated or transformed images
across sources. Visible stain and calculus can coexist, so the class definitions
need careful treatment. The visual check provides no clinical validation.

## Reproduce on Windows

From the repository root, using the ML environment with Pillow, NumPy and
OpenCV installed, run the following commands.

```powershell
ml\.venv\Scripts\python.exe scripts\audit_roboflow_lesi.py
ml\.venv\Scripts\python.exe scripts\audit_roboflow_focused.py
ml\.venv\Scripts\python.exe scripts\audit_roboflow_focused.py --match-sheets-only
ml\.venv\Scripts\python.exe -m unittest discover -s scripts -p test_audit_roboflow_lesi.py -v
```

The full audits index the other local archives listed in the dataset register
and can take several minutes. Missing reference archives reduce overlap
coverage. `--summarize-only` on the Lesi script regenerates lineage statistics
from its existing records. To materialize Lesi detection data in a fresh
directory, extract the original ZIP, then overlay the derived labels ZIP.

```powershell
Expand-Archive -LiteralPath data\external\roboflow\Lesi_Intraoral.v2i.yolov8.zip -DestinationPath data\external\roboflow\lesi_detection
Expand-Archive -LiteralPath data\external\roboflow\lesi_v2_audit\detection_labels.zip -DestinationPath data\external\roboflow\lesi_detection -Force
```

The overlay replaces segmentation text in the extracted copy only. Keep the
original archive for masks and provenance. Apply the same procedure to each
focused archive and its corresponding `*_detection_labels.zip`. All images,
generated labels and sheets stay under gitignored `data/`. No model was trained
or evaluated in this audit.

The focused derived labels are `focused_audit/calculus_detection_labels.zip`
and `focused_audit/discoloration_detection_labels.zip`, relative to
`data/external/roboflow/`. Their original archives are
`Calculus_Dataset.v1i.yolov8.zip` and `Tooth_Discoloration_Dataset.v1i.yolov8.zip`.
Use a fresh destination for each extracted dataset. The matching YAML files
are included in the labels ZIPs.

The focused script also supports `--summarize-only` to recompute its same-class
comparison from existing records. Run it after the Lesi audit has generated
its records. Archive SHA-256 values are recorded in the local summary files.

## Download traffic

The three distinct ZIP payloads total 104,662,797 bytes. The browser also
downloaded a second identical discoloration ZIP of 10,933,554 bytes, for
115,596,351 bytes of completed ZIP payload. The recorded HTTP probes added
113,594 bytes of request and response headers and bodies. Browser page assets,
failed attempts, DNS, TLS and transport overhead were not fully measured.
These figures are not a complete network-interface total.
