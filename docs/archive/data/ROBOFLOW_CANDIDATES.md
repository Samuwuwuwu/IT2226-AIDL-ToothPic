# Roboflow candidate review

> Historical archive. This document records a past experiment or audit.
> Its commands, counts and recommendations may be outdated. Use [Dataset register](../../data/DATASETS.md), [dental registry](../../data/DENTAL_REGISTRY.md) and [photo splits](../../data/DENTAL_FAMILY_SPLITS.md) for current guidance.
> Original file `docs/ROBOFLOW_CANDIDATES.md` at `a7516bc`.

## Findings

The [segmentation export audit](LESI_V2_AUDIT.md) records the downloaded
Lesi, calculus and discoloration datasets, derived boxes and overlap checks.
The [detection export audit](ROBOFLOW_DETECTION_AUDIT.md) now covers local
exports of 14ThLab Oral Diseases 2, tooth discoloritation, Dental Dataset and
the focused hypodontia project. It records overlap, split leakage and derived
boxes. The calculus listing remains a candidate.

| Priority | Project | Listed contents | Why investigate |
| --- | --- | --- | --- |
| 1 | [oral-diseases 2, 14ThLab](https://universe.roboflow.com/14thlab/oral-diseases-2-2atky/dataset/1) | 6,444 images, one detection version, calculus, caries, gingivitis, hypodontia, tooth_discolation, ulcer | Covers five school finding names plus gingivitis. Check overlap first. The separate GILANG listing has a documented visual match to a school image. The relationship between the two projects is unverified. |
| 2 | [tooth discoloritation, Skripsi YOLO11](https://universe.roboflow.com/skripsi-yolo11-sdj44/tooth-discoloritation-i8nq2) | 396 images, one detection version, tooth discoloration | Focused candidate for the small set of spatial discoloration labels. Check whether annotations cover teeth, stains, or both. |
| 3 | [Teeth Calculus, Comsats](https://universe.roboflow.com/comsats-uuniversity-wah-campus/teeth-calculus) | 826 images, two detection versions, calculus | Focused candidate for calculus. Check source, overlap and whether staining is distinguished from calculus. |
| 4 | [Dental Dataset](https://universe.roboflow.com/dental-dataset-6wcff/dental-dataset-wq8vm) | 10,957 images, one detection version, 12 listed classes including missing tooth and tooth discoloration | Broad candidate with mixed conditions. The listing includes labels such as `calculustooth stain` and `cariestooth decay`; inspect the actual class file before mapping. Missing tooth alone does not establish hypodontia. |
| 5 | [hypodontia](https://universe.roboflow.com/hypodontia/hypodontia-wb6lf) | 105 images, one detection version, classes `hypodotia` and `objects` | Small structural candidate. Inspect the meaning and placement of boxes and separate generic objects. |

The public listings identify CC BY 4.0. The focused hypodontia export says
Private, so confirm rights before use. Verify original image rights and retain
attribution. Counts are project image totals, not counts for any one class, and
can include duplicates or augmented images. The detection audit supersedes the
initial overlap questions in the table.

Two smaller segmentation listings are [tooth discoloration](https://universe.roboflow.com/image-segmentation-ltmbq/tooth-discoloration-dataset-6lviy)
with 150 images and [calculus](https://universe.roboflow.com/image-segmentation-ltmbq/calculus-dataset)
with 86 images. The v1 exports contain one condition class each and include
rotated variants. See the [export audit](LESI_V2_AUDIT.md) for counts. A related
[hypodontia segmentation listing](https://universe.roboflow.com/image-segmentation-ltmbq/hypodontia-dataset-2-s9b87)
lists 131 images and no dataset version. Check export availability and label
definitions before considering these as additional supervision.

## Baseline for comparison

The existing [annotated dataset audit](ANNOTATED_DATASET_AUDIT.md) counts unique
positive image hashes across all source splits. It reports 3,724 caries, 358
calculus, 832 mouth ulcer, 169 tooth discoloration and 1,071 gingivitis images.
It found no dedicated spatial annotations for hypodontia or normal. These are
source-annotation counts before patient and near-duplicate grouping. Accepted
school pseudo-labels remain separate secondary supervision.

## Next export checks

1. Export the pinned version of each remaining candidate as detection or
   segmentation data, retaining original class names, splits and attribution.
   The remaining calculus listing needs an export audit.
2. Count positive images and instances per class and split. Compare exact
   hashes and visual matches against school, HI BOGI, Kaggle and the other
   audited sources. Group related images before making any training split.
3. Inspect a sample of overlays for class meaning and location. Missing tooth
   and hypodontia now share the canonical detection class. Preserve the
   original labels in the [registry](../../data/DENTAL_REGISTRY.md).
4. Report net new unique positives and held-out coverage per class. Keep
   incomplete annotations unknown and keep source test groups out of training.
