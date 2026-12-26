# Dataset register

## Current dataset

[ToothPic V2.1](data/DENTAL_CANONICAL_V2_1.md) is the current six-class
detection dataset. It keeps the V2 split and source annotations but removes
all school-teacher boxes. It has 2,880 training, 354 validation and 355 test
images. V2 and V1 remain separate frozen datasets for historical comparisons.
Do not use their scores as if the training populations were identical.

The [dataset acquisition guide](data/DATASET_ACQUISITION.md) lists the source
pages, known access and license limits, local inputs, rebuild commands and the
current input-integrity result. A **photo family** means files believed to
show the same underlying photograph; grouping these files helps prevent known
photo copies from crossing splits, but it does not prove patient independence.
Some older tables use **source-native boxes** for rectangles supplied by the
original dataset before ToothPic changed them.
The [registry](data/DENTAL_REGISTRY.md) preserves original labels, geometry
and provenance. The [detection guide](DETECTION_TRAINING.md) covers training,
evaluation and Scan inference.

Active classes are caries, calculus, hypodontia including missing tooth,
mouth ulcer, tooth discoloration, gingivitis and plaque. Erythroplakia,
leukoplakia and lichen planus remain in the registry as excluded findings.
An absent box is unknown. The six-class school CNN remains a separate baseline.

## Spatial sources

| Source | Annotation and use | Limits |
| --- | --- | --- |
| [HI BOGI](https://universe.roboflow.com/research-ncd8x/deteksi-dini-karies-icdas) | COCO D1-D6 boxes map to caries. D0 is excluded from positives. [Benchmark](ml/HIBOGI_TEACHER_EVALUATION.md). | The [pinned mirror](https://huggingface.co/datasets/Frallex/Caries_Bounding_Box/tree/61973c6676ba45a6d51a5e09559c4d9a29dca767) and source list different licenses. Verify terms. |
| [Lesi Intraoral](https://universe.roboflow.com/oelya-s/lesi_intraoral/dataset/2) | Instance polygons for caries, calculus, ulcer, gingivitis and excluded lesions. Bounds are used for detection. | Source splits and images overlap. Patient identity is unverified. |
| [Kaggle Oral Diseases](https://www.kaggle.com/datasets/salmansajid05/oral-diseases) | Paired YOLO boxes for caries, ulcer, discoloration and gingivitis. Preferred on overlap. | Only paired nonempty labels were retained. License is unknown. |
| [Oral Diseases 2](https://universe.roboflow.com/14thlab/oral-diseases-2-2atky/dataset/1) | YOLO boxes for six active classes including hypodontia. | Substantial overlap across original splits and sources. |
| [Dental Dataset](https://universe.roboflow.com/dental-dataset-6wcff/dental-dataset-wq8vm/dataset/1) | Boxes and polygons. Missing tooth maps to hypodontia, caries/decay to caries, and calculus/stain to calculus. | The combined calculus/stain label can include stain alone. Original labels remain in provenance. |
| [DentalModel v2](https://universe.roboflow.com/rflowworkspace/dentalmodel-whoje/dataset/2) | YOLO boxes, including hypodontia and tooth discoloration. CC BY 4.0. | The export stretches photos to 512x512. Only source-native siblings can enter validation or test. |
| [Dental Data LnA v6](https://universe.roboflow.com/meetridentalodmv1/dental-data-lna/dataset/6) | COCO polygons, including hypodontia and tooth discoloration. MIT. `discoloration` maps to tooth discoloration and `cavity` to caries. | The export stretches photos to 640x640 and includes augmented copies. Only source-native siblings can enter validation or test. |
| [Hypodontia](https://universe.roboflow.com/hypodontia/hypodontia-wb6lf/dataset/1) and [Tooth Discoloritation](https://universe.roboflow.com/skripsi-yolo11-sdj44/tooth-discoloritation-i8nq2/dataset/1) | Polygon or box bounds for hypodontia and discoloration. | Many images overlap school photos. Hypodontia export terms say Private. |
| [Focused calculus](https://universe.roboflow.com/image-segmentation-ltmbq/calculus-dataset/dataset/1) and [discoloration](https://universe.roboflow.com/image-segmentation-ltmbq/tooth-discoloration-dataset-6lviy/dataset/1) | Polygon bounds. | Augmented exports contain repeated images. |
| [ODS](https://github.com/LintaoPeng/Oralformer) | Masks for caries, calculus and plaque. | Explicit dataset permission was not established. |
| [Autooral](https://github.com/wurenkai/HF-UNet-and-Autooral-dataset) and [OralTriD](https://zenodo.org/records/15702341) | Aphthous or benign ulcer mask and polygon bounds. | Autooral is academic-use only. OralTriD lists CC BY 4.0. |
| [GingivitisSeg](https://zenodo.org/records/21098897) | Gingivitis mask bounds. | Positive-only masks. Check rights for secondary images. |

Source-specific labels and attribution remain in the registry. Confirm rights
before training for a new use or redistributing data. Original source splits
are recorded as provenance. Missing annotations remain unknown.

## Supplementary and planned data

The school `data/dataset.zip` has 4,375 images in six folders. It has no
bounding boxes or supplied train, validation and test partitions. The
[teacher pipeline](ml/SCHOOL_TEACHER_PIPELINE.md) produces pseudo-labels used in
canonical training only. Validation and test use source annotations.
ToothPic V2.1 removes all such teacher boxes; its family split and build policy
are documented in the [V2.1 dataset guide](data/DENTAL_CANONICAL_V2_1.md).
The original six-class CNN has its own coursework splits.

[IOP-Compass](https://ditto.ing.unimore.it/iop-compass/) is a planned tooth
instance source with FDI masks. Access and licensing must be checked before
integration.

## Candidate research

DentalModel v2 and Dental Data LnA v6 are included in the canonical source
graph. Their stretched images can enter training when selected. The other
research below stays outside the frozen export. A new source needs photo-family
matching and an explicit lock before it can change evaluation populations.

- [DentalModel v2](https://universe.roboflow.com/rflowworkspace/dentalmodel-whoje/dataset/2)
  declares CC BY 4.0. The local `DentalModel.v2i.yolov8.zip` in
  `data/external/roboflow/` has SHA-256
  `63b6f0980ecaec5c3fbd9a061c2a32cbbe986d0f266ee4156509e2aa62bd8b35`.
  It contains 933 entries, including 253 hypodontia-positive and 88
  discoloration-positive images. The export stretches images to 512x512.
  The [local audit](../data/audits/dentalmodel_v2_candidate_audit/summary.json)
  grouped 625 photo candidates, 472 linked to the registry and 153 without a
  verified registry link.
- [Dental Data LnA v6](https://universe.roboflow.com/meetridentalodmv1/dental-data-lna/dataset/6)
  declares MIT. The local `Dental_Data_LnA.v6i.coco-segmentation.zip` in
  `data/external/roboflow/` has SHA-256
  `1665cc9e00261b8adf07a19b0d79d866b74e95ee3dbaa27d793e8e23aa40178b`.
  The export contains 741 entries, including augmented training copies, with
  233 hypodontia-positive and 122 discoloration-positive entries. It stretches
  images to 640x640. The [local audit](../data/audits/lna_v6_candidate_audit/summary.json)
  grouped 315 photo candidates, 217 linked to the registry and 98 without a
  verified registry link. For this audit, `discoloration` maps to tooth
  discoloration and `cavity` maps to caries. The ZIP retains the polygons.
- A cross-source ORB check grouped the two exports together and found 176
  groups without a verified registry link, including 81 hypodontia and 18
  discoloration groups. Classes can overlap. These are provisional photo
  groups, and the search can miss copies. Existing mechanical quality checks
  flagged none of the entries, but they do not verify the labels or detect
  every bad image. Neither stretched export qualifies as an original for
  validation or test under the current policy. The canonical build also checks
  new photos against the older candidate sources before splitting.
- [Missing Tooth v6](https://universe.roboflow.com/tooth-problem/missing-tooth-hod1j/dataset/6)
  and [Seer v20](https://universe.roboflow.com/seer-jtb9k/tooth-discoloration/dataset/20)
  are already in the frozen pipeline. The older candidate audit found 399/1,153
  and 147/160 entries linked to the registry, respectively. Do not count them
  again as new sources.
- [Prediksi Penyakit Gigi](https://github.com/bagas331/Prediksi-Penyakit-Gigi)
  contains 192 paired discoloration images and 333 boxes in its YOLO export.
  All 150 sampled images matched the local Kaggle source by SHA-256.
  The boxes sometimes cover several teeth, and dataset reuse terms were not
  found. Its four-class YOLO export has no hypodontia class. The temporary
  download was removed.
- [OralSDv1](https://github.com/enderXM249/OralSDv1/tree/b5898c20ec9333da74befbd7cc3d6d00ebe0f7f8)
  has 204 hypodontia and 181 discoloration entries. All matched local source
  hashes. It provides image labels, and no dataset license was specified.
  The temporary download was removed.
- [Teeth Detection v2](https://github.com/amiraijaz/Plaque-Segmentation/tree/322a9030fae3e9e16db347a79ed027f1a20eb8ff/Teeth%20Detection.v2i.yolov8)
  supplies plaque polygons only. The upstream export declares CC BY 4.0.
  The local copy is `data/external/roboflow/Teeth_Detection.v2i.yolov8.zip`,
  SHA-256 `3e888d2993c2fa58abd3046f0718ba3e386b55e05c825998398de08ed46ca107`.
  It contains the original export files, excluding caches and repository
  models. Its 8,158 entries collapse to 649 filename groups, 267 of which span
  source splits. One representative per group was checked against the frozen
  images with the existing `Index.candidates` and `verified_transform`.
  They verified 52 matches, all without existing plaque boxes. The remaining
  597 groups are unverified, and filename groups are not confirmed patients or
  unique photos. Some polygons span multiple teeth and gum margins. The source
  declares stretching and augmentation, so its splits cannot be reused.

Hypodontia and generic missing-tooth labels share a detector class today.
[Hypodontia means a tooth failed to develop](https://www.uclh.nhs.uk/our-services/find-service/dental-services/hypodontia-clinic).
The source labels can also describe acquired tooth loss. Photos alone may
not distinguish those causes. The original label names remain in provenance.

## Research-only negative candidates

[MIO](https://zenodo.org/records/22047269), by Izquierdo Vega and colleagues,
is CC BY 4.0. Its healthy gingiva and gingivitis archives are used in the
[shortcut study](ml/DENTAL_SHORTCUT_STUDY.md). These labels cover gingivitis
only. The frozen dataset does not include this candidate source.

## Historical detection experiments

Earlier detection views and their results are superseded. Historical reports remain in ml/results/ and source manifests in data/splits/. Use the [canonical pipeline](data/DENTAL_CANONICAL.md) for all current work.

## Historical classification ablations

The Caries-Spectra addition was removed after a framing mismatch. In the
HI BOGI addition, Run 7 reached 94.50% accuracy and 89.01% macro-F1 on the
internal test, versus Run 5 at 95.55% and 92.15%. On 20 HI BOGI images, Run 7
scored 100% and Run 5 45%. Run 5 remained the baseline because single-class
additions can introduce source shortcuts. These small external results do
not establish clinical generalization. See the
[classification notebook](../ml/notebooks/01_Htet%20Aung_Custom%20CNN.ipynb).
