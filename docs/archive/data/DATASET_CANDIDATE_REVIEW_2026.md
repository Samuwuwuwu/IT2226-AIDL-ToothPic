# ToothPic candidate dataset review

> Research snapshot, December 2026. Use the [current dataset register](../../DATASETS.md) and [split guide](../../data/DENTAL_FAMILY_SPLITS.md) for training decisions.

## Main finding

Several public candidate previews repeat photos already in the local registry. This review
does not establish the overlap rate for a full dataset. Keep the official split unchanged
until full exports can be audited for image families, annotation style and rights.

## Public preview checks

| Project | Checked | Matched local registry | Notes |
| --- | ---: | ---: | --- |
| [OralScan](https://universe.roboflow.com/oralscan/oralscan) | 3 | 3 | Two aligned matches, one homography match. Its combined Calculus/Plaque class cannot be separated from the class name alone. |
| [Oral Health Issues](https://universe.roboflow.com/oral-health-issues/oral-health-issues-detection) | 12 | 12 | Eleven exact source hashes and one homography match. The 12 previews matched 11 distinct first registry IDs. |
| [Oral Diseases by Gilang](https://universe.roboflow.com/gilang-pappa-tanto-pambua-zplqr/oral-diseases-rmzuw) | 3 | 1 | This is a related project, not the requested [aparojasri upload](https://universe.roboflow.com/aparojasri/oral-diseases-rmzuw-j1rld). The two unmatched previews may have copies missed by the method. |
| [Oral hygiene detection 2](https://universe.roboflow.com/oralhygienedetection/oralhygienedetection2-pqbvd) | 0 | Unknown | Public metadata lists 470 images and debris, calculus and plaque. No preview match was verified. |

The gallery selections were small and non-random. The script compares exact hashes of
source entries, then tries orientation-aware perceptual hashes and strict alignment or
homography for the nearest 20 candidates. Crops, borders and edits can be missed.
The review did not download the complete candidate datasets. The related Oral Diseases
project and the requested upload list 9,155 images and the same six labels, including the
same spelling of tooth_discolation. This suggests a shared lineage, which remains unproven
for the requested upload.

The [local overlap sheet](../../../data/external/candidate_preview_audit_v1/overlap_review.jpg) shows previews beside local matches. The
[match evidence](../../../ml/results/dataset_candidate_review_v1/overlap.json) contains match evidence and the [preview URLs](../../../ml/results/dataset_candidate_review_v1/samples.json)
identify the public images. The sheets and preview images are local-only. The compact match evidence and public preview URLs are tracked.

## Annotation style

The [first](../../../data/external/candidate_preview_audit_v1/box_comparison_1.jpg), [second](../../../data/external/candidate_preview_audit_v1/box_comparison_2.jpg),
[third](../../../data/external/candidate_preview_audit_v1/box_comparison_3.jpg) and [fourth](../../../data/external/candidate_preview_audit_v1/box_comparison_4.jpg) sheets compare
public Oral Health Issues outlines with selected local registry v1 boxes on the same
photo. These are selected examples, not a full annotation-quality score.

For preview 54, a broad candidate caries outline spans several teeth while the selected
Kaggle reference has four boxes. For preview 60, one broad calculus box includes the
mirror and several teeth while the selected Lesi reference has six boxes. For previews
58 and 62, the ulcer locations look broadly similar. Preview 56 shows a broad gingival
region in both. The source outlines can also be polygons, so converting each to a box
loses shape information.

The local registry already groups many source copies. Its 6,444 Oral Diseases 2 entries
occupy 4,014 candidate family IDs in the current registry. A previous focused calculus
audit found 81 candidate lineages among 164 exported entries. These are estimates from
different matching procedures and do not establish patient independence.

## Alternatives outside Roboflow

| Source | Fit | Limitation and action |
| --- | --- | --- |
| [AIRC-LABDEN](https://pmc.ncbi.nlm.nih.gov/articles/PMC13224366/) | Plaque in 10,450 reported images from 148 orthodontic patients. Dentists verified plaque-present or plaque-absent boxes around four predefined regions per tooth. | Includes paired stained views and augmented versions. These boxes describe tooth regions, not plaque contours. Consider a separate region-level task or carefully marked auxiliary supervision. Keep all views and variants for each patient together. [Part 1](https://datasetcatalog.nlm.nih.gov/dataset?q=0003012288) and [part 2](https://datasetcatalog.nlm.nih.gov/dataset?q=0000142285) list CC BY 4.0. |
| [AlphaDent](https://zenodo.org/records/16582489) | 1,320 DSLR photos from 295 patients, with caries and other hard-tissue masks. Six caries categories describe anatomical locations. | More caries is a lower priority. The 135-image test labels are withheld. The [Hugging Face card](https://huggingface.co/datasets/ZFTurbo/AlphaDent) says Apache 2.0 while Zenodo states copyright AlphaChip. Confirm data terms before use. |
| [MouthCare](https://huggingface.co/datasets/MouthCare/intraoral-sample) | Provider reports 18,000 annotated images with tartar, cavity and gingivitis polygons. | The gated 480-image sample is evaluation-only. Training, publication and redistribution require a separate license. Contact the provider before considering training. |
| [Eskişehir study](https://avesis.ogu.edu.tr/yayin/998c0ccc-c289-4f58-9205-c90d7a415247/intraoral-goruntulerde-derin-ogrenme-tabanli-cok-sinifli-dental-bulgularin-segmentasyonu) | Researchers report 4,332 photos with segmentation of calculus, plaque, external discoloration, edentulous areas and other findings. | Promising author contact for difficult classes. Only the study abstract was located. No downloadable dataset or reuse terms were verified. |
| [IOP-Compass](https://ditto.ing.unimore.it/iop-compass/) | 5,000 photos from 1,000 patients with tooth-instance masks and tooth numbers. | Anatomy support for visible gaps and tooth localization. No missing-tooth or disease labels were established. Access requires an account. |

## Recommendation

Keep HI BOGI and Lesi for caries, Lesi and ODS for calculus, GingivitisSeg and Lesi
for gingivitis, and the existing ulcer masks. Assess AIRC-LABDEN for plaque-region
supervision. Seek independently collected, explicitly annotated discoloration and
missing-tooth photos, including the Eskişehir study if rights and access can be obtained.

| Finding | Proposed source decision |
| --- | --- |
| Caries | Keep HI BOGI and Lesi. AlphaDent is an optional additional source after rights and overlap checks. |
| Calculus | Keep Lesi and ODS. Compare deposit boundaries before accepting any broader tooth boxes. |
| Hypodontia / missing tooth | Keep current spatial labels provisionally. IOP-Compass could support anatomy, while the Eskişehir study reports edentulous areas. Neither supplies verified replacement gap labels here. |
| Mouth ulcer | Keep OralTriD and Autooral under their respective terms. The sampled Oral Health Issues ulcer outlines largely repeat existing locations. |
| Tooth discoloration | Keep current labels provisionally. Seek independent whole-tooth labels and compare them with stain patches. The Eskişehir study is a lead. |
| Gingivitis | Keep GingivitisSeg and Lesi. Compare connected gum regions with any tooth-level labels. |
| Plaque | Keep ODS. Evaluate AIRC-LABDEN as a separate tooth-region task before deciding whether its labels can supplement plaque contours. |

For every new export, compare original image families against the registry, distinguish
augmentations from new photos, and compare class geometry on matched photos. Replace
only demonstrably incompatible labels when the alternative covers the intended instances.
Retain source provenance and rebuild a versioned split only after the audit.
