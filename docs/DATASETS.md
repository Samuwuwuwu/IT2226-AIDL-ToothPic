# Dataset register

## Current protocol

The [canonical dental pipeline](data/DENTAL_CANONICAL.md) builds a source-only,
quality-screened dataset with a new family-aware split. The
[registry](data/DENTAL_REGISTRY.md) preserves source labels, geometry and
provenance. The [detection guide](DETECTION_TRAINING.md) covers training and
evaluation. Patient independence remains unverified.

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
| [Dental Dataset](https://universe.roboflow.com/dental-dataset-6wcff/dental-dataset-wq8vm/dataset/1) | Boxes and polygons. Missing tooth maps to hypodontia. | Combined caries/decay and calculus/stain labels remain separate. |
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
[teacher pipeline](ml/SCHOOL_TEACHER_PIPELINE.md) produces optional pseudo-labels.
The original six-class CNN has its own coursework splits.

[IOP-Compass](https://ditto.ing.unimore.it/iop-compass/) is a planned tooth
instance source with FDI masks. Access and licensing must be checked before
integration.

## Historical media quality and split experiments

The views and commands below describe earlier experiments and their original
populations. Use the canonical pipeline above for new dataset builds.

The [candidate merge and quality sweep](../ml/results/dental_candidate_merge_v1/report.md)
adds selected source annotations to a separate experimental view. It contains
7,529 records in 7,083 probable photo groups. The official split stays unchanged.
The report compares class balance, visual quality bands and proposed thresholds.
The candidate merge retained quality-flagged records.

The separate [color-screened view](../ml/results/dental_augmentation_filter_v1/report.md)
excludes 93 extreme-color records while preserving source files and existing
photo groups. RGB clipping and an isolation forest support the screen. Its
thresholds were developed with subjective visual checks. The official split
remains unchanged and training stays paused.

The [dataset health audit](../ml/results/dental_dataset_health_v1/report.md)
examines padding, image quality and box consistency. The
[padding reduction experiment](../ml/results/dental_padding_reduction_v1/report.md)
compares strict filtering with keeping padded records that lack a verified
clean sibling. Both are separate experimental views. Neither changes source
images or replaces the official split.

The [combined quality dashboard](../ml/results/dental_quality_dashboard_v2/index.html)
brings color, padding, sharpness, exposure, box and partial Qwen flags together
on the same 7,529-image candidate population. The [overview](../ml/results/dental_quality_dashboard_v2/overview.png)
compares class balance across the alternative views. Flags overlap and do not
establish that an image is unusable. The [run manifest](../ml/results/dental_quality_dashboard_v2/run.json)
records input and output hashes, and the [history](../ml/results/dental_quality_history.jsonl)
tracks successive dashboard runs. Qwen coverage is partial. The dashboard
includes threshold sweeps, source counts, pixel distributions and
[discoloration leads](../ml/results/dental_discoloration_candidates.json).
Roboflow version exports can include stretched images even when the version
reports no augmentation. The new leads remain outside the dataset until their
annotations and overlap are checked.

Rebuild from the repository root with the local audited views present. Choose a
fresh output name to preserve earlier runs.

~~~powershell
ml/.venv/Scripts/python.exe scripts/build_dental_quality_dashboard.py --output ml/results/dental_quality_dashboard_v3
~~~

The [independent copy audit](data/DENTAL_FAMILY_SPLITS.md#cross-split-copies-found)
found many transformed copies crossing the current splits. Training remains
paused pending a replacement split. Source exports also contain stretched,
overlaid and nonclinical images. Preserve original files and provenance while
screening their suitability for each class.

The local pixel-quality audit measures exposure, saturation, sharpness,
brightness variation, entropy, 8px grid edges and image size. It also retains
existing candidate photo-family links. These signals support visual triage.
Their cutoffs have no validated rejection meaning and do not identify oral
anatomy. The audit leaves images, annotations and splits unchanged.

From the repository root in PowerShell

```powershell
$env:PYTHONPATH = "ml/src"
ml/.venv/Scripts/python.exe scripts/audit_dental_pixel_quality.py --workers 4
```

Open `data/audits/dental_pixel_quality_v1/index.html` for distributions,
threshold sweeps and contact sheets. The audit measures distinct accessible
image hashes from the registry, including school originals. Its coverage file
records unavailable source copies. Use a new `--output` directory for a
fresh run, or `--render-only` to rebuild charts from saved measurements.
The [aggregate results](../ml/results/dental_pixel_quality_v1/summary.json)
include [cutoff sweeps](../ml/results/dental_pixel_quality_v1/threshold_sweeps.png),
[distributions](../ml/results/dental_pixel_quality_v1/distributions.png) and
[source flags](../ml/results/dental_pixel_quality_v1/flags_by_source.png).
Rotated image borders can trigger exposure flags. Review sheets remain local.

The [visual triage chart](../ml/results/detection_media_audit_v1/visual_triage.png)
summarizes 12 deterministic train/validation samples per primary source. Flags
are subjective thumbnail observations and can overlap. A photo without visible
teeth may still be useful for an oral soft-tissue finding. The
[local gallery](../ml/runs/detection/media_audit_v1/index.html) contains the
source sheets and examples showing all predicted boxes. No images were removed.

```powershell
ml/.venv/Scripts/python.exe scripts/audit_detection_media.py --predictions ml/runs/detection/localization_audit_v1/predictions.jsonl --output ml/runs/detection/media_recheck --per-source 12 --seed 42
ml/.venv/Scripts/python.exe scripts/plot_detection_media_triage.py --triage ml/results/detection_media_audit_v1/visual_triage.json --output ml/runs/detection/media_recheck/triage.png --summary ml/runs/detection/media_recheck/triage.json
```

## Historical classification ablations

The Caries-Spectra addition was removed after a framing mismatch. In the
HI BOGI addition, Run 7 reached 94.50% accuracy and 89.01% macro-F1 on the
internal test, versus Run 5 at 95.55% and 92.15%. On 20 HI BOGI images, Run 7
scored 100% and Run 5 45%. Run 5 remained the baseline because single-class
additions can introduce source shortcuts. These small external results do
not establish clinical generalization. See the
[classification notebook](../ml/notebooks/01_Htet%20Aung_Custom%20CNN.ipynb).
