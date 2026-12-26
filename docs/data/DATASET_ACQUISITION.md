# Getting the dental data

This guide explains where the data came from, what can be downloaded again,
and what the current checks can prove. Dataset files, dental photographs,
labels and checkpoints stay on the developer's machine; they are not in Git.

## Terms used here

- A **photo family** is a group of files that appear to come from the same
  underlying photograph. It is used to avoid putting known copies in different
  data splits. It does not mean the files show the same patient.
- **Source-native labels** are the boxes, polygons or masks supplied with a
  dataset before ToothPic converts or filters them.
- A **locked export** is a built dataset whose file lists and hashes are
  checked against a small JSON record before training or evaluation.

## Current dataset

ToothPic V2.1 is the current teacher-free detection dataset. It contains 3,589
images: 2,880 for training, 354 for validation and 355 for the final test.
Its six supported classes are caries, calculus, hypodontia, mouth ulcer, tooth
discoloration and gingivitis. Plaque is not included because this export has
no positive plaque examples. V2.1 removes all school-teacher boxes; it is not
the same dataset as V2 or the earlier six-class image classifier.

The export is built from the V2 source graph and then removes teacher boxes.
That source graph includes Sonata, GingivitisSeg, Oral Diseases 2, AutoOral,
LESI, Dental Dataset, OralTriD, Dental Data LnA v6 and a small Hypodontia
source. The counts below are annotation records in the V2.1 manifest, not
unique photographs or families. One image can have multiple boxes and an
image can have annotations from more than one source.

| Source name in the manifest | Annotation records | Source and access |
| --- | ---: | --- |
| `sonata` | 3,812 | [Sonata Dental Dataset on Hugging Face](https://huggingface.co/datasets/Kellection/sonata-dental-dataset). The local V2 working manifest identifies 1,645 image and LabelMe JSON pairs. The dataset card states CC BY-NC 4.0; this bars commercial use. |
| `gingivitisseg` | 2,236 | [GingivitisSeg on Zenodo](https://zenodo.org/records/21098897). Masks are positive-only. Check the record's terms and the rights of images from any secondary source before reuse. |
| `oral_diseases_2` | 2,001 | [Oral Diseases 2 on Roboflow Universe](https://universe.roboflow.com/14thlab/oral-diseases-2-2atky). The project page declares CC BY 4.0. Downloading an export may require a Roboflow account. |
| `autooral` | 1,507 | [Autooral project and dataset](https://github.com/wurenkai/HF-UNet-and-Autooral-dataset). The repository is the source route; confirm dataset-specific terms before redistribution or a new use. |
| `lesi` | 1,310 | [Lesi Intraoral, version 2](https://universe.roboflow.com/oelya-s/lesi_intraoral/dataset/2). Export access is through Roboflow. The source splits and photos overlap other sources, so ToothPic uses its own split. |
| `dental_dataset` | 617 | [Dental Dataset on Roboflow Universe](https://universe.roboflow.com/dental-dataset-6wcff/dental-dataset-wq8vm/dataset/1). Original class names and mappings are retained in the ToothPic manifest. |
| `oraltrid` | 349 | [OralTriD on Zenodo](https://zenodo.org/records/15702341). The record declares CC BY 4.0. Polygon annotations are converted for detection. |
| `lna_v6` | 82 | [Dental Data LnA, version 6](https://universe.roboflow.com/meetridentalodmv1/dental-data-lna/dataset/6). The project declares MIT. Its export contains augmented or resized files; V2.1's split policy excludes known transformed photos from validation and test. |
| `hypodontia` | 16 | [Hypodontia on Roboflow Universe](https://universe.roboflow.com/hypodontia/hypodontia-wb6lf/dataset/1). The project was marked private in the inspected export; access and reuse rights must be confirmed. |

These are the sources actually present in the V2.1 manifest. Other investigated
sources are not silently part of this export:

- [OralScan](https://universe.roboflow.com/prithviq/oralscan-0cjuv/dataset/1)
  was inspected as a candidate, but is not selected in V2.1.
- The [BMC Oral Health study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11515110/)
  describes a dataset of endoscopy photographs and masks. The paper's data
  statement requests access from the authors; the paper's license does not by
  itself grant a license to the photographs. A local research candidate folder
  exists, but BMC is not in the V2.1 manifest.
- [MIO](https://zenodo.org/records/22047269) supplies image-level categories,
  not detection boxes. It is not an annotation source in V2.1.
- School photos are supplied through the course project archive. The archive
  has no source bounding boxes. V2 included selected teacher-generated boxes;
  V2.1 deliberately removes every one of those boxes.

The source counts and decisions are described in more detail in the
[dataset register](../DATASETS.md), the [V2 source decision](DENTAL_V2_SOURCE_DECISION.md)
and the [V2.1 dataset guide](DENTAL_CANONICAL_V2_1.md).

## Rebuild and verify

The source archives are not committed. Obtain each required archive from its
official source page and place it in the location named by the existing build
configuration or manifest. Do not rename or edit source files after recording
their checksums. Some sources require a Roboflow account; some may have
academic-only or unclear reuse terms. Do not bypass access controls or upload
restricted dental images to Git.

The checked-in scripts can rebuild the V2 source export and then derive V2.1.
They do not provide a universal one-command downloader because several inputs
are authenticated, course-provided, or have unresolved redistribution terms.
From the repository root, with the ML environment installed:

```powershell
$env:PYTHONPATH = "$PWD\ml\src"
ml\.venv\Scripts\python.exe -B scripts\build_dental_dataset.py --v2
ml\.venv\Scripts\python.exe -B scripts\dental\build_dental_v2_1.py
ml\.venv\Scripts\python.exe -B scripts\dental\build_dental_v2_1.py --verify
```

The builder refuses to replace an existing export. Keep a copy of its output
and lock before any deliberate rebuild. A successful V2.1 verification checks
the materialized files against `data/detection/dental_canonical_v2_1/dataset_lock.json`.
It proves that the current export matches that lock; by itself it does not
prove that all original downloads can be recovered.

To check whether the source files recorded by the export are still available
and unchanged:

```powershell
ml\.venv\Scripts\python.exe -B scripts\dental\verify_dental_source_inputs.py `
  --export data\detection\dental_canonical_v2_1\export.json
```

Exit code 0 means the listed inputs and Sonata pairs match. Exit code 2 means
at least one is missing or changed; the command prints the exact path and
expected and actual SHA-256 values. The checker rejects paths outside the
repository. It does not download inputs or alter the dataset.

## Current reproducibility status

The latest local check found 30 of 31 individually hashed inputs unchanged,
zero missing, and one hash mismatch:

| Input | Recorded SHA-256 | Current SHA-256 |
| --- | --- | --- |
| `ml/results/detection_media_audit_v1/visual_triage.json` | `8c4ca32fd8a1c941aad0e78e97d942c57b1d2820c6cfd16119768bb9970396e4` | `6d3a49286f028d1f8cb2d73e4906cd0000dfd02d875d4138a3116384a4c6c20c` |

The 1,645 Sonata image and label pairs listed in the V2 working manifest are
present and match their recorded hashes. The full input check still exits 2
because of the `visual_triage.json` mismatch. Do not change the expected hash
or call the rebuild exact until the earlier file version is recovered or the
effect of the changed triage file is traced through a clean rebuild. The
current export itself passes its V2.1 lock check.

Some provenance still refers to the original developer's absolute path, and
not every source has a verified direct archive URL, machine-readable license
or public redistribution right. A new teammate can use a supplied copy of the
local dataset and verify its lock, but independent reconstruction from only
this Git checkout is not yet fully demonstrated.

## What belongs in Git

Track scripts, dataset policies, source URLs, small manifests, hashes and
sanitized metric summaries. Keep photos, raw archives, generated images,
full prediction dumps and model weights local unless the group has confirmed
permission and a deliberate storage plan. The V2, V2.1 and V1 manifests and
locks must remain separate; rebuilding one does not replace the others.
