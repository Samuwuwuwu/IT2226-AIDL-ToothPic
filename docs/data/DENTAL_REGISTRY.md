# Dental annotation registry

## Coverage

The local registry grouped 35,365 source entries into 21,386 candidate photo
families. It linked 2,104 entries by SHA-256, 2,060 by alignment and 9,815 by
homography. These are estimated photo families, not patient identities.

![Selected annotation families by finding and source](../figures/dental_registry_balance.png)

[Vector chart](../figures/dental_registry_balance.svg)

Counts are families with a selected box for a finding across all original
splits. A family can count for several findings. School pseudo-labels are
fallbacks. The 284 normal school families have image-level labels only.

| Finding | Families |
| --- | ---: |
| Caries | 4,717 |
| Calculus | 1,469 |
| Hypodontia / missing tooth | 1,868 |
| Mouth ulcer | 2,398 |
| Tooth discoloration | 2,002 |
| Gingivitis | 1,705 |
| Plaque | 679 |
| Erythroplakia | 261 |
| Leukoplakia | 580 |
| Lichen planus | 274 |

The last three findings remain in the registry and are excluded from v3
training. Original names and geometry remain available. The historical registry
keeps combined caries/decay and calculus/stain labels separate. The current
[canonical export](DENTAL_CANONICAL.md) maps them to caries and calculus. The canonical hypodontia class
includes missing tooth, which describes the visible gap without establishing
its cause.

## Selection and limits

The builder selects one source's boxes per finding per family, with Kaggle
preferred on overlap. Downloaded spatial labels take priority over school
pseudo-labels. The source order is a heuristic and can omit an instance marked
only by another source. Polygon and mask bounds lose shape detail.

Exact matches are followed by orientation-aware candidates, strict alignment
and SIFT homography. Alignment requires grayscale correlation of 0.985 and
edge correlation of 0.95. Homography requires 30 inliers, 65% support, 12%
feature coverage in each image, 92% mutual coverage and 0.96 grayscale
correlation. Projected boxes must retain 95% of their area. Matches can miss
transformed copies or link similar photos.

Across source memberships, 1,072 families crossed source train and test.
The [canonical pipeline](DENTAL_CANONICAL.md) groups known copies before assignment.
Patient separation remains unverified. The
[aggregate analysis](../../ml/results/dental_registry_v1/analysis.json) records
source overlap and box counts.

The school policy accepted 11,251/20,927 proposals before source precedence.
![School teacher score distributions](../figures/school_teacher_confidence.png)

The [confidence analysis](../../ml/results/dental_registry_v1/school_confidence_analysis.json)
shows accepted and rejected scores. The registry retained 165 school
families as supplementary supervision. Confidence and Qwen status are
uncalibrated.

## Local files and reproduction

The gitignored `data/curated/dental_registry_v1/` contains the manifest,
source membership and transform evidence, source hashes, selected image
archive, original annotation metadata and summary. Original source archives
remain local. The four compacted Roboflow exports can be reconstructed only
by downloading their pinned versions again.

```powershell
ml/.venv/Scripts/python.exe scripts/build_dental_registry.py
ml/.venv/Scripts/python.exe scripts/audit_dental_registry.py --output ml/results/dental_registry_v1/analysis.json
ml/.venv/Scripts/python.exe scripts/audit_school_confidence.py --output ml/results/dental_registry_v1/school_confidence_analysis.json --chart docs/figures/school_teacher_confidence.svg
```

Use a new output for a fresh build. The builder's `--clean-originals` option
verifies replacement data before removing four original exports. Keep
originals if exact archive reproduction is required. Source rights and
annotation limits are in the [dataset register](../DATASETS.md).
