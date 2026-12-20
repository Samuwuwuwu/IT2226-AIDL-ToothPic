# Dental photo splits and sampling

The official ToothPic detection split is `dental_family_v3`, built from the
[dental registry](DENTAL_REGISTRY.md). The
[pooled builder](../scripts/build_dental_pooled_splits.py) creates v3 at
80/10/10. The [source-holdout builder](../scripts/build_dental_splits.py)
creates v2 with supplied holdouts protected.
Copies of the same photo stay together. The frozen split is verified by the
[detection export audit](../ml/results/detection_export_v3.json).
The split protects known photo groups. Patient identities are unavailable, so
photos of the same patient can still occur in different splits.

![Comparison of source-holdout and pooled photo splits](figures/dental_split_comparison.png)

[Vector chart](figures/dental_split_comparison.svg)

## Official pooled 80/10/10 split

The v3 output is `data/splits/dental_family_v3/`, using seed 42. It divides the 12,477
source-positive photo groups into 9,981 training, 1,248 validation and
1,248 test groups. The builder balances by primary source and finding
combination where possible. All known copies of a photo stay together.
The seven active findings remain unchanged. The 165 school pseudo-labelled
groups remain separate, and 8,744 groups without active source boxes stay
unused.

| Finding | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Caries | 3,735 | 463 | 469 |
| Calculus | 1,087 | 136 | 136 |
| Hypodontia / missing tooth | 1,496 | 184 | 188 |
| Mouth ulcer | 1,921 | 237 | 238 |
| Tooth discoloration | 1,575 | 197 | 197 |
| Gingivitis | 1,364 | 171 | 170 |
| Plaque | 543 | 68 | 68 |

Finding counts overlap when a photo has several labels. The source data's
original splits are recorded on each annotation. Pooled assignment can put
original source-test photos in training. Of 2,287 active groups with a
source-test copy, v3 puts 1,818 in training, 231 in validation and 238 in
test. After training on v3, the original source tests and v2 holdouts can no
longer serve as independent tests for that model. Obtain a separate untouched
evaluation dataset when independent source holdouts are required.

~~~powershell
$env:PYTHONPATH = "ml\src"
ml\.venv\Scripts\python.exe scripts\build_dental_pooled_splits.py --verify --verify-images
ml\.venv\Scripts\python.exe scripts\build_dental_pooled_splits.py --output data\splits\dental_family_rebuild_v3
ml\.venv\Scripts\python.exe scripts\plot_dental_splits.py
~~~

The [v3 aggregate results](../ml/results/dental_family_v3/summary.json)
include class counts, sampling comparisons and source-holdout movement.

## Historical source-holdout experiment

### What v2 contains

The source-holdout output is `data/splits/dental_family_v2/`. The active
targets exclude erythroplakia, leukoplakia and lichen planus. Their original
annotations remain in the registry. A photo group can have
several findings. A box is one annotated region within a photo.

| Finding | Train photos | Validation photos | Test photos |
| --- | ---: | ---: | ---: |
| Caries | 2,240 | 1,266 | 1,161 |
| Calculus | 667 | 287 | 405 |
| Hypodontia / missing tooth | 647 | 536 | 685 |
| Mouth ulcer | 1,049 | 697 | 650 |
| Tooth discoloration | 767 | 590 | 612 |
| Gingivitis | 721 | 410 | 574 |
| Plaque | 544 | 68 | 67 |
| **Distinct photos with source boxes** | **6,156** | **3,280** | **3,041** |

The class rows overlap. The total counts each photo once. There are also
165 training-only school photos with pseudo-labels, stored separately in
`train_pseudo.jsonl`. Another 982 groups contain only removed findings and
7,762 have no selected boxes. They remain in `assignments.jsonl` and are
excluded from the source-positive manifests. Mixed photos keep their active
boxes and record removed boxes as `ignored_regions`. An absent box does not
establish a healthy image.

Across the 12,477 distinct source-positive photos, the actual split is
**49.34% train, 26.29% validation and 24.37% test**.

### How v2 handles copies and source splits

1. The builder uses the registry's photo groups, including exact copies and
   likely resized, flipped or otherwise matched copies. It stops if the same
   file hash occurs in two different groups.
2. If any copy belongs to a supplied test split, the whole group goes to test.
   Otherwise, a supplied validation copy puts the group in validation.
3. The original assignment was made with an 80/10/10 division of the movable
   photos, separately by source and finding combination. The current version
   keeps those assignments after removing the three targets. Tiny groups can
   remain entirely in training.
4. School pseudo-labels stay separate and are never used in the source-only
   validation or test manifests. Photos without selected findings stay recorded.

The 80/10/10 rule applies to the movable pool. Existing source holdouts make
the final split sizes different. Of the 3,041 test photos, 2,287 were assigned
because a source copy was in a supplied test split. The other 754 came from
the deterministic split of training-only or unsplit groups. The validation
set contains 2,509 source-validation groups and 771 additional groups.
For source-specific evaluation, check each box's `source` and `source_split`.
A group may have copies from several sources.

### Is caries overrepresented in v2?

Caries is the most common of the five original spatial findings in training.
It appears in 2,240 of 6,156 source-positive photos, or 36.39%. It has 6,268
of 18,282 selected boxes across the seven findings, or 34.29%. The five original
findings range from 647 hypodontia photos to 2,240 caries photos, a 3.46 to 1
ratio. These counts show imbalance. They cannot establish whether caries
hurts detection accuracy.

HI BOGI contributes 1,133 of the 2,240 caries photos, about 51%. The rest
come from Kaggle (378), ODS (336), Oral Diseases 2 (198) and Lesi (195).
That concentration makes source-specific evaluation important.

### Merged pool or per source?

We compared deterministic samples without replacement from the training split.
Each reduced sample contains 3,868 photos, about 63% of the full training pool.
Validation and test remain unchanged.

| Training selection | Photos | Caries photos | Caries share | Five-finding ratio |
| --- | ---: | ---: | ---: | ---: |
| Full merged pool | 6,156 | 2,240 | 36.39% | 3.46 |
| Random merged sample | 3,868 | 1,413 | 36.53% | 3.52 |
| Equal source cap | 3,868 | 1,225 | 31.67% | 3.09 |
| Source square-root quotas | 3,868 | 1,264 | 32.68% | 3.24 |
| Class-tempered sample | 3,868 | 1,081 | 27.95% | 2.28 |

The source cap allows at most 464 photos per primary source. Square-root
quotas give larger sources more room, with a smaller advantage for size.
The class-tempered sample gives higher selection weight to photos containing
rarer findings. It can reduce the amount of caries seen in an epoch.
All plans count each photo once. When several sources contribute boxes, the
registry's source-priority order determines its primary source for sampling.
The full source and class breakdowns are in the
[aggregate results](../ml/results/dental_family_v2/summary.json).

Start with the full merged training pool and track results by class and source.
It keeps all available source-labelled photos. If caries or a dominant source
hurts other classes on validation, compare the square-root and class-tempered
plans against that baseline. The sampled plans remove some useful photos from
that experiment. Their improved count ratios provide no measured accuracy gain.
Use validation to choose a plan and keep test for the final evaluation.

## Files and verification

In either version, the three `train.jsonl`, `valid.jsonl` and `test.jsonl` files contain source
positive boxes in normalized `[x1, y1, x2, y2]` coordinates, image references,
original labels and source provenance. Images are read from the existing
archives or folders, saving space. The files are candidate annotations and
may omit other findings. Standard detection training can treat missing labels
as background, so a training setup must account for source coverage. The same
limitation affects precision and recall on incompletely annotated holdouts.

`train_merged_ids.txt`, `train_source_cap_ids.txt`,
`train_source_sqrt_ids.txt` and `train_class_tempered_ids.txt` contain the
comparison subsets. `run.json` records the seed, input hash, script hash and
output hashes. The summary contains no private images. The older v1 split
remains available for historical comparison. V3 is the current protocol.
The image reader accepts repeated ZIP member names only when their contents
are identical. This is needed for the repeated metadata entries in two sources.

Run from the repository root in PowerShell.

~~~powershell
$env:PYTHONPATH = "ml\src"
ml\.venv\Scripts\python.exe scripts\build_dental_splits.py --verify --verify-images
ml\.venv\Scripts\python.exe -m unittest discover -s scripts -p "test_dental_splits.py" -v
~~~

To build a new copy, choose a new output directory. Existing outputs are
protected from overwrite.

~~~powershell
ml\.venv\Scripts\python.exe scripts\build_dental_splits.py --output data\splits\dental_family_rebuild --seed 42
~~~

The original six-class CNN data and splits remain unchanged. V1 and v2 are
historical experiments, retained for reproducibility. V3 ignores original
source assignments when splitting and retains them as provenance. See
[detection training](DETECTION_TRAINING.md) for the official training flow.
