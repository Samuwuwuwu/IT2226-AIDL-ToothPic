# Dental photo splits

## Current disagreement-filtered view

The default detector view `v3_family_agreement` keeps the frozen v3 split
assignments and excludes whole photo families with cross-source class or box
extent disagreements. It has 9,532 training, 1,185 validation and 1,180 test
families. The filter removed 449, 63 and 68 families respectively. Original
images and annotations remain in the registry. No families were reassigned.

The [split summary](../../ml/results/detection_agreement_v1/split_summary.json)
and [hash record](../../ml/results/detection_agreement_v1/split_run.json) record
the result. Exclusion reasons can overlap. The filter uses geometric signals,
so it can remove valid coexisting findings and miss other errors. The filtered
test population differs from the parent test population. Patient separation
remains unverified. See [detection training](../DETECTION_TRAINING.md) for the
filter rules and rebuild commands.

## Frozen v3 parent protocol

The pooled `dental_family_v3` split uses seed 42 and 80/10/10 across known
photo families. It contains 9,981 training, 1,248 validation and 1,248 test
source-positive families. Original source assignments are preserved as
provenance. They do not determine the pooled split.

![Pooled and source-holdout split comparison](../figures/dental_split_comparison.png)

[Vector chart](../figures/dental_split_comparison.svg)

| Finding | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Caries | 3,735 | 463 | 469 |
| Calculus | 1,087 | 136 | 136 |
| Hypodontia / missing tooth | 1,496 | 184 | 188 |
| Mouth ulcer | 1,921 | 237 | 238 |
| Tooth discoloration | 1,575 | 197 | 197 |
| Gingivitis | 1,364 | 171 | 170 |
| Plaque | 543 | 68 | 68 |

Finding counts overlap. The full training pool is the initial baseline. School
pseudo-labels remain separate and optional. The 8,744 families without active
source boxes are not treated as negative examples.

Known photo copies stay together. Patient identities are unavailable, so
different photos of one patient can cross splits. Of 2,287 active families
with a source-test copy, 1,818 moved to pooled training. Original source tests
and historical v2 holdouts are no longer independent for a v3 model.

The [export audit](../../ml/results/detection_export_v3.json) verifies counts,
hashes and split IDs. The [v3 summary](../../ml/results/dental_family_v3/summary.json)
records source movement and sampling comparisons. Reduced source caps and
class-tempered samples improve some count ratios while removing examples.
Compare them only if validation suggests a problem.

## Historical protocols

V1 and v2 remain reproducible. V2 protected supplied source holdouts and
contained 6,156 training, 3,280 validation and 3,041 test source-positive
families. Its training set contained 2,240 caries families. The
[v2 summary](../../ml/results/dental_family_v2/summary.json) records source and
class sampling comparisons. Use the filtered v3 view for current experiments.

## Reproduce

```powershell
$env:PYTHONPATH = "ml/src"
ml/.venv/Scripts/python.exe scripts/build_dental_pooled_splits.py --verify --verify-images
ml/.venv/Scripts/python.exe scripts/build_dental_pooled_splits.py --output data/splits/dental_family_rebuild_v3
ml/.venv/Scripts/python.exe scripts/build_dental_splits.py --verify --verify-images
```

The frozen `run.json` records the registry, builder and output hashes.
Choose a new output for a rebuild. See [detection training](../DETECTION_TRAINING.md)
for export and evaluation.
