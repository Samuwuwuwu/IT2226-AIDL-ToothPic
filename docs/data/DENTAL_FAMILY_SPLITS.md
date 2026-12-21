# Dental photo splits

## Experimental candidate regrouping

The [candidate merge report](../../ml/results/dental_candidate_merge_v1/report.md)
documents a separate 80/10/10 photo-grouped view. It co-splits recorded geometric
matches and preserves each record's source annotations. Its split is not a
patient-level holdout, and it has been inspected during development. The official
protocol remains unchanged. Training is paused.

## Full-registry photo matching and media screening

The local pipeline searches all retained registry images for transformed copies,
then screens each retained image with Qwen and summarizes the results by detected
family. It preserves the registry and existing splits. The matcher links are
candidates and can miss copies or join unrelated images. The screening results
are quality suggestions, with no automatic deletion or split replacement.

The [worker benchmark](../../ml/results/dental_qwen_worker_benchmark_v1/summary.json)
compared 1, 4 and 6 workers on the same 24 images using a dedicated six-slot
Ollama server. Six workers reached 0.949 images/sec, compared with 0.711 for
four and 0.294 for one. All 24 statuses and issue sets matched the one-worker
outputs. This measures consistency on a small sample, and clinical accuracy
remains unmeasured. The RTX 3060 peaked at about 9.5 GiB used.

From the repository root, run or resume both stages with

```cmd
scripts\run_dental_family_pipeline.bat
```

The launcher uses local port 11436, six Qwen workers, Flash Attention and a
`q8_0` KV cache. Results and resumable checkpoints live under
`data/audits/dental_photo_families_v1/` and
`data/audits/dental_qwen_families_v1/`. At the benchmark rate, screening
21,386 retained images takes about 6.3 hours before retries and overhead.
Different transformed images receive individual judgments.

## Cross-split copies found

An independent local-feature audit found substantial potential leakage in
`v3_family_agreement`. Of 1,185 validation and 1,180 test photos, 506 and 481
respectively had a high-agreement match to a training photo. These are candidate
counts. Visual review confirmed examples of the same photo with rotation,
cropping and stretched borders. The [results](../../ml/results/detection_media_audit_v1/split_leakage_summary.json)
and [source chart](../../ml/results/detection_media_audit_v1/split_leakage.png)
record the scale. Existing validation and test scores may be inflated.
Training remains paused until a new split is built and audited.

The audit indexes ORB features, checks the top 15 candidates per orientation,
and verifies geometry and pixel correlation. The high-agreement rule requires
correlation at least 0.95, 35 inliers and an inlier fraction at least 0.5.
The original matcher used dHash candidates, checked up to six and required
near-full-frame alignment. It missed some transformed copies. The independent
audit can also miss copies and may flag false matches. Patient identity remains
unknown. The [synthetic controls](../../ml/results/detection_media_audit_v1/controls.json)
verified 38/40 rotations and 34/40 crops. The
[candidate pairs](../../ml/results/detection_media_audit_v1/candidate_pairs.json)
and [local visual examples](../../ml/runs/detection/split_leakage_audit_v1/pair_review_1.jpg)
preserve the evidence.

The [source audit](../../ml/results/detection_media_audit_v1/source_transforms.json)
records preprocessing and known same-source transformations. Focused calculus
and focused discoloration explicitly report two versions with random rotation
of -20 to +20 degrees. Dental Dataset and Lesi report stretch resizing. Oral
Diseases 2 reports no augmentation in its export metadata, although many of its
images have transformed matches. Their earlier origin remains unverified.

Reproduce with new output paths. The feature cache uses about 215 MB locally.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
ml/.venv/Scripts/python.exe scripts/audit_dental_split_leakage.py --output ml/runs/detection/leakage_recheck --workers 4
ml/.venv/Scripts/python.exe scripts/audit_dental_split_leakage.py --output ml/runs/detection/leakage_recheck --controls-only 40
ml/.venv/Scripts/python.exe scripts/audit_dental_source_transforms.py --output ml/runs/detection/leakage_recheck/source_transforms.json
ml/.venv/Scripts/python.exe scripts/plot_dental_split_leakage.py --pairs ml/runs/detection/leakage_recheck/pairs.json --output ml/runs/detection/leakage_recheck/leakage.png --summary ml/runs/detection/leakage_recheck/by_source.json
```

Group confirmed copies across all sources before assigning a replacement split.
Keep transformed annotations and provenance, use one representative per photo
family, and check the new split independently. An external patient-separated
holdout remains necessary for a reliable final evaluation.

## Current disagreement-filtered view

The historical detector view `v3_family_agreement` keeps the frozen v3 split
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

Copies identified by the original matcher stay together. The independent audit
above found additional cross-split copies. Patient identities are unavailable, so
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
class sampling comparisons. The filtered v3 view is also affected by the
cross-split copies described above. Rebuild and audit before training.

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
