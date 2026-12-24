# Dental V1 freeze and V2 official dataset

See the [V2 source-selection decision](DENTAL_V2_SOURCE_DECISION.md) for the
current policy and the
[earlier reconstruction audit](DENTAL_V2_RECONSTRUCTION.md) for source evidence.

The [V1 lock](dental_canonical_v1.lock.json) identifies the frozen
10,997-photo export in `data/detection/dental_canonical/`. Its manifest hash is
`b897a7b5e246d9c770d73f909e5314493a9a6df2abde52fac5f256878c096cb4`.
The verified snapshot is `data/detection/history/dental_canonical_b897a7b5e246d9c7.zip`.
It contains the export metadata, lock and locally materialized images. Another
6,534 images are referenced in `data/detection/v3_source/images/`. Keep that
directory with the snapshot to retain the full dataset. V1 remains unchanged.

V2 is now the official export at `data/detection/dental_canonical_v2/`, locked
by `docs/data/dental_canonical_v2.lock.json`. It contains 3,604 images split
2,895/354/355 and 317 all-zero normal controls. The seven output names remain
for interface compatibility, but plaque has zero positive families and is
not supported for training or evaluation. Use the partial-label trainer for
V2. The [realized family chart](../../ml/runs/detection/v2_reconstruction_audit/official_v2_class_families.png)
and [source/class counts](../../ml/runs/detection/v2_reconstruction_audit/official_v2_source_class_counts.csv)
come from the locked manifest. The candidate inventory analysis below is
historical evidence, not the official V2 population.

## Audit results

The candidate pool contains 11,817 images. Matching grouped them into 2,709
strong photo groups, with 9,108 extra variants inside the pool. Of these groups,
961 link to v1 and 1,748 have no verified v1 link. The latter may still contain
missed matches. There are 946 extra byte-identical images within the pool.

| Source | Images | Direct v1 matches | Groups without a verified v1 link |
| --- | ---: | ---: | ---: |
| Sonata | 1,645 | 507 | 602 |
| BMC | 3,365 | 1,038 | 49 |
| OralScan | 6,807 | 1,860 | 1,199 |

The source group counts overlap. The 3,405 direct matches expand to 8,570
candidate images linked to v1 through the photo graph. Group counts and direct
matches answer different questions.

The new graph also connects 38 v1 images in 11 strong groups spanning v1
splits. Seven groups span train and validation, three span train and test, and
one spans test and validation. The v1 lock remains unchanged. These links were
visually checked on a contact sheet and should be kept together in a future v2
split. The broader related-photo graph flags 14 groups across v1 splits.

The plots and full counts are in `data/detection/v2_working/`. The class balance
plot shows raw source positives. The potential additions plot counts each strong
unlinked group once per mapped class. OralScan's combined
calculus/plaque labels cannot be split into separate classes. BMC labels use the
provisional mapping described below.

## Family balance without v1 overlap

`family_balance.png` compares the frozen v1 photo families with v2 candidates
that have no known v1 link. The audit found 1,748 groups without a strong v1
link. Of those, 111 have a broader related-photo link to v1, leaving 1,637 for
this comparison. Matching can miss related photos. No v2 split is created.

`family_source_balance.png` breaks down those 1,637 families by source.
Sources overlap, so their counts do not sum to the total. The separate
calculus and plaque counts require explicit labels. The combined row counts
either label or a combined source label once per family. Missing labels are unknown.
The 42 BMC families without a known v1 link contribute 18 caries, 14 calculus
and 28 gingivitis positives under the provisional mapping. Classes can overlap.

## BMC mask interpretation

The masks contain background 0 and four nonzero pixel values. The paper names
three conditions but does not publish a numeric legend. Matching source photos
to the annotated examples in Figure 1 supports 1 = gingivitis, 2 = calculus and
4 = caries. Code 3 is provisionally mapped to caries because its masks overlap
v1 caries boxes and occur in caries-named files. Its distinction from 4 is
unconfirmed. Both original codes are kept on each derived box.

`mask_code_evidence.json` records the figure check and the spatial overlap
measurements. V1 boxes may be broad or incomplete, and the averages condition
on the v1 class having a box. The mapping is an inference, especially for 3.
The inventory and charts use it for candidate counts. It has not been verified
as a training label. No v2 split or training export has been made.

Regenerate the comparison and `family_balance.json` without rerunning photo
matching from the repository root.

```powershell
$env:PYTHONPATH = "$PWD\ml\src;$PWD\scripts"
ml\.venv\Scripts\python.exe -B scripts\dental\plot_dental_canonical.py --family-candidates data\detection\v2_working
```

## Sources

- [Sonata](https://huggingface.co/datasets/Kellection/sonata-dental-dataset/tree/95a4034a2afce4e7af5e73eb18728203eaef17ff)
  uses the detection images and LabelMe annotations in
  `data/external/research_candidates/sonata_detection_95a4034/`. Its dataset
  card lists CC BY-NC 4.0. It contains caries, calculus, mouth ulcer and
  discoloration labels.
- [OralScan](https://universe.roboflow.com/oralscan/oralscan) uses the v4
  YOLO export at `data/external/research_candidates/OralScan.v4.yolov8.zip`.
  The downloaded ZIP has SHA-256
  `88af273e0b6de247371853b719f4c2570860e4c2d55837ca4d21df07787a503d`.
  `Calculus-Plaque` stays combined. It cannot be counted as separate calculus
  and plaque positives. Fibroma, lesion and leukoplakia stay source-only.
- [BMC Oral Health](https://doi.org/10.1186/s12903-024-05072-1) supplies images
  and masks from the [shared folder](https://drive.google.com/drive/folders/1QT4sDUjQybDT4Sbqy4PAH9wO2DRRx7hx)
  in `data/external/research_candidates/oral_mamba_2024/`. Ten repeated
  filenames with identical bytes are counted once. The numeric legend remains
  unconfirmed. See the provisional mapping above. Verify reuse rights before use.

## Reproduce

From the repository root with the ML environment installed and the source
files in place, run the following into a new output directory.

```powershell
$env:PYTHONPATH = "$PWD\ml\src;$PWD\scripts"
$env:OPENBLAS_NUM_THREADS = "1"
ml\.venv\Scripts\python.exe -B scripts\dental\audit_v2_candidates.py --output data\detection\v2_audit_recheck
```

The default output is `data/detection/v2_working/`. It contains the candidate
manifest, matching links, summary and plots. Each record includes source label
names, image and annotation hashes, photo and split group IDs, and any linked
v1 IDs and splits. Source labels can overlap within an image.

The audit reuses the existing exact, dHash/SIFT and ORB matching code. V1
retrieval checks up to eight dHash candidates. Candidate-to-candidate retrieval
checks the top 12 ORB candidates per orientation. Strong ORB links require
correlation of at least 0.95, 35 inliers and an inlier fraction of at least
0.50. Other verified ORB links are kept for split grouping. Existing v1 split
groups are retained. Retrieval can miss copies and related photos, and these
groups do not establish patient independence. No new split is assigned.

For a shorter rerun, `--prepare-cache <path>` audits Sonata and BMC first.
`--precheck <path>` reuses that result after checking the v1 manifest and the
candidate image and annotation hashes. Rebuild the cache if matching code or
dependencies change. The full command above does not use a cache.
