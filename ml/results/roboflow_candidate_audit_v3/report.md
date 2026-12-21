# Roboflow candidate audit

Seven pinned exports were downloaded and compared with the existing registry.
The active split, source files and training were left unchanged. The numbers
below are exploratory. A matched box does not establish clinical correctness.

## Findings

The 14,723 exported image entries formed 5,470 heuristic photo groups across
the candidates. Of these, 2,465 linked to the registry. An unlinked group may
still be a transformed copy that retrieval missed. Some groups have no usable
mapped labels.

The active split contains 11,897 image records and 7,264 detected photo
families. The newer matching pass found 575 families represented in two or
more active splits. These are candidate photo matches, not patient IDs.
The split needs regrouping before training resumes. The audit consulted all
active partitions for overlap, so a future final evaluation should use a new
held-out split formed after source selection.

![Registry overlap](registry_overlap.png)

## Candidate decisions

The linked column counts exported image entries with a strong match anywhere
in the registry, including inactive records. The visual samples were selected
across classes and match status. They do not estimate the frequency of bad
images. The source names link to the exported versions.

| Source | Images / linked | Assessment |
| --- | --- | --- |
| [Missing Tooth v6](https://universe.roboflow.com/tooth-problem/missing-tooth-hod1j/dataset/6) | 1,153 / 399 | Shortlist for hypodontia. Gap boxes are useful candidates, but samples include rotated, oversaturated and cropped copies. |
| [Teeth Calculus v2](https://universe.roboflow.com/comsats-uuniversity-wah-campus/teeth-calculus/dataset/2) | 1,552 / 1,402 | Shortlist selective calculus boxes. Many photos are reused or augmented, and stain versus calculus remains uncertain. Prefer original versions when obtainable. |
| [Oral Diseases v3](https://universe.roboflow.com/oraldisease/oral-diseases/dataset/3) | 1,777 / 1,583 | Shortlist selected ulcer and gingivitis annotations. Samples mix small lesions with broad gum regions and include watermarks. |
| [Seer Tooth Discoloration v20](https://universe.roboflow.com/seer-jtb9k/tooth-discoloration/dataset/20) | 160 / 147 | Selective tooth-level discoloration and gingivitis evidence. Most photos already link to the registry. The export also contains caries labels. |
| [Sultan Tooth discoloration v1](https://universe.roboflow.com/sultannadaf/tooth-discoloration-hinrq/dataset/1) | 1,000 / 844 | Avoid wholesale use. Samples often box a whole mouth and show stretching or text. Median discoloration box area is 22.6% of the image. |
| [Oral Detector v3](https://universe.roboflow.com/clients-mpvn2/oral-detector/dataset/3) | 4,131 / 3,164 | Consider selected ulcer or plaque evidence only. This version includes flips, rotations and color changes, and many boxes span multiple teeth. |
| [YOLOv5 Obj ddt v12](https://universe.roboflow.com/yolo-dental/yolov5-obj-ddt/dataset/12) | 4,950 / 2,311 | Hold back. The apparent caries gain is large, but 39,846 of 47,159 annotations have unmapped names such as `Tooth`, numbers, `Cavity` and `Crack`. Samples show fragmented boxes and transformed images. |

The exports list CC BY 4.0 except Sultan, which lists Public Domain. Confirm
upstream rights and attribution before reuse. An export without new
augmentation can still contain transformed original uploads.

![Box sizes by source](annotation_scale.png)

## Possible replacements

These are partial, class-specific comparisons. No entire source has enough
demonstrated coverage for a wholesale swap. Preserve other findings on the
same image. The count requires all active representatives in a photo family
to have matching candidate boxes at IoU 0.5 or higher. Agreement alone cannot
decide which source is more accurate.

| Candidate | Existing source and class | Fully matched / existing families |
| --- | --- | --- |
| Oral Diseases | Kaggle, mouth ulcer | 66 / 144 |
| Teeth Calculus | Oral Diseases 2, calculus | 51 / 182 |
| Oral Detector | Kaggle, mouth ulcer | 58 / 144 |
| Missing Tooth | Hypodontia, hypodontia | 12 / 69 |
| Seer | Focused discoloration, discoloration | 8 / 116 |
| Sultan | Dental Dataset, discoloration | 6 / 285 |

Candidate coverage can overlap. The [full coverage data](family_summary.json)
also records looser location matches and partial box matches.

![Replacement coverage](replacement_coverage.png)

## Class balance

Counts are one class per detected photo family in the active split. A family
can count in several classes. The shortlist simulates Missing Tooth, Teeth
Calculus, Oral Diseases and Seer. The all-export scenario also includes the
three less suitable exports. Neither scenario has passed quality screening.
New classes on already linked families can contribute to the gains. Linked
inactive families and ambiguous active links are withheld. Gains depend on
the matcher and are upper-bound candidates for review.

| Class | Current | Shortlist | All exports |
| --- | ---: | ---: | ---: |
| Caries | 3,193 | 3,236 | 4,136 |
| Calculus | 951 | 1,016 | 1,016 |
| Hypodontia / missing tooth | 626 | 862 | 862 |
| Mouth ulcer | 875 | 876 | 933 |
| Tooth discoloration | 591 | 638 | 734 |
| Gingivitis | 1,325 | 1,473 | 1,474 |
| Plaque | 670 | 670 | 680 |

![Shortlist balance](shortlist_balance.png)

![All-export balance](family_balance_before_after.png)

## Evidence and reproduction

The [local contact sheets](../../../data/audits/roboflow_candidate_final_v3/index.html)
show candidate boxes and matched photos in their original orientations.
The local exports remain zipped under `data/external/roboflow/candidate_audit_v2/archives`.
The exports use YOLO boxes, YOLO polygons or COCO segmentation bounds.
Polygon bounds are computed separately for each annotation. Original labels
and polygons remain in the archives. The first matching pass skipped polygon
geometry when computing agreement. Finalization reparsed polygons and
recomputed agreement using the saved image transforms. Photo retrieval was
independent of label geometry.

[Source inventory](source_inventory.json), [family summary](family_summary.json),
[shortlist](shortlist_summary.json), [box statistics](annotation_scale.json) and
[run provenance](reproducibility.json) contain the detailed counts and hashes.
The original registry feature cache is required. Strong links use SHA-256 or
ORB homography verification with correlation at least 0.95, 35 inliers and
inlier fraction at least 0.5. Retrieval is limited and transitive groups can
contain mistakes. The raw query checkpoints are retained locally.

To reproduce in PowerShell from the repository root, use fresh output paths.
The full scan is CPU intensive. The commands below run one range.

```powershell
$env:PYTHONPATH = "ml/src"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
ml/.venv/Scripts/python.exe scripts/audit_roboflow_candidates.py --workers 4 --start 0 --stop 14723 --output data/audits/roboflow_repro_queries
ml/.venv/Scripts/python.exe scripts/finalize_roboflow_candidate_shards.py --part data/audits/roboflow_repro_queries 0 14723 --output data/audits/roboflow_repro_final --results ml/results/roboflow_repro
ml/.venv/Scripts/python.exe scripts/summarize_roboflow_candidate_families.py --matches data/audits/roboflow_repro_final/matches.jsonl --output ml/results/roboflow_repro
ml/.venv/Scripts/python.exe scripts/summarize_roboflow_candidate_families.py --matches data/audits/roboflow_repro_final/matches.jsonl --output ml/results/roboflow_repro --include-sources missing_tooth teeth_calculus oral_diseases seer
ml/.venv/Scripts/python.exe scripts/plot_roboflow_annotation_geometry.py --output ml/results/roboflow_repro
```

The retained exports occupy 500.8 MiB. Audit outputs and checkpoints occupy
about 25 MiB. Archive payload was about 525 MB. Browser overhead was not measured.
No extracted image copies were retained.

The next step is to screen candidate families for image quality, check
class-specific box consistency and rebuild a grouped split. Keep only selected
spatial annotations from duplicate photos and retain provenance. Training
remains paused.
