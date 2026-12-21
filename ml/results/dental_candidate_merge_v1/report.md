# Candidate merge and mechanical quality sweep

The experimental view contains 7,529 image records grouped into 7,083 probable
photo groups. It retains separate source boxes on linked records. No source
images were deleted, no pseudo-labels were added and no training was run.
The official split is unchanged.

## Balance and provenance

![Before and after by class](grouped_balance.png)

The [comparison](grouped_comparison.json) counts each class once per photo
group. The old view is regrouped using links available for retained images.
Excluded old families have no new links and remain separate in the comparison.
The before and after totals are 6,888 and 7,083 groups. There are 348 new groups
and 153 excluded old families, including 67 with extent disagreements and 86
with unresolved class alignment. These exclusions are view-only. A group can
have several classes.

Hypodontia gains 145 groups after regrouping. Discoloration falls by 85 and
calculus by 55. Caries remains the largest class at 3,083 groups, about 7.4
times the 417 discoloration groups. Additional source labels do not guarantee
better coverage or clinical correctness.

The [selection funnel](selection_funnel.json) explains the small net change.
The 14,723 candidate records formed 5,470 probable groups. Of these, 4,126 had
no selected source or class, 725 linked to active groups, 113 linked only to
inactive groups, 88 linked ambiguously to several registry families and 418 had
no registry link. Further photo grouping left 348 new groups. The merge keeps
one source per class on each representative, so extra boxes for an already
selected class can be omitted. This may lose distinct findings and deserves
separate alignment checks before expanding the merge. The funnel does not count
those observations as new lesions.

The selected candidate annotations include 201 hypodontia groups from
[Missing Tooth](https://universe.roboflow.com/tooth-problem/missing-tooth-hod1j/dataset/6),
36 calculus groups from [Teeth Calculus](https://universe.roboflow.com/comsats-uuniversity-wah-campus/teeth-calculus/dataset/2),
and 31 caries, 69 gingivitis and 4 discoloration groups from
[Oral Diseases](https://universe.roboflow.com/oraldisease/oral-diseases/dataset/3).
[Seer](https://universe.roboflow.com/seer-jtb9k/tooth-discoloration/dataset/20)
contributes 7 gingivitis and 6 discoloration groups. [Oral Detector](https://universe.roboflow.com/clients-mpvn2/oral-detector/dataset/3)
contributes 52 ulcer and 8 plaque groups. These source counts can overlap
other sources and differ from net additions. The [pre-link summary](pre_link_merge_summary.json)
records the selection and withheld cases. Earlier source audits explain why
Sultan and YOLOv5 Obj ddt were not added wholesale.

## Photo links

The ORB feature matcher checks up to 15 candidates per orientation and verifies
geometry and pixel agreement. The regrouped view keeps all 482 geometrically
verified links together. The [verification](photo_verification.json) found zero
recorded links crossing splits. The split contains 5,667 train, 708 validation
and 708 test groups. It has 305 groups with multiple records, so repeated
photos can still receive extra training weight. Boxes were kept on their own
images and were not transferred across these links.

Codex's visual review of 77 sampled links found 72 recognizable same-photo pairs and
5 unclear pairs. All 17 links meeting the older, stricter score rule were
reviewed, with 15 recognizable and 2 unclear. The [band results](link_bands.json)
and [judgments](link_visual_review.json) preserve this small, single-observer
check. Co-splitting uncertain links limits leakage from the recorded pairs.
Retrieval can miss copies, and photo groups cannot establish patient separation.
The new holdout has been inspected during dataset development and is unsuitable
as a final independent clinical test.

## Mechanical quality sweep

![Visual quality by metric band](quality_bands.png)

Codex inspected 339 deterministic thumbnails across metric bands and filter tiers.
This visual review marked 129 clear, 118 unclear and 92 severe. Severe included visibly
unusable media such as extreme color damage, nonclinical composites or faces
with little oral detail. Oral soft-tissue views can be useful without visible
teeth. These judgments measure apparent media utility and do not verify labels.

High saturation was the clearest warning in this sample. Severe counts were
1/10 below 10% saturated pixels, 5/10 at 25-45%, 8/10 at 45-65%, and 5/5 at
65% or above. Saturation uses HSV saturation of at least 217/255 and value of
at least 51/255. Sharpness and grid scores alone flagged many usable views.
The [band data](filter_audit.json) includes sample sizes and intervals.

![Class balance under simulated filters](class_balance_by_filter.png)

| Profile | Records flagged | Groups fully flagged | Interpretation |
| --- | ---: | ---: | --- |
| None | 0 | 0 | Current experimental view |
| Conservative | 13 | 13 | Strong extremes only |
| Balanced | 152 | 115 | Broader triage with missed bad images |
| Broad | 2,745 | 2,497 | Removes many useful images |

Conservative flags saturation >= 0.80, white or dark fraction >= 0.90,
sharpness <= 2 with gray standard deviation <= 10, or shortest side < 48px.
Balanced uses 0.65, 0.75, <= 5 with standard deviation <= 18, and < 96px.
Broad uses 0.45, 0.50, sharpness <= 20, shortest side < 256px, or grid excess
>= 4. Each profile flags a record when any of its conditions apply.

The tier sample included all 13 conservative flags, 24 of 139 balanced-only,
24 of 2,593 broad-only and 24 of 4,784 unflagged records. The conservative
sample contained 3 severe and 10 unclear records. Balanced estimates were
about 78% precision and 8% recall for severe media among decidable judgments.
Broad estimates were about 28% precision and 49% recall. These weighted estimates
are unstable, especially with many unclear cases and correlated photos. They
cannot measure clinical annotation accuracy. See the JSON for bootstrap ranges.

Use conservative flags as high-priority quality warnings and balanced flags
for optional triage. Avoid broad automatic removal. A pixel rule cannot reliably
identify faces, illustrations or missing oral anatomy. No mechanical quality filter
has been applied to the split. A group remains in the chart when any of its records passes, and a
class counts only when a passing record carries that class.

## Reproduce locally

Run from the repository root with the existing registry, candidate archives and
pixel metrics. These commands use fresh paths. The matcher is CPU intensive and
its feature cache can be rebuilt if removed.

```powershell
$env:PYTHONPATH = "ml/src"
ml/.venv/Scripts/python.exe scripts/merge_dental_candidates.py --output data/splits/candidate_rebuild
ml/.venv/Scripts/python.exe scripts/audit_merged_dental_photos.py --root data/splits/candidate_rebuild --output data/audits/candidate_links_rebuild --workers 4
ml/.venv/Scripts/python.exe scripts/regroup_merged_dental.py --root data/splits/candidate_rebuild --audit data/audits/candidate_links_rebuild --output data/splits/candidate_grouped_rebuild
ml/.venv/Scripts/python.exe scripts/verify_merged_dental_view.py --root data/splits/candidate_grouped_rebuild --audit data/audits/candidate_links_rebuild --output ml/runs/candidate_rebuild/photo_verification.json
ml/.venv/Scripts/python.exe scripts/summarize_dental_candidate_merge.py --root data/splits/candidate_rebuild --grouped-root data/splits/candidate_grouped_rebuild --results ml/runs/candidate_rebuild
ml/.venv/Scripts/python.exe scripts/audit_dental_filter_bands.py sample --root data/splits/candidate_grouped_rebuild --output data/audits/candidate_quality_rebuild
ml/.venv/Scripts/python.exe scripts/audit_dental_filter_bands.py report --root data/splits/candidate_grouped_rebuild --output data/audits/candidate_quality_rebuild --results ml/runs/candidate_rebuild --labels ml/results/dental_candidate_merge_v1/visual_review.json
ml/.venv/Scripts/python.exe scripts/audit_dental_link_bands.py sample --root data/splits/candidate_rebuild --audit data/audits/candidate_links_rebuild --output data/audits/candidate_link_samples_rebuild
ml/.venv/Scripts/python.exe scripts/audit_dental_link_bands.py report --output data/audits/candidate_link_samples_rebuild --results ml/runs/candidate_rebuild/link_bands.json --labels ml/results/dental_candidate_merge_v1/link_visual_review.json
```

The experimental exporter requires an explicit opt-in. It materializes images
and can use additional disk space. Training remains paused.

```powershell
ml/.venv/Scripts/python.exe -m aidl_ml.detection.data --split-dir data/splits/dental_family_candidate_grouped_v2 --allow-experimental --output data/detection/candidate_grouped_v2
```
