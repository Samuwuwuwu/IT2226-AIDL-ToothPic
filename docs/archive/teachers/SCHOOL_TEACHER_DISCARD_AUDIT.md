# School teacher discard audit

> Historical archive. This document records a past experiment or audit.
> Its commands, counts and recommendations may be outdated. Use [Detection training](../../ml/DETECTION_TRAINING.md) and [school teacher experiments](../../ml/SCHOOL_TEACHER_EXPERIMENTS.md) for current guidance.
> Original file `docs/SCHOOL_TEACHER_DISCARD_AUDIT.md` at `a7516bc`.

## Visual screening

We inspected 149 boxed proposals across 147 distinct images from the full run.
The sample used seed 42, up to eight distinct images per predicted class and
primary rejection group. Accepted proposals were sampled the same way.
The group order was geometry, low score, media, consistency and duplicate.
Groups can include additional rejection reasons.

The box was judged for visible class-compatible evidence and approximate
localization at contact-sheet resolution. Plausible means the marked region
appeared compatible. Questionable includes poor localization, unclear visual
support or severe image degradation. Unclear means the thumbnail was
insufficient. These subjective, unblinded judgments do not establish diagnoses
or clinical accuracy. The stratified sample is not representative of the
population proportions.

| Group | Plausible | Questionable | Unclear |
| --- | ---: | ---: | ---: |
| Accepted | 17 | 10 | 5 |
| Media | 22 | 8 | 2 |
| Low score | 17 | 14 | 1 |
| Consistency | 11 | 9 | 5 |
| Duplicate | 22 | 4 | 0 |
| Geometry | 0 | 2 | 0 |

Local evidence is in `data/annotations/school_teacher_full_v1/visual_discard_audit/`.
The 19 sheets show one magenta proposal per card. The local sample and screening
JSON identify each proposal by image ID and proposal index. Images remain private.

Examples include #103, where a watermark at the edge triggered rejection
despite a plausible marked lesion, and #98 and #100, where low-score boxes
cover visible pale spots. #53 shows a plausible dark tooth feature despite
failed consistency. #82 and #84 illustrate questionable accepted localization.
Several accepted examples also show visible stretching. Class distinction,
especially calculus versus discoloration, remains uncertain from appearance.
Duplicate proposals can look plausible while still being redundant.

## Full-run counterfactual

We replayed the saved selection policy with unchanged geometry, confidence,
consistency and duplicate rules. Allowing limited media status and removing
only text-overlay and watermark blocks increased accepted proposals from
11,251 to 12,588. The net increase was 1,337. Removing the media gate entirely
produced 14,801 proposals. Neither count measures correctness.

The original policy rejected 3,570 proposals solely for media screening and
4,095 solely for low confidence. Another 1,610 had both reasons. Thresholds
and Qwen judgements are uncalibrated.

## Recommendation

The blanket media gate appears to discard some plausible local annotations.
Test a separate policy allowing edge watermarks and text overlays when they
do not obscure the box. Inspect overlaps and retain stricter handling for
illustrations, collages and severe exposure. The current Qwen output does not
locate overlays, so a spatial check needs additional evidence.

Keep consistency and duplicate checks while testing alternatives. Evaluate
class thresholds on a separately annotated validation set before changing
them. Accepted examples also need scrutiny. These observations cannot
establish precision, recall or mAP without reference boxes.
