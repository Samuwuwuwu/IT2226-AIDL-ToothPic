# ToothVLM confidence review

> Historical archive. This document records a past experiment or audit.
> Its commands, counts and recommendations may be outdated. Use [Detection training](../../ml/DETECTION_TRAINING.md) and [school teacher experiments](../../ml/SCHOOL_TEACHER_EXPERIMENTS.md) for current guidance.
> Original file `docs/SCHOOL_TEACHER_CONFIDENCE_REVIEW.md` at `a7516bc`.

## Scope

We visually inspected 144 proposal cards from the full school run. For each
predicted class, we sampled 12 accepted, 12 rejected solely for low confidence
and 12 rejected for low confidence plus other reasons. Sampling used seed
20261218 and distinct images within each group. Images can recur across groups.
Each card shows the original and one box. Scores were visible during inspection.

The sheets are local under
`data/annotations/school_teacher_full_v1/confidence_audit/`. They contain
private dental images and are excluded from Git. The review is subjective,
at thumbnail resolution, and cannot establish clinical correctness or mAP.

## Findings by predicted class

| Class | Confidence threshold | Below threshold only | Visual assessment |
| --- | ---: | ---: | --- |
| Caries | 0.60 | 562 | Several low-score boxes surround visibly dark or damaged tooth areas, including below-only cards 5 and 7. Others mark ordinary-looking teeth or ambiguous stains. Accepted cards also include uncertain localization. |
| Calculus | 0.65 | 2,690 | Below-only cards 1, 3 and 4 mark areas with visible deposits or discoloration. Several other boxes fall on relatively clean teeth. Calculus versus staining remains difficult to distinguish visually. |
| Mouth ulcer | 0.60 | 109 | Below-only card 2 covers a conspicuous pale oral sore. Cards 5 and 7 mark teeth and look poorly supported. Accepted cards include plausible sores and small or uncertain regions. |
| Tooth discoloration | 0.65 | 734 | Below-only cards 1, 2 and 5 mark visibly altered tooth color. Other examples could be calculus, lighting or normal variation. High-score accepted cards can also contain stretched images or uncertain class boundaries. |

Card numbers refer to the corresponding `CLASS_below_only.jpg` sheet.
The other sheets show `CLASS_accepted.jpg` and `CLASS_below_other.jpg`.
Below-other examples frequently contain watermarks, collages, stretching or
severe exposure. A plausible local feature can coexist with an unsuitable image.

## Interpretation

The confidence gate removes some visually plausible proposals in all four
classes. It also removes questionable proposals. The sample does not establish
that a particular lower threshold would improve precision or recall. The
accepted sample contains questionable boxes as well. Confidence alone is
insufficient to establish correctness.

The low-confidence-only pool totals 4,095 proposals. Another 1,787 proposals
also failed another rule. Lowering the threshold alone cannot recover all of
them. These counts describe the saved policy decisions.

Test lower thresholds as separate candidate policies, with class-specific
consistency checks. Compare the newly admitted boxes against a separately
annotated validation set and inspect class confusion and localization.
Keep the original run unchanged until the tradeoff is measured.
