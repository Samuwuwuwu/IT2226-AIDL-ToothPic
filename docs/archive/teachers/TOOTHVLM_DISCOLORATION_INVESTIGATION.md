# Discoloration investigation

> Historical archive. This document records a past experiment or audit.
> Its commands, counts and recommendations may be outdated. Use [Detection training](../../ml/DETECTION_TRAINING.md) and [school teacher experiments](../../ml/SCHOOL_TEACHER_EXPERIMENTS.md) for current guidance.
> Original file `docs/TOOTHVLM_DISCOLORATION_INVESTIGATION.md` at `a7516bc`.

The fixed school pilot contains 20 discoloration and 20 calculus images. We
reviewed source images and all ToothVLM boxes at score 0.4. Qwen media status is
an unverified quality signal. No dentist-reviewed box or diagnosis labels are
available in the school archive.

## Findings

- In the discoloration folder, 8/20 images had a discoloration proposal.
  Of the 12 without one, 9 had a calculus proposal, including #24, #54, #78
  and #120. Some of the boxes cover visibly brown areas on teeth. Appearance
  alone cannot establish whether those areas are calculus or staining.
- In the calculus folder, 17/20 had a calculus proposal and 2/20 also had a
  discoloration proposal. The overlap suggests class confusion or coexisting
  findings. It does not prove either label is wrong.
- Qwen marked 10/20 discoloration images usable. ToothVLM produced a matching
  proposal on 6/10 usable and 2/10 limited images. Quality may contribute, but
  the mismatch persists on images marked usable. #54 and #78 were marked usable
  and received calculus proposals. #102 is a composite with a face highlight.
- Sonata lists separate `Calculus` and `Tooth_Discoloration` rectangle labels.
  Its public card does not define their annotation boundary. The school archive
  supplies folder labels without box definitions. A difference in labeling
  conventions remains possible and unverified.

The [discoloration sheets](../../../data/annotations/toothvlm_school_pilot_v1/discoloration_investigation/tooth_discoloration_1.png)
through `tooth_discoloration_5.png` and [calculus sheets](../../../data/annotations/toothvlm_school_pilot_v1/discoloration_investigation/calculus_1.png)
through `calculus_5.png` show the source and all predicted classes. Numbers refer
to the pilot manifest. These sheets are local and contain dental images.

## Next check

Have a dental reviewer independently label visible sites as stain, calculus,
both, neither or uncertain, and flag image quality. Review all 40 images with
model predictions hidden first. Then compare reviewer labels with both model
classes and the folder labels. Include uncertain cases in the report. This can
separate taxonomy differences from localization and image quality failures.

Sources for the class names are the [Sonata dataset card](https://huggingface.co/datasets/Kellection/sonata-dental-dataset)
and [ToothVLM model card](https://huggingface.co/Kellection/dinoV3-ToothVLM-Sonata).
