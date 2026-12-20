# Individual AI Use Log - Samuel Siu

IT2226 Guidebook Annex B format. This log records consequential decisions and
the evidence that changed them. Check dates and attribution against personal
chat, Colab and Git history before submission.

| Date | Tool | What I asked for | Accepted / changed / rejected | Why - verification and findings |
| --- | --- | --- | --- | --- |
| 2026-10-22 | ChatGPT | Compare project briefs and assess the dental-health option. | Accepted | Chose the dental brief for its image-classification and screening use case. Access to extra clinical photos remained unconfirmed. |
| 2026-11-05 | ChatGPT | Investigate photographic shortcuts in the classifier. | Changed | A photographic-statistics Random Forest reached 87.2% accuracy. This motivated a bias study, but the metadata features were not direct ResNet inputs. |
| 2026-11-18 | ChatGPT | Compare relative and absolute lightness augmentation with a no-augmentation baseline. | Changed | No augmentation led the internal test at 95.81% accuracy and 93.01% macro-F1. Absolute augmentation led validation macro-F1. The baseline also removed geometric augmentation, so the result does not isolate lightness. |
| 2026-11-20 | ChatGPT | Investigate high internal scores using Grad-CAM, LIME and duplicate analysis. | Changed | The audit found 252 near-match candidates despite zero exact SHA matches. I prioritized grouping related photos and treated the matches as candidates. The diagnostics applied to earlier checkpoints. |
| 2026-12-18 | Codex | Compare ToothVLM, DINO crops and Qwen screening on school images. | Changed | Crops did not improve discoloration folder agreement. Qwen helped flag media issues, but neither folder agreement nor screening verified box locations. I kept teacher labels as supplementary candidates. |
| 2026-12-19 | Codex | Find spatial annotations and consolidate overlapping sources. | Accepted with changes | Preferred source boxes and masks over school pseudo-labels. Mapped missing tooth and hypodontia to one visual class while preserving original names. |
| 2026-12-19 | Codex | Compare split and sampling strategies. | Changed | Chose pooled family-safe 80/10/10 with the full training pool. Original source holdouts can move into training, and photo grouping cannot establish patient separation. |
| 2026-12-20 | Codex | Design the multi-condition detector and its evaluation. | Accepted as an experiment | Chose YOLO11s with a standard baseline and a partial-label comparison. Kept the six-class CNN separate and school supplementation optional. Source coverage and clinical generalization remain uncertain. |
| 2026-12-20 | Codex | Merge annotations across photo families while preserving separate findings. | Changed | Unrestricted unions joined rows of teeth. Codex built a separate view using one representative per source and retained ambiguous copies as evidence. Visual checks still found overlapping gum labels. The unchanged checkpoint scored 0.475 mAP50 on the merged labels versus 0.483 on the original labels. Training remains paused. |
| 2026-12-20 | Codex | Define box conventions, audit the merged labels and compare strict and location agreement. | Changed | Codex consolidated six near-identical training targets and added a quality gate. Eleven cross-source disagreements across eight photos remain. The location comparison can reward oversized boxes, so training stays paused. |
