# School teacher experiments

The [school pipeline](SCHOOL_TEACHER_PIPELINE.md) processed the 4,375 school
images with ToothVLM and Qwen. School folders provide image labels without
reference boxes. Folder agreement, model scores and Qwen status cannot
establish localization accuracy.

## Findings

| Experiment | Result and decision |
| --- | --- |
| ToothVLM pilot | At 0.40, same-folder proposals occurred on 16/20 caries, 17/20 calculus, 18/20 ulcer and 8/20 discoloration images. Discoloration often received calculus proposals. The distinction may reflect appearance, lighting or source definitions. |
| Qwen media screen | On 120 pilot images, the media prompt marked 91 usable, 27 limited and 2 unusable. It flagged 20/25 selected problematic examples and passed all 15 selected clear examples. This subjective sample cannot estimate screening accuracy. |
| Anatomy crops | On the same caries and discoloration images, full-image ToothVLM hit 16/20 and 8/20. DINO mouth crops hit 17/20 and 8/20. ToothVLM proposal crops hit 10/20 and 4/20. Crops did not resolve discoloration. |
| DINO comparison | On 600 images, DINO visual prompts hit 92/100 discoloration folders versus ToothVLM 37/100. DINO also hit 85/100 normal folders. Its boxes often covered the oral region. See [metrics](../../ml/results/school_dino_comparison_v2/metrics.json). |
| Full DINO discoloration | At 0.30, 1,044/1,058 images had proposals, with median box area 78.8%. ToothVLM proposed discoloration on 392 images with median area 2.9%. DINO covered 1,723/1,733 ToothVLM centers, which broad boxes can do by chance. See [metrics](../../ml/results/full_dino_discoloration_label_v1/metrics.json). |
| Missing-tooth probe | At 0.40, DINO proposed missing teeth on 17/30 hypodontia and 16/30 normal images. Boxes often covered existing teeth or the whole mouth. Use source spatial annotations for the canonical hypodontia class. |

The class-guided ToothVLM rerun selected the existing discoloration score before
global ranking. Its 44 boxes at 0.40 matched the ordinary output. Pooling other
tooth boxes produced more candidates with scores belonging to other classes.
The source labels do not validate their locations.

## Selection limits

The full policy accepted 11,251 of 20,927 proposals before registry precedence.
The confidence audit found plausible and questionable boxes on both sides of
the threshold. In a separate unblinded discard sample, 17/32 accepted and 22/32
media-rejected boxes looked plausible. Relaxing text and watermark blocks in
replay raised acceptance to 12,588. These counts do not establish precision.
The registry retained 165 supplementary school families after source priority.
Keep source annotations primary and evaluate supplementation on source-only
validation.

## Reproduce

The [pipeline guide](SCHOOL_TEACHER_PIPELINE.md) covers the full run and local
model setup. Use fresh output directories for a new experiment. The following
scripts use the saved school run and pinned model caches.

```powershell
$py = 'ml/.venv/Scripts/python.exe'
& $py scripts/compare_school_dino.py --per-class 100 --device 0 --resume --report
& $py scripts/run_full_dino_discoloration.py --resume --report
& $py scripts/probe_dino_missing_teeth.py --resume --report --device 0
& $py scripts/experiment_toothvlm_targeted.py report
& $py scripts/experiment_toothvlm_anatomy.py report --with-toothvlm
```

Raw predictions, review sheets and sample manifests remain under local
`data/annotations/`. Source-only caries evaluation is in
[HI BOGI evaluation](HIBOGI_TEACHER_EVALUATION.md).
