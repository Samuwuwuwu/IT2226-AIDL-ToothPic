# ToothVLM anatomy crop experiment

> Historical archive. This document records a past experiment or audit.
> Its commands, counts and recommendations may be outdated. Use [Detection training](../../ml/DETECTION_TRAINING.md) and [school teacher experiments](../../ml/SCHOOL_TEACHER_EXPERIMENTS.md) for current guidance.
> Original file `docs/TOOTHVLM_ANATOMY_EXPERIMENT.md` at `a7516bc`.

This experiment compares full-image ToothVLM with a second pass on proposed
oral crops. The school pilot uses the same 20 caries and 20 discoloration images
from the fixed seed-42 sample. All 40 are included, including questionable
images. Qwen flags were not used to exclude cases. The archive has image labels
and no verified boxes, so school results measure folder agreement only.

## School pilot

Grounding DINO queries `open mouth .` and `tooth .` at score 0.25. The mouth
variant retains one crop and the tooth variant up to eight after NMS at IoU
0.5. The standard run pads each side by 20%. The tight run uses no padding.
ToothVLM runs at 1024 on each crop, and boxes are mapped back and merged with
classwise NMS at IoU 0.5. Images without a crop receive no predictions. A separate variant
uses caries, calculus and discoloration proposals from full-image ToothVLM
as crop candidates at score 0.4. Those proposals are disease boxes and may
include faces or unrelated teeth. The second pass has no full-image fallback.

Each cell counts images with at least one prediction matching the folder label
at score 0.4. The count is out of 20 for each class.

| Method | Caries | Discoloration |
| --- | ---: | ---: |
| Full image | 16 | 8 |
| DINO mouth, 20% padding | 17 | 8 |
| DINO teeth, 20% padding | 16 | 8 |
| DINO mouth, no padding | 16 | 8 |
| DINO teeth, no padding | 16 | 8 |
| ToothVLM proposal crops | 10 | 4 |

The padded DINO mouth crop covered at least 90% of the source image on 34/40
images. Even without padding, its median area was 95% of the image. Many
sources already show a close oral view. DINO can also choose the wrong region.
In #102 a tooth crop landed on a face in a composite. ToothVLM crops could show
an altered tooth without a target prediction, as in #24 and #78. The crop
results do not establish which highlights are clinically correct.

See [school comparisons](../../../data/annotations/toothvlm_school_pilot_v1/anatomy_guided_v1/review_refined/index.html),
[actual crop details](../../../data/annotations/toothvlm_school_pilot_v1/anatomy_guided_v1/zoom_review_refined/index.html)
and [unpadded crop details](../../../data/annotations/toothvlm_school_pilot_v1/anatomy_tight_v1/zoom_review/index.html).
The local `comparison_refined.json` and `comparison.json` files include box
counts, gained and lost images, baseline matches at IoU 0.5 and a score sweep.

## HI Bogi caries boxes

The fixed 120-image HI Bogi pilot supplies 287 D1-D6 reference boxes. The
experiment reuses its saved DINO crops and compares caries-class predictions
with the full-image baseline. All variants use NMS at IoU 0.5 and at most 100
boxes per image. COCO AP uses scores down to 0.001. The fixed operating point is
0.4. Center matching assigns each reference center to at most one prediction
and each prediction to at most one center. It ignores excess box area, so a
whole-tooth box can match a smaller reference. IoU metrics and prediction area
are reported alongside it in `metrics.json`.

| Method | AP50 | AP50:95 | IoU50 precision | IoU50 recall | Center recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full image | 11.44% | 3.58% | 43.64% | 16.72% | 32.40% |
| DINO mouth | 12.10% | 3.81% | 46.15% | 16.72% | 31.36% |
| DINO teeth | 11.39% | 3.70% | 43.86% | 17.42% | 33.80% |

Mouth crops preserved at least 80% of 96.86% of reference boxes in one crop.
Tooth crops did so for 97.21%. The small changes in this reused pilot do not
establish an improvement on an independent set. HI Bogi measures caries only
and cannot validate discoloration. The [HI Bogi review](../../../data/annotations/hibogi_toothvlm_anatomy_v1/review/index.html)
includes fixed and changed examples. In #288 crop predictions also highlight
the eyes. In #74 a tooth-sized prediction covers a smaller reference site.

## Reproduce

Use the existing local ML environment, checkpoint, DINO cache, school pilot and
HI Bogi benchmark described in [ML setup](../../../ml/README.md) and the
[HI Bogi study](HIBOGI_DENTAL_TEACHERS.md). Use fresh output folders. Runs
support `--resume` with matching settings.

~~~powershell
$py = 'ml/.venv/Scripts/python.exe'
& $py scripts/experiment_toothvlm_anatomy.py run --device 0
& $py scripts/experiment_toothvlm_anatomy.py refine --device 0
& $py scripts/experiment_toothvlm_anatomy.py report --with-toothvlm
& $py scripts/experiment_toothvlm_anatomy.py review --with-toothvlm
& $py scripts/experiment_toothvlm_anatomy.py zoom-review --with-toothvlm
& $py scripts/experiment_toothvlm_anatomy.py run --tight --device 0
& $py scripts/experiment_toothvlm_anatomy.py report --tight
& $py scripts/experiment_toothvlm_anatomy.py review --tight
& $py scripts/experiment_toothvlm_anatomy.py zoom-review --tight
& $py scripts/experiment_toothvlm_hibogi_anatomy.py run --device 0
& $py scripts/experiment_toothvlm_hibogi_anatomy.py report
& $py scripts/experiment_toothvlm_hibogi_anatomy.py review
~~~

Generated images, predictions and reports remain under the gitignored `data/`
directory. Keep the full archive and existing splits unchanged. Review image
quality and annotate reference sites before using any proposals for training.
