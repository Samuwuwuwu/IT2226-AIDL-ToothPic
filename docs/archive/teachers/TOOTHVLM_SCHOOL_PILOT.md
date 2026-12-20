# School dataset ToothVLM pilot

> Historical archive. This document records a past experiment or audit.
> Its commands, counts and recommendations may be outdated. Use [Detection training](../../ml/DETECTION_TRAINING.md) and [school teacher experiments](../../ml/SCHOOL_TEACHER_EXPERIMENTS.md) for current guidance.
> Original file `docs/TOOTHVLM_SCHOOL_PILOT.md` at `a7516bc`.

The [anatomy crop experiment](TOOTHVLM_ANATOMY_EXPERIMENT.md) compares DINO
and ToothVLM crop proposals on caries and discoloration and checks HI Bogi boxes.

The pilot uses `data/dataset.zip`, which contains 4,375 images with six
image-level folder labels and no source splits or bounding boxes. It samples
20 images per class with seed 42. The original archive remains unchanged.
The sample manifest, model outputs, contact sheets and quality reviews stay in
`data/annotations/toothvlm_school_pilot_v1/` and are excluded from Git.

## ToothVLM results

The pinned DINOv3 ToothVLM checkpoint ran at 1024 pixels on the RTX 3060.
The 120 images took 43.9 seconds of inference, with a median of 0.359 seconds
per image. Peak allocated PyTorch GPU memory was 0.67 GiB. Model loading and
archive preparation are excluded from those timings.

The table counts images with at least one proposal of the named class at score
0.40. The final column counts any proposal. Scores and folder labels do not
verify localization or disease.

| Source folder | Same-class proposal | Any proposal |
| --- | ---: | ---: |
| calculus | 17/20 | 20/20 |
| caries | 16/20 | 20/20 |
| hypodontia | N/A | 4/20 |
| mouth_ulcer | 18/20 | 18/20 |
| normal | N/A | 4/20 |
| tooth_discoloration | 8/20 | 18/20 |

There were 414 proposals at this threshold. ToothVLM has no normal or
hypodontia output class. A different finding may coexist with a folder label.
The image-level labels cannot establish precision, recall or box accuracy.

Visual review found plausible tooth highlights in #32 and #74 and lip highlights
in #16. In #102, a caries box landed on the face in a web-style composite.
Several images are illustrations, heavily stretched, overexposed or contain
text and watermarks. Review the [ToothVLM contact sheets](../../../data/annotations/toothvlm_school_pilot_v1/review_t0.4/index.html)
and focused comparisons [1](../../../data/annotations/toothvlm_school_pilot_v1/focus_t0.4/focus_01.png)
and [2](../../../data/annotations/toothvlm_school_pilot_v1/focus_t0.4/focus_02.png).
Image numbers refer to `sample.json`.

A sample-only SHA-256 and dHash screen found one exact pair and five near-match
candidates. Four near pairs looked like edited versions of the same image on
visual inspection. The remaining pair was uncertain. The archive has no split
identities, so this does not establish the extent of train/test leakage.

## Qwen oral-region screening

The locally installed `qwen3-vl:8b-instruct` was called through Ollama on the
same 120 images. The prompt accepts visible teeth, gums, tongue, inner lip or
cheek, palate or throat. It requests a status, visible anatomy, quality issues
and a short reason. The strict prompt also checks whether a real photo is
sharp and clear enough for review. No folder label is supplied to Qwen.

| Prompt | Usable | Limited | Unusable | Uncertain |
| --- | ---: | ---: | ---: | ---: |
| Standard | 116 | 4 | 0 | 0 |
| Strict | 94 | 26 | 0 | 0 |

The strict prompt flagged #102, the blurred #9, and the illustration #118 for
review. It passed #8 with its watermark, #96 with stretching, and #104 with
very low detail. #83 has a clear tongue view and was appropriately retained
for oral-region review. #112 shows the inner lip and was also retained.
Anatomy descriptions can be wrong. For example, the model reported a tongue
in #112's lip close-up.

For a small non-blinded visual check, 33 examples were marked for review and
15 were selected as clear photos. The standard status flagged 3/33 review
examples, or 14/33 when any reported issue also triggered review. The strict
status flagged 20/33. Both passed all 15 selected clear examples. These
examples were deliberately selected for inspection and do not estimate
population accuracy. See `manual_quality_review.json` and
`manual_screen_comparison.json` in the local output folder.

Four derived face or skin crops were tested as negative controls. The strict
prompt called three unusable and one limited. On the latter it invented faint
gum tissue. These crops are a small synthetic check and are separate from the
120 original images.

Use the strict status to queue images for review. Verify flagged images and a
sample of passed images before excluding anything. Oral suitability is broad.
Tooth-specific findings still need visible teeth, and image-level suitability
does not validate any ToothVLM box. The full 4,375-image inference run has not
been started. See the [strict Qwen sheets](../../../data/annotations/toothvlm_school_pilot_v1/qwen_oral_strict_v1/review/index.html).

## Media screening and crop experiment

The media-focused Qwen prompt explicitly asked for illustrations, renders,
collages, screenshots, watermarks, text and stretching. It marked 91 images
usable, 27 limited and 2 unusable. Both unusable examples (#10 and #118)
were illustrations. It flagged the web composite #102 and the watermark #8.
It passed several stretched examples, including #18 and #60, and missed the
visible text on #66. Some reasons were unreliable. For example, it reported
watermarks on the low-detail #104.

On 25 selected, visually reviewed media examples, the strict prompt flagged
15 and the media prompt flagged 20. The media prompt named at least one
matching issue in 17/25. Both prompts passed 15 selected clear photos.
These subjective, non-blinded examples do not estimate population accuracy.
See the [media review sheets](../../../data/annotations/toothvlm_school_pilot_v1/qwen_media_v1/review/index.html)
and local `manual_media_review.json` and `media_comparison_v2.json`.

ToothVLM was also run on the same 120 images at 1280 pixels and on two
overlapping 60% crops at 1024 pixels. Crop boxes were mapped back to source
coordinates. All three variants use the same classwise NMS at IoU 0.5 and
score threshold 0.4 in the table. Each cell counts images with a proposal
matching the folder label out of 20.

| Source folder | Full 1024 | Full 1280 | Two crops 1024 |
| --- | ---: | ---: | ---: |
| Calculus | 17 | 17 | 17 |
| Caries | 16 | 15 | 17 |
| Mouth ulcer | 18 | 17 | 20 |
| Tooth discoloration | 8 | 7 | 8 |

The two crops added same-label proposals in #28, #40 and #80 with no losses
at this threshold. #28 also had a proposal near the finger, and #40 shows
diffuse tissue, so these additions need review. In #54 and #78 the variants
mostly proposed calculus for visibly altered teeth. In #102 all three put
a caries box on the face. The higher resolution and crops did not resolve
the discoloration issue. The crops increased images with proposals in the
normal folder from 4/20 to 9/20. Other findings may coexist with a folder label.

At score 0.1, the crop variant had a discoloration proposal in 9/20 images
versus 8/20 at 0.4. Lower scores add proposals for review. None of these
counts establish true positives or missed sites. The [variant sheets](../../../data/annotations/toothvlm_school_pilot_v1/variants_v1/review/index.html)
show source images and the three sets of boxes. Up to eight highest-scoring
boxes are displayed per image. The [discoloration-only sheets](../../../data/annotations/toothvlm_school_pilot_v1/variants_v1/review_tooth_discoloration/index.html)
hide other classes to make those proposals easier to inspect.

## Folder-guided discoloration experiment

The 20 fixed discoloration images were rerun at 1024. The experiment selected
the discoloration score from the one-to-one detection head before the global
top-k ranking. It used the same score floor, per-class NMS at IoU 0.5 and
thresholds as the comparison. This selects an existing class score. The
folder label does not change the model's features or condition its inference.

At 0.4, both methods returned discoloration boxes on 8/20 images. All 44 boxes
matched one to one at IoU 0.5. The methods also agreed at 0.1, 0.25, 0.6 and
0.8. On the other 12 images, the maximum raw discoloration score was below
0.1. The forced top proposal in the [targeted review](../../../data/annotations/toothvlm_school_pilot_v1/targeted_discoloration_v2/review/index.html)
is shown only for diagnosis of failures. A forced box can land on a face or
other irrelevant area.

An exploratory alternative pooled the global caries, calculus and discoloration
boxes, suppressed overlaps across those classes at IoU 0.5 and assigned the
folder label to the remaining candidates for review. At 0.4 this produced
99 candidates on 18/20 images. Their scores belong to the original detector
classes, and do not measure confidence in discoloration. Some candidates land
on the face or cover unrelated teeth. The [candidate review](../../../data/annotations/toothvlm_school_pilot_v1/targeted_discoloration_v2/folder_candidates_v2/index.html)
shows the original class and score on each candidate. The sheets display up to
eight boxes per image. See the local `comparison.json` and
`folder_candidates_v2/summary.json` for the counts.

Qwen marked 10/20 images usable. At 0.4, targeted detection returned boxes
on 6/10 usable images and 2/10 limited images. The pooled candidates covered
10/10 and 8/10 respectively. Qwen's screening and folder membership cannot
verify a lesion location. These are proposal counts, and the source has no
verified boxes for precision, recall or mAP. Review the candidates against
tooth-level annotations before treating any as training labels.

To reproduce using the pilot and local checkpoint, run the following commands.
The run and review commands require a fresh output directory. Use `--resume` on
the run command to continue an interrupted run with matching settings.

~~~powershell
$py = 'ml/.venv/Scripts/python.exe'
& $py scripts/experiment_toothvlm_targeted.py run --device 0
& $py scripts/experiment_toothvlm_targeted.py report
& $py scripts/experiment_toothvlm_targeted.py review
& $py scripts/experiment_toothvlm_targeted.py folder-review
~~~

## Findings and next steps

ToothVLM produced plausible proposals for calculus, caries and mouth ulcers in
many sampled images. Discoloration was less consistent. Only 8/20 images in that
folder received a discoloration proposal, while 12/20 received a calculus
proposal. These counts suggest a class review priority. They do not measure
whether either finding was present or correctly localized.

The threshold sweep shows the review workload on this balanced sample.
Same-label counts cover the four folders supported by ToothVLM.

| Score | Images with any box | Boxes | Images with a same-label box |
| --- | ---: | ---: | ---: |
| 0.10 | 92 | 518 | 60/80 |
| 0.25 | 86 | 449 | 60/80 |
| 0.40 | 84 | 414 | 59/80 |
| 0.60 | 80 | 369 | 59/80 |
| 0.80 | 73 | 308 | 56/80 |

The small change in same-label counts at 0.40 and 0.60 does not establish
equivalent box recall. Higher thresholds may remove useful sites within an image.

1. Review duplicate candidates and group confirmed copies before any new
   evaluation split. Preserve the original school archive and its required labels.
2. Have reviewers annotate boxes and record image quality for a representative
   sample. Include normal images, multiple findings and missed regions. Keep a
   separate set of difficult examples for diagnosis of failure modes.
3. Use a grouped development split to choose thresholds per class. On an
   independent holdout, report site coverage and one-to-one matching alongside
   IoU-based box metrics. Review false highlights and missed sites visually.
4. Use strict Qwen flags to prioritize review, and audit a random sample of
   passed images. Route tooth-specific findings through a teeth-visible check.
   Keep hypodontia assessment separate from the four ToothVLM finding classes.
5. Process the full archive after the pilot review and threshold decisions.
   At the observed medians, ToothVLM inference would take about 26 minutes and
   strict Qwen screening about 2.9 hours. These estimates exclude loading and
   file handling and can vary with hardware load.

For the next pilot, use the media prompt to queue review and audit passed
images for missed composites. Consider two crops for caries and ulcers after
reviewing the added boxes. For discoloration, collect verified tooth-level
labels distinguishing staining from calculus and evaluate on held-out images
before changing class mappings or thresholds.

## Reproduce

Use the existing ML environment and the pinned ToothVLM assets described in
[the dental detector study](HIBOGI_DENTAL_TEACHERS.md). For Qwen, Ollama must
serve the locally installed vision model at `127.0.0.1:11434`. Images are sent
only to that local endpoint. Use new output paths for a fresh run.

~~~powershell
$py = 'ml/.venv/Scripts/python.exe'
$pilot = 'data/annotations/toothvlm_school_pilot_v1'
& $py scripts/run_toothvlm_school_pilot.py predict --per-class 20 --seed 42 --device 0
& $py scripts/run_toothvlm_school_pilot.py review --threshold 0.4
& $py scripts/run_toothvlm_school_pilot.py screen
& $py scripts/screen_school_oral_regions.py run --policy strict --output "$pilot/qwen_oral_strict_v1"
& $py scripts/screen_school_oral_regions.py report --output "$pilot/qwen_oral_strict_v1"
& $py scripts/screen_school_oral_regions.py review --output "$pilot/qwen_oral_strict_v1"
& $py scripts/screen_school_oral_regions.py run --policy media --output "$pilot/qwen_media_v1"
& $py scripts/screen_school_oral_regions.py report --output "$pilot/qwen_media_v1"
& $py scripts/screen_school_oral_regions.py review --output "$pilot/qwen_media_v1"
& $py scripts/experiment_toothvlm_school.py run --variant full1280 --device 0
& $py scripts/experiment_toothvlm_school.py run --variant halves1024 --device 0
& $py scripts/experiment_toothvlm_school.py report
& $py scripts/experiment_toothvlm_school.py review
& $py scripts/experiment_toothvlm_school.py review --focus tooth_discoloration
~~~

Use `--resume` with the same prediction settings to continue an interrupted
run. The Qwen script also supports `--policy standard`, a targeted `--numbers`
probe, and `controls` for normalized source crops. The model digest, prompt,
sample hash and settings are stored with each Qwen run.
