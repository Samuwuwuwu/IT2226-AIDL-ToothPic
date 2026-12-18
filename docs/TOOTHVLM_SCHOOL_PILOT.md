# School dataset ToothVLM pilot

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
text and watermarks. Review the [ToothVLM contact sheets](../data/annotations/toothvlm_school_pilot_v1/review_t0.4/index.html)
and focused comparisons [1](../data/annotations/toothvlm_school_pilot_v1/focus_t0.4/focus_01.png)
and [2](../data/annotations/toothvlm_school_pilot_v1/focus_t0.4/focus_02.png).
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
been started. See the [strict Qwen sheets](../data/annotations/toothvlm_school_pilot_v1/qwen_oral_strict_v1/review/index.html).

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
~~~

Use `--resume` with the same prediction settings to continue an interrupted
run. The Qwen script also supports `--policy standard`, a targeted `--numbers`
probe, and `controls` for normalized source crops. The model digest, prompt,
sample hash and settings are stored with each Qwen run.
