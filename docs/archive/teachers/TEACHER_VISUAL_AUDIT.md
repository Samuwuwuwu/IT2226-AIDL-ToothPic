# Visual audit and failure investigation

> Historical archive. This document records a past experiment or audit.
> Its commands, counts and recommendations may be outdated. Use [Detection training](../../ml/DETECTION_TRAINING.md) and [school teacher experiments](../../ml/SCHOOL_TEACHER_EXPERIMENTS.md) for current guidance.
> Original file `docs/TEACHER_VISUAL_AUDIT.md` at `a7516bc`.

## What was checked

I inspected the source and each isolated DINO open and Florence class-guided
box for the 25-image seed-42 sample. The local contact sheet index is
`data/annotations/visual_investigation/audit_final/index.html`. Each image has
an overview and a crop sheet. The selected probe sheets show additional raw
outputs. The numbered images match `index.json` in that directory.

I also inspected the full set of Florence natural-caption comparisons at
`data/annotations/visual_investigation/caption_contact_sheets/index.html`.
Each row shows the source and the boxes for two exact generated phrases.

These are visual observations of location and visible features. The image
labels are unverified and no clinician supplied reference boxes. No entry
establishes a diagnosis or a detection accuracy rate.

## Image-by-image review

| Image | DINO open | Florence guided |
| --- | --- | --- |
| 1 | Broad caries box; several ulcer boxes land on teeth or the gap. | Small box over a dark spot on a tooth. Class remains unverified. |
| 2 | Caries box covers most of the frame; ulcer box covers the lower lip. | Nearly full frame. |
| 3 | Broad boxes plus a small ulcer-labelled box on a tooth. | Nearly full frame. |
| 4 | Broad caries and ulcer boxes. A calculus box spans several teeth. | Nearly full frame. |
| 5 | Broad caries box and lower-lip ulcer box. Visually similar to #2. | Nearly full frame. |
| 6 | One smaller caries box covers a pale tooth feature. A discoloration box includes the upper lip. | Nearly full frame. |
| 7 | Broad caries box; smaller ulcer boxes include teeth. | Small box over the conspicuous yellow tooth region. |
| 8 | Caries box covers almost the whole frame; ulcer box is on the lower lip. | Nearly full frame. Low image detail limits review. |
| 9 | Caries box covers almost the whole frame. | Nearly full frame. Embedded text is visible. |
| 10 | Broad boxes include the tongue and surrounding mouth. | Large mouth-region box. |
| 11 | Broad caries box and an ulcer box on a tooth, away from the small pale spot. | Nearly full frame, including the spot. |
| 12 | Broad caries box and ulcer boxes on the swab or adjacent tissue. | Nearly full frame, including the spot. |
| 13 | An ulcer box encloses the printed arrow; other boxes cover the lip or frame. | Nearly full frame. |
| 14 | The highest ulcer box is on the upper lip, away from the pale spots below. | Large box includes both spots and surrounding tissue. |
| 15 | Caries box covers nearly the full image. | Nearly full frame. A stock watermark is visible. |
| 16 | Ulcer box covers much of the mouth on a normal-labelled image. | Guided mode skipped this image. |
| 17 | Caries box covers nearly the full image on a normal-labelled image. | Guided mode skipped this image. |
| 18 | No mapped proposals. | Guided mode skipped this image. |
| 19 | Ulcer box covers the finger. | Guided mode skipped this image. |
| 20 | No mapped proposals. | Guided mode skipped this image. |
| 21 | Broad caries box and several ulcer boxes on teeth or surrounding tissue. | Large box spans the teeth and surrounding region. |
| 22 | Caries boxes cover most of a visibly distorted composite image. | Box covers part of the composite. |
| 23 | Broad caries boxes and smaller ulcer-labelled boxes on teeth. | Large box covers most of the photographed picture. |
| 24 | Three ulcer-labelled boxes on teeth. | Large box covers most of the photographed picture. |
| 25 | Full-frame caries box and a small ulcer-labelled box on a tooth. | Nearly full frame. |

## Why the boxes fail

### Florence

The pinned processor expands the combined open prompt into a single request to
locate the entire comma-separated string. In the 25-image run, every raw output
contained that combined phrase and near-full-frame location tokens. For example,
the decoded output for #11 ended with `<loc_0><loc_1><loc_999><loc_994>`. The
parser correctly converted these tokens into a large box. The class mapper
then rejected the combined phrase. This explains the zero mapped boxes.

Separate prompts produced one mapped box per class on every image. In a
six-image probe, an unrelated `airplane` prompt also generated a box on all
six images, with a median area of 98.8% of the frame. A class name in the
generated text therefore supplies little evidence that the finding exists.
The model often echoed the input phrase. These observations come from raw
decoded sequences in `probe_florence.json`.

On four images and six prompts, changing from one to three beams left 20/24
first boxes identical and 22/24 first phrases identical. Median first-box IoU
was 1.00. The experiment held the 256-token limit fixed. It provides little
evidence that beam count caused the broad boxes.

Natural caption grounding produced a different result. With the caption
"A close-up of an open mouth with a small pale spot on the inner lip", the
`a small pale spot` boxes in #11 and #12 visually surrounded the conspicuous
pale spots. On #19 the same caption selected bright reflections. On #7 a
caption about a dark area selected a different tooth region than the prominent
yellow area. These prompts supplied the visual description in advance. They do
not validate a disease label or show that the model can reject absent findings.
The phrase `a small pale spot` is currently unmapped by the class vocabulary.

Across all 25 images, the pale-spot caption returned the exact phrase on 20
images, with 22 boxes and a median box area of 2.58% of the image. The dark-area
caption returned its exact phrase on 10 images, with 10 boxes and a median
area of 70.43%. Five of those dark-area boxes covered at least 80% of the image.
These are output counts and sizes, with no clinical accuracy implied.

The wider inspection showed several failure modes. #2 and #5 selected central
white material, #9 and #10 selected reflections, #15 selected the uvula, and
#16 to #18 selected teeth on normal-labelled images. #14 returned boxes around
both visible pale spots. #21 had conspicuous dark tooth markings and returned
no exact dark-area phrase. #7's dark-area box covered tissue beside the yellow
tooth. A missing exact phrase can reflect different generated wording as well
as a missed visual feature.

The processor's task expansion and caption format are documented in the
[pinned processor](https://huggingface.co/microsoft/Florence-2-large/blob/21a599d414c4d928c9032694c424fb94458e3594/processing_florence2.py)
and [Microsoft model card](https://huggingface.co/microsoft/Florence-2-large).
The earlier phrase-grounding run passed a list of terms as its caption. The
natural-caption experiment addresses that limitation.

### Grounding DINO

The installed Transformers 4.57.3 postprocessor takes the maximum sigmoid score
over text tokens for each box, then extracts text tokens above a separate text
threshold. Multiple terms can contribute to the extracted phrase. The score
does not independently verify a clinical class or its box boundary. See the
[versioned processor documentation](https://huggingface.co/docs/transformers/v4.57.3/model_doc/grounding-dino).

The repeated 25-image run yielded 97 raw boxes. The strict phrase mapper rejected
29 mixed or partial phrases, including `mouth ulcer tooth staining` and
`decay tooth discoloration`. The remaining 68 boxes matched the earlier run.
Loosening the mapper would assign ambiguous predictions without resolving their
location or meaning.

Token diagnostics showed that #11's `airplane` prompt scored 0.553 on a
near-full-image box. Its single `dental caries` prompt scored 0.620 on a box
covering 97.9% of the image. The raw tokens and scores are in
`probe_dino_tokens.json`. Descriptive prompts sometimes produced smaller boxes,
often with a generic extracted phrase such as `tooth` or `mouth`. The sheets
show why a smaller box alone gives limited assurance.

### Coordinate checks

Synthetic processor checks on a 1000 by 500 image converted a known DINO
center-format box to `[200, 200, 300, 300]`. Florence location tokens converted
to `[100.5, 100.25, 400.5, 300.25]` as expected. The checks found no width and
height swap or coordinate scaling error in those paths. They leave model
localization, image quality and dataset bias unresolved.

## Next experiment

1. Have a qualified reviewer mark all target findings and negatives on a
   diverse set, including reflections, swabs and near duplicates.
2. Compare DINO's single-class prompts with Florence's natural-caption phrase
   grounding. Use the same images, record raw phrases, and evaluate same-class
   boxes against completed references at IoU 0.5 and 0.75.
3. Test descriptions on images where the described feature is absent. Record
   missed findings and false proposals. Keep a held-out set for the final
   choice. Only map visual descriptions to clinical classes after review.

## Reproduce

The commands below use local cached checkpoints and the original sample. Choose
new output paths if these already exist. The full study commands are in
[Local teacher study](../../ml/TEACHER_STUDY.md).

~~~powershell
$python = 'ml/.venv/Scripts/python.exe'
$reference = 'data/annotations/grounding_dino_pilot_v1/open/annotations.json'
& $python scripts/check_teacher_geometry.py
& $python scripts/probe_teacher_prompts.py --teacher grounding-dino --reference $reference --images data/dataset.zip --numbers 7 11 12 19 --probes caries ulcer ulcer_visual caries_visual airplane combined --token-scores --output data/annotations/visual_investigation/probe_dino_tokens.json
& $python scripts/probe_teacher_prompts.py --teacher florence2 --florence-task '<CAPTION_TO_PHRASE_GROUNDING>' --reference $reference --images data/dataset.zip --numbers (1..25) --probes caption_ulcer caption_tooth --output data/annotations/visual_investigation/probe_florence_captions_all.json
& $python scripts/make_caption_contact_sheets.py --images data/dataset.zip --reference $reference --captions data/annotations/visual_investigation/probe_florence_captions_all.json --output data/annotations/visual_investigation/caption_contact_sheets_reproduced
& $python scripts/create_visual_audit.py --images data/dataset.zip --dino $reference --florence-guided data/annotations/study_florence_combined/class-guided/annotations.json --florence-raw data/annotations/study_florence_combined/open/raw_predictions.json --probe 'Caption=data/annotations/visual_investigation/probe_florence_captions_all.json' --output data/annotations/visual_investigation/audit_reproduced
~~~

Images, raw predictions and contact sheets remain in the gitignored `data/`
directory. The scripts and this report can be shared without the dental images.
