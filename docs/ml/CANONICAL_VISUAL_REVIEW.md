# Validation prediction review

The selected Scan checkpoint was run on all 1,059 frozen validation photos at
confidence 0.25, NMS IoU 0.5 and 640px. Reference matching uses greedy same-class
IoU >= 0.5. No training or test inference was run.

The local [contact sheets](../../ml/runs/detection/canonical_visual_review_v1/index.html)
contain 204 cards from 185 unique photos. I inspected all 38 sheets. The cards
cover matched boxes, missing classes, localization misses, overlapping other
classes and predictions without a reference for that class. Another 24 photos
were selected by a fixed hash. Green marks references and orange marks predictions.
Thick lines highlight the selected pair. Sheet footers name the annotation source,
which can differ from the source of the selected raster.

## What showed up

| Class | Positive photos with a class prediction | Matched reference boxes | No class prediction on photo | Same class, no match |
| --- | ---: | ---: | ---: | ---: |
| Caries | 365/563 | 512/1,792 | 417 | 863 |
| Calculus | 33/203 | 72/523 | 326 | 125 |
| Hypodontia | 7/22 | 6/33 | 23 | 4 |
| Mouth ulcer | 99/109 | 133/269 | 16 | 120 |
| Tooth discoloration | 30/42 | 151/353 | 64 | 138 |
| Gingivitis | 126/158 | 150/465 | 67 | 248 |
| Plaque | 61/84 | 81/172 | 42 | 49 |

The last two columns count reference boxes. A class prediction anywhere on the
photo counts for the photo column. Among the 863 unpaired caries boxes with a
same-class prediction, 571 had zero overlap with their closest same-class
prediction. For gingivitis, the median predicted/reference area ratio was 4.29
among unpaired boxes with some overlap. The equivalent plaque ratio was 5.65.
This fits the visible broad-row versus individual-region disagreements in
`gingivitis_localization_01.jpg` and `plaque_localization_01.jpg`.

## General region versus exact boxes

The zero-overlap count applies to each reference box. A photo can contain many
teeth and the model can locate some while missing others. It does not mean all
those photos have random predictions.

Across 1,181 positive photo/class pairs, 721 had a prediction of the class.
Of those 721, 564 had at least one same-class IoU >= 0.5 match and 676 had a
match when the existing center-containment rule was also allowed. Requiring both
centers to be inside the other box gave 643. These are photo/class pairs, so a
photo can appear more than once. The center rule can reward oversized boxes.
Of the 325 extra one-to-one center pairs, 135 had predictions more than twice
the reference area.

At box level, strict matches rose from 1,105/3,607 to 1,430/3,607 with center
matching. The photo-level result and the instance-level result answer different
questions. The saved `analysis.json` includes both by class.

Of the unmatched calculus references, 42 overlapped a tooth-discoloration
prediction at IoU >= 0.5. The reverse count was 25. These are overlap observations
and can include co-occurring findings. They are not a verified clinical confusion
matrix. In the calculus references, `dental_dataset` supplied 207 boxes labelled
`calculustooth stain`, of which 64 matched. `ods` supplied 185 `Calculus` boxes,
of which 3 matched. `oral_diseases_2` supplied 72, of which 2 matched. Source
geometry and case mix can differ as well as label meaning.

The bottom-right card in `calculus_missed_class_01.jpg` is an illustration.
Its selected raster is from `kaggle` and marked `source_native`; the highlighted
reference came from `lna_v6`. The bottom-right card in
`caries_missed_class_01.jpg` is a multi-panel image marked `source_unaugmented`.
The bottom-left card in `gingivitis_unlabelled_prediction_01.jpg` has visibly
stretched borders. The source declarations alone do not guarantee clean imagery.

## What to do with it

1. Check source label definitions and box conventions before choosing a source
   priority. The combined calculus/stain label is a noisy proxy. Report results
   with that source separated so it cannot hide the other sources' behavior.
2. Examine the existing quality decisions for the specific illustration, collage
   and stretched-image examples before changing any policy. Any correction to
   the frozen population needs an explicit, separately recorded decision.
3. Compare source-specific box extents and image-level results before trying class
   weights. Weighting a mislabeled or inconsistently boxed target can amplify it.
   Avoid automatically resizing every box to a guessed convention.

Unlabelled class predictions have unknown correctness. The deliberately balanced
cards cannot estimate prevalence. These counts describe agreement with available
references and do not establish clinical accuracy. No labels, splits or weights
were changed.

## Reproduce locally

From the repository root, use the ML environment and choose a new output folder
for inference. The saved predictions can be summarized without a GPU.

~~~powershell
$env:PYTHONPATH = "$PWD\ml\src"
ml\.venv\Scripts\python.exe -B scripts\dental\review_canonical_predictions.py --output ml\runs\detection\canonical_visual_review_v2 --device 0 --batch 8
ml\.venv\Scripts\python.exe -B scripts\dental\summarize_canonical_visual_review.py ml\runs\detection\canonical_visual_review_v2
~~~

The local review folder holds `summary.json`, `sample.json`, `predictions.jsonl`
and `analysis.json`. The scripts check dataset and prediction hashes. Contact
sheets contain dental images and remain in the ignored local run folder.
