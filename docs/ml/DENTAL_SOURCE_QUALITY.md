# Dental quality improvement plan

## Goal and current state

Improve seven-class detection and Scan class identification using the frozen
dataset. Keep the selected standard-loss checkpoint in Scan until a controlled
validation comparison supports a replacement. The official manifest, labels,
splits and historical runs stay unchanged.

The [training guide](../DETECTION_TRAINING.md) records the baseline. Standard
loss reached validation box mAP50-95 of 0.150 versus 0.077 for partial loss.
Image recall at confidence 0.25 moved from 0.677 to 0.611. The broad partial
loss is therefore a poor starting point for another run.

The [source audit](../../ml/results/dental_source_quality_v1/) uses saved
validation predictions and frozen training labels. It found a specific issue
worth testing. Of 3,826 training targets mapped from `calculustooth stain`,
3,444 across 1,212 photos have no other recorded source mapping to calculus
in their merged or related evidence. The other 382 have such evidence. The
combined name cannot tell us which of the 3,444 boxes actually show calculus.
On validation, 64/207 combined-label boxes matched at IoU 0.5 and confidence
0.25, compared with 8/316 from other sources. Source and image content differ,
so the numbers do not prove that the combined labels caused the gap.

## First change to test

Use one optional training mode with two existing pieces of evidence. First,
apply [`repair_restored_coarse`](../../ml/src/aidl_ml/detection/coarse_repair.py)
across all classes. It removes a restored broad box only when separate source
instances survived, and links the broad evidence to those instances. The
preview found 8 boxes on 7 training photos. Then treat **proxy-only calculus
targets** as unknown. Keep the photo's other targets and all targets with
additional calculus source evidence. Never relabel a proxy as discoloration.
On photos where a proxy target is withheld, mask calculus negatives across
that photo. Otherwise the detector would learn that the withheld finding is
absent. Keep supported calculus positives active. All other classes retain
standard loss supervision.

The preview leaves 868 of the 1,212 affected photos with no active targets.
Exclude those 868 from this mode's training sampler so they do not become
background-only examples. The candidate uses 8,021 training photos. Record the
excluded IDs and counts by source and class. The frozen split stays intact.
Removing 3,444 targets is about 44% of the training calculus boxes, so recall
could fall. Target assignment and loss scaling can also change. Measure every
class.

Implement this as a training-only view in memory. Use the frozen manifest's
`mapping`, `merged_from` and `related_evidence` fields to identify targets.
Apply the coarse repair first, then treat `source_mapping` calculus evidence
from a non-school source as support. Related evidence can be ambiguous, so
keep those targets active. The original count includes 315 targets with merged
support and 67 with related support.
Reuse `MaskedBCE` and `ScopeLoss` in
[`partial.py`](../../ml/src/aidl_ml/detection/partial.py), with all class
coverage enabled except calculus on affected training photos. Add the option
to [`train.py`](../../ml/src/aidl_ml/detection/train.py). Filter the matching
YOLO targets in the training dataset after loading and verify their serialized
class and coordinates against the manifest. Exclude empty training records
before building the loader. Do not write filtered labels or reuse a modified
label cache. Validation and test always use the full frozen labels. Record the
policy, manifest hash and target counts in the run metadata.

Before training, test the 8 coarse removals and their linked evidence, then
check that all 3,444 proxy targets are accounted for and the other 382 are
retained. Check the 868 excluded IDs and that other labels are unchanged after
the coarse repair. Test that withheld calculus targets produce no calculus
negative loss, supported calculus positives still contribute, and unaffected
photos match standard loss. Check the loader after
the existing flip and scale transforms. Keep mosaic and mixup disabled so
photo-level coverage still refers to the correct image.

## Checks for all seven classes

The shared [`merge_family_refined`](../../ml/src/aidl_ml/detection/family_merge.py)
already retains source evidence and separate supported instances. Keep it.
The [box consistency audit](../data/DENTAL_BOX_CONSISTENCY.md) found three caries,
two calculus, one hypodontia and two discoloration coarse targets to repair.
It found none for ulcer, gingivitis or plaque. Do not invent replacements for
those classes.

| Class | What to keep and check |
| --- | --- |
| Caries | Keep separate supported lesions and source geometry. Small boxes vary by source. Compare strict and center matches alongside image recall. |
| Calculus | Separate combined-label and explicit-source results. Check whether masking the unsupported proxy improves recall and box agreement, and whether genuine calculus targets lose recall. |
| Hypodontia | Keep missing-tooth mapping and recorded regions. The validation set has 22 positive photos and 33 boxes, so report counts alongside rates. |
| Mouth ulcer | Preserve distinct lesions and original mask bounds. Compare Autooral and other sources on the same size bands. |
| Tooth discoloration | Keep broad and individual-tooth source bounds. Report source-specific agreement and calculus overlaps without automatically changing either label. |
| Gingivitis | Keep gum-region masks and supported separate findings. Compare GingivitisSeg with other sources at shared box sizes. |
| Plaque | Keep ODS mask bounds. All 172 validation boxes come from ODS, so the current split cannot establish transfer to another plaque source. |

Use the existing [evaluator](../../ml/src/aidl_ml/detection/evaluate.py) with
`--by-source` for the candidate and compare with the saved standard validation
report. Match confidence 0.25 and image size 640. Report image recall and box
AP50 and AP50-95 by class. Source subsets can overlap and use merged labels;
keep their counts visible. If a source result needs explaining, the existing
[source comparison](../../scripts/dental/audit_dental_source_quality.py) can
read saved validation predictions for strict and center agreement. Missing
labels are unknown, which limits precision and F1. Cross-class overlap can be real.

## Small steps

1. Commit the training-view preparation in the existing `partial.py` module.
   Test coarse repair, evidence retention and exact target matching across all
   classes. The default training path stays unchanged.
2. Commit the optional mode in `train.py` and `partial.py`. Test the proxy
   mask, standard-loss equivalence on unaffected photos, augmentation and run
   metadata. Run `validate-local.bat` and verify target counts without training.
3. When ready to train, run one comparison with the standard run's initial
   weights, seed 42, 50 epochs, batch 8, 640px and the same augmentation settings.
   Use the same frozen split and a new run name. Keep the epoch metrics and
   record any hardware or package differences.
4. Evaluate on the fixed validation population. The comparison measures the
   combined change, so it cannot isolate the effects of the two steps. Prefer
   the candidate if both overall and calculus box AP50-95 improve and no other
   class loses both AP50-95 and image recall. Report the changes and counts for every class,
   including calculus by source. If the result is close or mixed, keep the
   standard checkpoint and repeat both modes with one more seed before selection.
   If the candidate clearly loses, stop the comparison.
5. Keep the test split out of model selection. After selecting a model, record
   the decision and its provenance before any explicitly final test. Update
   Scan only after selection. No dataset rebuild or new audit script is needed.

## Reproduce the existing audit

Run from the repository root with a fresh output directory.

~~~powershell
$env:PYTHONPATH = "$PWD\ml\src"
ml\.venv\Scripts\python.exe -B scripts\dental\audit_dental_source_quality.py ml\runs\detection\canonical_visual_review_v1 --output ml\results\dental_source_quality_check
~~~

The audit verifies checkpoint, manifest and prediction hashes. Its size-band
comparison uses shared validation quartiles with at least five boxes on each
side and weights bands by the smaller count. The CSVs show raw rates and
coverage. This comparison cannot isolate source effects from image content.
