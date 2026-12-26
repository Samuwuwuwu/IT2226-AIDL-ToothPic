# ToothPic V2.1 final champion run

This is the final run requested after the experiment phase. It tested
the existing best-supported recipe on the locked pseudo-free V2.1 dataset; it
did not introduce a new training method.

## What was run

- Dataset: V2.1, manifest SHA-256
  `c2e40ea6baaccaab73b5aeaad2d7d423add9d8b3556a4d1e6611b41c1ed35d68`.
- Model: pretrained YOLO11s, six trained classes. Plaque has no positive
  training examples and is not a model output.
- Settings: 640-pixel input, batch 16, AdamW, seed 42, exact DFL, mosaic
  probability 0.25, 100-epoch maximum, minimum 50 epochs, early-stopping
  patience 20. Mosaic combines several training images into one example. The
  run stopped after 83 epochs.
- Selection: validation fitness. Ultralytics reported its selected checkpoint
  at epoch 63. Epoch 48 had the highest individual AP50-95 value in the epoch
  CSV, but epoch 63 had the higher combined validation fitness used by the
  trainer.
- Hardware and time: RTX 3060; about 47 minutes of training.

The local best checkpoint is ignored by Git and is not bundled here. Its local
path is `ml/runs/detection/dental_v2_1_final_champion/runs/final-exact-dfl-mosaic_s42/weights/best.pt`.
Its SHA-256 is
`c5b3cc6a8e0a6c7e362670c088fe82852e7f4991ea2c8c7024a137e76cb07a1a`.
The `.provenance.json` sidecar beside it binds that checkpoint to the V2.1
manifest. Another developer needs an approved shared copy of both files or must
retrain.

## Results

The standalone validation recheck of `best.pt` scored AP50 0.5050 and AP50-95
0.3004. The final test scored AP50 0.4771 and AP50-95 0.2594 over 355 images
and 1,189 boxes. The epoch log and standalone recheck differ slightly; use the
standalone report in `test_metrics.json` for final test values.

| Condition | Test boxes | Precision | Recall | AP50 | AP50-95 | Image F1 with 36 normal controls | Closed-world proxy F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Caries | 164 | 0.611 | 0.633 | 0.679 | 0.450 | 0.854 | 0.739 |
| Calculus | 256 | 0.432 | 0.633 | 0.519 | 0.368 | 0.844 | 0.633 |
| Hypodontia | 41 | 0.567 | 0.317 | 0.381 | 0.138 | 0.636 | 0.583 |
| Mouth ulcer | 247 | 0.664 | 0.421 | 0.490 | 0.185 | 0.878 | 0.871 |
| Tooth discoloration | 190 | 0.375 | 0.411 | 0.277 | 0.151 | 0.667 | 0.590 |
| Gingivitis | 291 | 0.565 | 0.457 | 0.515 | 0.264 | 0.920 | 0.888 |
| **Macro** | **1,189** | **0.536** | **0.479** | **0.477** | **0.259** | **0.800** | **0.718** |

The first image F1 column scores each class's positive images against only the
36 images explicitly recorded as complete normal controls. The last column
assumes every unlabelled condition is absent. That assumption is deliberately
stronger and can call an unrecorded real finding a false alarm. Neither score
is a general clinical diagnosis score. Image F1 asks whether a finding appears
anywhere in a photo; AP measures agreement between the predicted rectangle and
the annotated rectangle.

AP50 is average precision when a predicted rectangle must overlap its
reference rectangle by at least 50% intersection-over-union. AP50-95 averages
that score across overlap thresholds from 50% through 95%; it is stricter
about box placement. Precision is the share of predicted matches that agree
with a reference; recall is the share of reference boxes found. A checkpoint
is the saved model weights selected from training. DFL means Distribution
Focal Loss, the loss used here to train box coordinates.

Test AP50-95 by source slice was: Sonata 0.371 (91 images), OralTriD 0.315
(20), GingivitisSeg 0.277 (112), Oral Diseases 2 0.219 (25), AutoOral 0.183
(38), Dental Dataset 0.183 (30), and LESI 0.169 (28). A source slice includes
the exported labels and boxes on those images; it is not a test of one source
with every other source held out. Some photo families can appear in multiple
source slices.

## What happened after training

The training reached early stopping, saved valid `best.pt` and `last.pt`, and
printed its validation metrics. Then the trainer crashed while creating the
checkpoint provenance sidecar because its already-loaded `dataset_export`
module did not expose the V2.1 constant added during the staged handoff work.
The session runner therefore marked its arm failed even though optimization
and checkpoint saving had finished. I created the sidecar with the current
provenance function and verified the checkpoint hash and V2.1 lock.

The first final-test wrapper attempt then failed after Ultralytics completed
box evaluation: the report code used dataset constants without importing them.
That exposed two more report defects: V2.1 has six model outputs while its
dataset file retains the seven-condition application schema, and complete
normal-control images were incorrectly included as box-source slices. The
evaluator now imports its policy constants and keeps normal controls out of
box-source scoring. The identical selected checkpoint was rerun against the
same test split to finish the report. The test was not used to choose the
checkpoint or alter the model. Because of those wrapper bugs, the same frozen
test population was evaluated in multiple identical attempts; this is not a
single-call test history. The first partial test outputs are preserved in the
local run folder; this tracked report is from the completed wrapper.

These failures were caused by code being edited while the run process was
alive and by evaluator assumptions not covered by tests. The safe procedure
for future work is to finish and commit code changes before starting a run,
then run an evaluator check on validation before opening the frozen test split.

## Thought process and ownership

- **Developer direction, supported by the conversation:** finish the current
  champion run; keep it aligned with the established mosaic recipe; preserve
  results; complete the documentation; make the workflow readable to another
  developer;
  and record decisions and AI-assisted work without inventing authorship or
  motivation.
- **Measured finding:** the selected six-class run completed 83 epochs. Test
  localization remains modest, especially for hypodontia and tooth
  discoloration. Image F1 is higher on the narrow normal-control comparison
  than under the all-unlabelled-negative assumption.
- **Implementation work:** the agent repaired checkpoint provenance for the
  saved weights, fixed evaluator imports, kept six model outputs separate from
  the seven-class dataset schema, removed normal-only images from box-source
  slices, and added focused tests.
- **Interpretation:** the run does not show a material localization jump over
  the earlier V2 result (AP50-95 0.2619 vs 0.2594). The difference is small,
  based on one seed, and is not proof that removing teacher labels helped or
  hurt. One pinned source file also differs from the V2.1 build hash, so exact
  independent reconstruction is currently blocked.
- **Still unknown:** whether the final-test difference is noise, how well the
  model transfers to patients or clinics not represented by these sources,
  and whether another developer can obtain the missing source artifact. This
  record does not guess.

## Files

- [`test_metrics.json`](test_metrics.json): box, source-slice, image-level,
  normal-control and confusion-matrix output.
- [`training_epochs.csv`](training_epochs.csv): all 83 epoch records.
- Local full log and predictions: `ml/runs/detection/dental_v2_1_final_champion/`.
- Recipe: [`ml/configs/dental_v2_1_champion_final.yaml`](../../../../ml/configs/dental_v2_1_champion_final.yaml).
- Dataset and rebuild limits: [acquisition guide](../../../data/DATASET_ACQUISITION.md).
