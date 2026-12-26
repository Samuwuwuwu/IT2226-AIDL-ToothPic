# Engineering decisions and AI-assisted development

This record separates three things that are easy to muddle: what a developer
asked or selected, what the code actually does, and what a model experiment
measured. A metric is not a decision. An AI suggestion is not a developer
decision unless a developer accepted it in an available record.

The project archive does not contain a complete transcript of every
conversation. User instructions cited below are in the available development
conversation and are not independently preserved in Git. Committed code,
configs and reports are the portable evidence. When the historical reasoning
is not recorded there, it is labelled as an interpretation or unknown.

## Decision records

For metric terms and the definition of a **photo family**, see the glossary in
the [research chronology](CHRONOLOGY_AND_EXPERIMENT_REGISTRY.md). A **teacher
box** is a rectangle proposed by a separate pretrained model rather than
provided in the source dataset. **Closed-world negatives** means the trainer
interprets every active class without an exported box as absent for that
image. This is an explicit training assumption, not a guarantee that every
source annotated every condition.

### D-01: Continue from image classification toward object detection

- **Context:** The early coursework notebooks trained image classifiers. Later
  work added multi-condition boxes and connected a detector to Scan.
- **Problem:** A photo-level class score does not show where the finding is.
- **Alternatives visible in the repository:** Keep classification as the only
  task; use a detector; use both as separate signals.
- **Evidence:** The image classifier pilot in
  [`DENTAL_IMAGE_MODELS.md`](../ml/DENTAL_IMAGE_MODELS.md) had higher overall
  image AP than the detector on its V1 comparison, while localization remained
  a product requirement and a separate YOLO11s inference path exists.
- **Decision/status:** The repository continued with YOLO detection and kept
  image classification as research. The surviving record does not establish
  which individual first proposed the architecture choice. Treat a claim that
  this was a specific developer's original idea as unverified.
- **Implementation/outcome:** `ml/src/aidl_ml/detection/train.py`,
  `evaluate.py`, `worker.py` and Scan integration. Classification experiments
  stay in their own module and are not the selected Scan model.

### D-02: Build photo duplicate groups before assigning splits

- **Context:** The same picture appears in multiple downloads, transformed
  exports and school folders.
- **Problem:** If related copies go to different splits, test results can be
  inflated because training has already seen nearly the same picture.
- **Alternatives:** Split raw files independently; group exact matches only;
  link exact, perceptual and verified geometric matches before splitting.
- **Evidence:** The V1/V2 pipeline, split reports and cross-split audits found
  links not caught by exact hashes alone. Relevant implementation is in
  `ml/src/aidl_ml/detection/dataset_families.py`,
  `dataset_pipeline.py`, `scripts/match_dental_photo_families.py` and
  `scripts/audit_dental_split_leakage.py`.
- **Decision/status:** Keep linked photographs in one split. Here “photo
  family” means files believed to show the same original photograph; it does
  not mean a patient group. Patient-level separation remains unverified.
- **Outcome:** V2 reports zero cross-split linked photo groups. V2.1 reuses the
  V2 split. Matching can still miss visually changed copies and can falsely
  link some similar views; the result is not a patient-independent benchmark.

### D-03: Keep one annotation source in charge for a family and class

- **Context:** Different datasets draw boxes at different scales and sometimes
  label different things with the same class name.
- **Alternatives:** Union boxes, switch source per image, or select one source
  for a whole class/family under a documented priority.
- **Evidence:** V1 source and box audits show large geometric disagreement;
  the V2 source decision records counts and selected source by class.
- **Decision/status:** V2 selects one annotation owner for each family/class;
  it does not merge boxes from competing sources. Distinct boxes from the
  selected source remain separate.
- **Developer rationale:** The user's available request said to avoid
  indiscriminate annotation unions and source mixing. The detailed original
  reasoning for every source priority is in the source decision document, not
  a complete portable chat record.
- **Implementation/outcome:**
  [`DENTAL_V2_SOURCE_DECISION.md`](../data/DENTAL_V2_SOURCE_DECISION.md) and
  the V2 builder. V1 remains preserved for comparison.

### D-04: Remove school teacher boxes for V2.1

- **Context:** School labels came from model-generated boxes, while the same
  school pictures could also have source-dataset boxes.
- **Problem:** Extra pseudo-boxes could duplicate, contradict or crowd out
  source labels; validation/test cleanliness also mattered.
- **Alternatives:** Retain all pseudo-boxes, filter by confidence or provenance,
  or remove all school teacher boxes from the training and evaluation view.
- **Evidence:** V2.1 lock records 1,720 removed boxes and 15 rows with no
  remaining source boxes. It also records that validation and test targets
  match V2.
- **Developer direction:** In the available conversation the user explicitly
  clarified that disease-folder pseudo-school images should not be included
  and then directed removal of all pseudo teacher boxes from all splits.
- **Implementation/outcome:** `scripts/dental/build_dental_v2_1.py` creates a
  separate locked view. The V2 export is not overwritten. See
  [`DENTAL_CANONICAL_V2_1.md`](../data/DENTAL_CANONICAL_V2_1.md).

### D-05: Train six supported conditions; do not pretend plaque is trained

- **Context:** The V2/V2.1 label file names seven conditions, but the selected
  dataset has no plaque-positive photos.
- **Alternatives:** Keep an untrained output, import another source, or train
  only the six supported outputs and report plaque as unsupported.
- **Evidence:** V2 source counts and V2.1 class mappings show zero plaque
  positives. The model plans explicitly list six active classes and a
  seven-name export for compatibility.
- **Decision/status:** The training head uses six classes. Plaque remains out
  until a compatible positive source exists.
- **Developer rationale:** In the available conversation the user directly
  said to drop plaque as a condition rather than patching the supervision hole.
- **Implementation/outcome:** `active_classes` in the challenge plans and
  class mapping checks in the runner. Do not describe this checkpoint as a
  complete seven-condition detector.

### D-06: Use closed-world cross-class negatives for the V2.1 detector task

- **Context:** The trainer must decide what an image without a box means for
  each class. In open-world sources, absent boxes may mean “not annotated.”
- **Alternatives:** Ignore every unboxed class; teach all missing classes as
  absent; retain source-aware masks.
- **Evidence:** V2 early screen: cross-class closed-world 0.2577 vs
  positive-only 0.2013. V2.1 20-epoch matched screen: 0.2950 vs 0.2633 and
  lower AP in all six classes for positive-only. Full per-class and denominator
  results are in the experiment index and V2.1 failure-mode bundle.
- **Developer direction:** The available conversation explicitly asked to
  test other classes as negatives and said not to hold the experiment back
  waiting for proof of negative labels.
- **Decision/status:** Keep closed-world supervision as the experiment's
  defined task because it won the matched comparison. This does not prove
  annotations are complete or that every missing box is clinically absent.
- **Implementation/outcome:** `negative_policy:
  cross_class_closed_world` and `ScopeTrainer` reads finalized exported
  targets. Preserve this assumption in model claims and evaluation docs.

### D-07: Promote mosaic only after paired-seed evidence

- **Context:** One-seed augmentation results moved across classes and could be
  random initialization effects.
- **Alternatives:** Promote from a single higher score; compare paired seeds;
  train all candidates to 100 epochs.
- **Evidence:** V2 mosaic beat its matched control in seeds 42, 43 and 44,
  with mean paired AP50-95 gain +0.0082 and sample SD 0.0016. It improved five
  class means and reduced discoloration by 0.0083.
- **Developer direction:** The user explicitly required matched controls,
  multi-seed confirmation for promising challengers, and a longer final run
  with mosaic. The exact numeric promotion rule was implemented in the
  experiment plan.
- **Decision/status:** V2 adopted mosaic 0.25, closed for the final five
  epochs. V2.1 retains that recipe as the baseline; newer V2.1 challengers
  failed to improve the paired mean consistently.
- **Implementation/outcome:** `detection_recipes.yaml`, V2 confirmation plans
  and `DENTAL_V2_TRAINING_ROUND2.md`.

### D-08: Reject balancing after it lost against the matched control

- **Context:** Some classes have fewer positive images than others.
- **Alternatives:** Weight classes, sample photo groups, balance by class and
  source, or keep ordinary training order.
- **Evidence:** V2 class weighting had mixed class effects and no confirmation.
  V2.1 class/source balancing scored 0.2811 vs control 0.2950 and reduced
  several class AP scores.
- **Decision/status:** Do not include class/source balancing in the selected
  recipe. This is evidence against those tested implementations and strengths,
  not a proof that all samplers fail.
- **Implementation/outcome:** Neither is in the champion recipe. Preserve the
  configs and run bundles for later reference.

### D-09: Do not promote results from broken implementations

- **Context:** Several methods initially appeared to have poor or null effects.
- **Evidence:** WIoU's `[N]` overlap tensor broadcast against `[N,1]` weights;
  first box-size loss used feature-grid areas, then float16 overflow caused
  constant weights. Those runs did not test the intended method. The corrected
  WIoU and AMP-safe size weighting are separate result rows.
- **Decision/status:** Label broken runs invalid; never call them a method
  rejection. After correction, WIoU was technically functioning but did not
  beat the simpler control; repaired size weighting scored below control.
- **Implementation/outcome:** `partial.py`,
  `ml/results/dental_v2_1_objective_domain_screen/analysis.md` and
  `size_weight_amp_safe_s42/run_summary.md`.

### D-10: Keep the simpler exact-DFL mosaic recipe as the latest supported model

- **Context:** V2.1 challengers included softened DFL, alternative losses,
  CLAHE, MixStyle, size weighting, zoom, P2 and stronger HSV augmentation.
- **Evidence:** Stronger HSV's 3-seed aggregate gain was +0.00327 with SD
  0.00731 and a consistent discoloration decline. Zoom was +0.00021 with SD
  0.01033. P2 averaged slightly below control. No challenger supplied a
  consistent all-class improvement.
- **Decision/status:** The exact-DFL mosaic control remains the best-supported
  V2.1 recipe. “Best-supported” means supported by the recorded comparisons,
  not clinically best or guaranteed to beat every seed.
- **Developer direction:** The current request directs one final 100-epoch run
  of the newest champion. The choice is grounded in the paired experiment
  records, not a claim that a single validation run has already proved it best.
- **Implementation/outcome:** Current final plan is
  `ml/configs/dental_v2_1_champion_final.yaml`. The run stopped at epoch 83;
  validation recheck AP50-95 was 0.3004 and held-out test AP50-95 was 0.2594.
  The detailed scores and evaluation corrections are in the
  [final run report](../ml/results/dental_v2_1_final_champion/README.md).

### Why the test command ran more than once

The plan expected one held-out evaluation after checkpoint selection. The
first command wrote box metrics but failed while formatting the report; the
next uncovered an incorrect attempt to create the same output directory; the
completed command then revealed that normal controls were being treated as
box-source slices. These are execution facts in the local logs. The developer
had not asked to use test results for model selection, and no model or
threshold was changed. The same checkpoint was rerun to repair evaluation
software and produce the required report. That is a deviation from the
one-invocation plan and is recorded plainly rather than calling it “one test.”

## How the developer directed AI-assisted work

The repo shows AI-compatible outputs in Python modules, run orchestration,
tests, reports and configuration files. It does not preserve a complete agent
conversation or identify which lines were written by which person. This record
therefore describes the documented workflow, not a claim of individual code
authorship.

### Evidence-backed pattern

1. The developer set the goal, constraints and evaluation question. Examples
   available in the development conversation include: remove pseudo teacher
   boxes; retain family separation; compare one training change at a time;
   keep mosaic matched; do not use the test set for selection; test the actual
   predictions visually; and distinguish image-level classification from box
   localization.
2. AI tools were used to implement or modify scripts, inspect experiment
   outputs, debug training/evaluation code and write summaries. Surviving
   artifacts include `run_v2_yolo_challenges.py`, the named YAML recipes,
   exported result bundles, geometry audits and commits. The repository does
   not prove that every implementation task was performed by an agent, so the
   exact authorship of older commits remains unknown here.
3. The developer challenged results and corrected scope when output did not
   answer the question. Portable examples include: matched preprocessing for
   CLAHE scoring, recognizing that “same image class” can be correct even when
   the box misses, removing all pseudo boxes, keeping mosaic in matched runs,
   rejecting the invalid first WIoU/box-size runs, and asking for per-class
   results rather than a macro score alone. Some examples come from the
   available conversation and are not logged as Git issue threads.
4. The code records exact configurations, hashes, seeds, class metrics and
   decision records so later developers can verify the result instead of
   trusting a narrative. The final training run does the same and is selected
   on validation; its test report will be a separate one-time evaluation.

### What this record does not claim

- It does not claim the developer personally wrote every code line or that an
  agent independently chose the research direction.
- It does not invent lecturer statements, private team discussion or motives
  absent from the available evidence.
- It does not claim a suggestion became a decision merely because an
  experiment exists. The records above separate the explicit direction,
  experiment and interpretation.
- It does not reconstruct chat messages unavailable to this handoff. Where
  the only evidence is conversation context, the record says so.

### Evidence to keep with future work

For each future material change, preserve the developer's question or decision
in a short issue/decision note, the agent-written or edited files, the exact
recipe and data hashes, the result (including failures), and the developer's
promotion/rejection decision. Do not inflate the individual AI-use logs with
routine commands or administrative activity. Update only the contributor's
own log when the contributor is known and has authorized the edit.
