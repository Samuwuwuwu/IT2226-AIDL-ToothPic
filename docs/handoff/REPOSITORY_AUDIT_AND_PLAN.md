# Repository audit and handoff plan

Status: initial read-only audit, 2026-12-26. This is the gate for the staged
handoff work; it is not a claim that every local artifact has been recovered.

## Terms used in this handoff

- A **photo family** is a set of files believed to show the same underlying
  photograph, including resized, padded, compressed or augmented copies. It is
  a deduplication group, not a claim that the images show the same patient or
  dental condition.
- **Source-native annotations** are boxes or masks supplied with an original
  dataset, before ToothPic merges or converts them.
- A **locked dataset** is an export whose manifest, split lists, labels and
  class order are checked against recorded hashes before use.
- A **held-out test set** is the reserved split scored after training and model
  selection. It must not be used to choose a model or setting.

## Audit findings

### Evidence available

- Git history is present from the 2026-10-22 initial commit through the
  2026-12-26 V2.1 experiment-record commits. It contains separate work on the
  app, teachers, dataset construction, V1, V2 and V2.1.
- The current branch is `feat/v2-yolo-training-ablations`, at
  `5a504cd feat(ml): aggregate paired detector experiment results`.
- Current guides are in `README.md`, `ml/README.md`, `docs/README.md`,
  `docs/DETECTION_TRAINING.md`, `docs/data/` and `docs/ml/`. Earlier source
  audits and teacher work are retained under `docs/archive/`.
- Dataset building is driven by `scripts/build_dental_dataset.py`,
  `scripts/build_dental_registry.py`, `scripts/dental/build_dental_v2_1.py`
  and the shared pipeline under `ml/src/aidl_ml/detection/`. V1, V2 and V2.1
  have distinct manifests and locks. V2.1 is derived from V2, removes 1,720
  teacher boxes and 15 pseudo-only rows, keeps the validation/test family
  populations, and has manifest digest
  `c2e40ea6baaccaab73b5aeaad2d7d423add9d8b3556a4d1e6611b41c1ed35d68`.
- Experiment configuration lives in `ml/configs/detection_recipes.yaml` and
  per-study plans. `scripts/dental/run_v2_yolo_challenges.py` records recipe,
  data, model and code digests and explicitly does not evaluate test data.
- The current confirmed V2.1 recipe is the exact-DFL mosaic control: stronger
  HSV lost its apparent seed-44 advantage after paired three-seed aggregation
  (mean AP50-95 change +0.00327, paired SD 0.00731, 2/3 positive seeds), and
  zoom did not beat control in its three paired seeds. These are in the
  committed experiment summaries, not a newly inferred promotion.
- Scan is an application integration, not the training entrypoint. The API
  worker is documented in `docs/DETECTION_TRAINING.md`; training stays in the
  ML environment.

### Problems that affect handoff

1. **Current-state documents disagree.** `docs/data/DENTAL_CANONICAL.md` says
   V2 is current, then says V2.1 is the teacher-free training population.
   `docs/DETECTION_TRAINING.md` describes V2 and old V1 metrics as the primary
   story. The experiment index has newer V2.1 evidence. A teammate can follow
   an obsolete command while believing it is current.
2. **V2.1 test evaluation has a real entrypoint gap.** The experiment runner
   intentionally never scores test. `ml/src/aidl_ml/detection/evaluate.py`
   accepts only the two canonical export roots and rejects the derived V2.1
   root. V2.1 training can run, but its final test requires a narrowly scoped,
   explicit evaluator path that verifies the V2.1 lock and requires a final-test
   confirmation flag.
3. **Dataset portability is incomplete.** `data/` is local-only and ignored.
   `data/detection/dental_canonical_v2_1/export.json` records source hashes but
   also a machine-specific `derived_from` path. The repo has source inventories
   and instructions, but it cannot supply all private/authenticated archives or
   the trained checkpoint. The teammate guide must say exactly which inputs are
   absent and what is still locally reproducible.
4. **Research records are split across documents, commits and ignored run
   folders.** The V2.1 summary exports are tracked, while detailed logs,
   predictions and checkpoints in `ml/runs/` are ignored. Some work is
   recoverable only from local results; older work is better supported by
   dated docs and Git commits. Chronology must label that difference.
5. **Historical names are misleading.** Several experiment plans and runner
   names say V2 although V2.1 plans use the same runner. This is manageable if
   the docs define the names and link dataset manifest digests; renaming all
   historical paths would break provenance and is not justified.
6. **There is a large research surface, not one giant framework.** Detection
   code contains reusable dataset, family, loss, evaluation, inference and
   audit modules, while scripts under `scripts/` remain orchestration. The
   safe cleanup is to clarify the boundaries and archive superseded docs, not
   rewrite working dataset or training code.
7. **The worktree contains untracked generated result fragments and one local
   geometry-audit script.** These were present before this audit. They are not
   part of the handoff commits and must not be staged or removed as “clutter.”

## Implementation plan and commit boundaries

Each phase is a separate Conventional Commit. Dataset trees, checkpoints,
ignored research runs and untracked prior artifacts are preserved.

1. **Audit gate** (`docs(handoff): record repository audit and implementation
   plan`). Keep this evidence and plan as the baseline for subsequent phases.
2. **Research history** (`docs(research): reconstruct evidence-backed project
   chronology`). Build a chronology from Git, current/archived docs and tracked
   result bundles. For each claim, point to evidence and mark motivation,
   dates, results or artifacts as inferred/unknown when the repo cannot prove
   them. Do not fabricate missing local-run details.
3. **Decisions and AI use** (`docs(research): document developer decisions and
   AI orchestration`). Add decision records and a separate AI-assisted
   execution record. Attribute only actions supported by user prompts,
   committed changes, logs or documented outcomes. Do not edit another
   contributor's individual AI-use log.
4. **Small code and workflow consolidation** (`refactor(ml): support locked
   V2.1 evaluation and Scan inference`). Add explicit V2.1 lock checks to
   checkpoint verification and final evaluation. Make Scan map the selected
   six checkpoint outputs by their recorded names instead of assuming all
   seven output slots exist. Add focused tests. This fixes a real handoff
   blocker without changing training or dataset behavior. Only consolidate
   other code when a duplicate is demonstrated and equivalence is tested.
5. **Reproducible final V2.1 model** (`feat(ml): record final V2.1 champion
   training and held-out evaluation`). Train the confirmed exact-DFL mosaic
   control on locked pseudo-free V2.1 with a 100-epoch cap, minimum 50 and
   patience 20. Select on validation only; evaluate test once after selection
   using the V2.1 lock. Store code/config/dataset/model hashes and a compact
   tracked metadata report; keep weights and image outputs local.
6. **Dataset registry and acquisition guide** (`docs(data): document dataset
   acquisition and canonical rebuild inputs`). Record verified official URLs,
   licensing/access blockers, expected local files and hashes from existing
   metadata. Add only download/build steps that can be validated without
   access-control bypass or private redistribution. Make unavailable sources
   explicit.
7. **Onboarding and handoff** (`docs(handoff): publish teammate reproduction
   guide`). Reorganize the index around getting started, data, research,
   development and handoff. Update root and ML readmes; include real commands,
   hardware evidence, artifact availability, application integration and a
   claim-to-evidence table.

## Validation gates

- Preserve the existing dataset locks and verify V2.1 before training and
  evaluation.
- Run existing ML unit tests and new evaluator tests; run CLI help/preflight
  commands and verify internal links.
- Compare exported checkpoint/config/dataset digests with the run session.
- Do not run new exploratory training, alter dataset semantics, prune local
  outputs, or push the commits. The one authorized 100-epoch champion run is
  the final handoff model run, not a research sweep.

## Known audit limits

This audit can inspect tracked Git history, repository documentation and files
available on this machine. It cannot prove the full contents of prior chat
sessions, recover ignored artifacts from another computer, establish a
dataset's license beyond source documentation, or verify that a teammate can
access credentials/private archives. Those limits will remain visible in the
final handoff.

## Phase status update

The audit, chronology and decision records were committed separately as
`e53899c`, `9e51f01` and `5d00285`. The narrow code fixes for locked V2.1
evaluation and six-class Scan name mapping were committed as `f55fffa`.
Dataset-input verification and the current acquisition guide are the next
reviewable phase. The final V2.1 run and test report are complete and linked
from the teammate guide. The full ML suite and documentation link checks still
need a final post-fix rerun. A teammate can follow the documented code and
commands, but cannot recreate the exact data or load the current checkpoint
from a clean clone: one pinned visual-triage input has a changed hash, and the
data and weights are local and not distributed. That is a concrete remaining
reproducibility blocker, not a missing training instruction. This update
supersedes the initial plan's pending items, not its audit findings.
