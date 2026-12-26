# ML workflow and current status

This document describes the current dataset, training, evaluation and Scan
inference workflow. The development record is in the
[research chronology](../research/CHRONOLOGY_AND_EXPERIMENT_REGISTRY.md) and
[decision and AI-use record](../research/DECISIONS_AND_AI_ORCHESTRATION.md).
The [repository audit](../engineering/REPOSITORY_AUDIT.md) records what was
checked and what remains hard to reproduce.

## Current state

- The current detection dataset is ToothPic V2.1: six classes, 2,880 training
  images, 354 validation images and 355 test images. It removes all
  school-teacher boxes. Plaque is unsupported because there are no plaque
  positives in this dataset.
- The selected recipe is YOLO11s, 640px, batch 16, AdamW, exact DFL, mosaic
  probability 0.25, seed 42 and a 100-epoch cap. Mosaic combines several
  training images into one training example. Early stopping ended the run
  after 83 epochs. The selected checkpoint scored validation AP50 0.506 and
  AP50-95 0.301; test AP50 was 0.477 and AP50-95 was 0.259. Full results are
  in the [final run report](results/dental_v2_1_final_champion/README.md).
- The current export passes its local V2.1 lock check. The source-input check
  currently finds 30/31 pinned inputs unchanged and 1,645/1,645 Sonata image
  and label pairs unchanged. One old visual-triage file differs from the hash
  stored at V2 build time; exact source-to-export rebuilding is therefore not
  yet verified. Details and hashes are in the
  [acquisition guide](../data/DATASET_ACQUISITION.md).
- Dataset files, archives, training logs and weights are local and ignored by
  Git. The final checkpoint is not in the repository. Cloning alone does not
  provide it; use an approved shared copy or retrain.

The local checkpoint is at
`ml/runs/detection/dental_v2_1_final_champion/runs/final-exact-dfl-mosaic_s42/weights/best.pt`.
Its SHA-256 is `c5b3cc6a8e0a6c7e362670c088fe82852e7f4991ea2c8c7024a137e76cb07a1a`.
The matching `.provenance.json` file is required by Scan and the evaluator.
Another developer needs the checkpoint through an approved team storage
location or must retrain it.

## Set up and verify

On Windows, install Python 3.11 or newer and Node.js 22 or newer. From the
repository root:

```bat
setup-dev.bat
```

This sets up the app and lightweight ML environment. To reproduce detector
training on a CUDA GPU, install the pinned GPU packages into the separate ML
environment:

```bat
ml\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
ml\.venv\Scripts\python.exe -m pip install -e "ml[detector,test,evaluation]"
```

The recorded training machine used an NVIDIA RTX 3060, CUDA 12.4,
PyTorch 2.6.0 and Ultralytics 8.4.245. Its 640px, batch-16 training run took
about 35 seconds per epoch after startup. A run that reaches the 100-epoch cap
can take roughly an hour plus the final test; early stopping can shorten it.
Memory, cache availability and GPU load change that time. The API uses its own
environment; do not install these GPU dependencies into `services/api/.venv`.

Verify the dataset and source files:

```powershell
$env:PYTHONPATH = "$PWD\ml\src"
ml\.venv\Scripts\python.exe -B scripts\dental\build_dental_v2_1.py --verify
ml\.venv\Scripts\python.exe -B scripts\dental\verify_dental_source_inputs.py --export data\detection\dental_canonical_v2_1\export.json
```

The first command must pass before training or evaluation. The second currently
exits with code 2 because the recorded visual-triage hash does not match; this
is a known reconstruction blocker, not a V2.1 export-lock failure. Follow the
[dataset acquisition guide](../data/DATASET_ACQUISITION.md) for the source
pages and access restrictions. Do not change the expected hash to silence it.

## Train and evaluate

The current champion recipe is in
[`ml/configs/dental_v2_1_champion_final.yaml`](../../ml/configs/dental_v2_1_champion_final.yaml).
The runner records the recipe, seed, dataset and code digests and does not use
the test split. For a new run, first use a new session directory and run the
preflight command. Then remove `--preflight-only` and use the same command:

```powershell
$env:PYTHONPATH = "$PWD\ml\src"
ml\.venv\Scripts\python.exe scripts\dental\run_v2_yolo_challenges.py --plan ml\configs\dental_v2_1_champion_final.yaml --session ml\runs\detection\new_v2_1_champion_run --device 0 --preflight-only
ml\.venv\Scripts\python.exe scripts\dental\run_v2_yolo_challenges.py --plan ml\configs\dental_v2_1_champion_final.yaml --session ml\runs\detection\new_v2_1_champion_run --device 0
```

After training, choose the best checkpoint by validation fitness. Run
validation metrics as needed. Once the checkpoint is fixed, use a new output
directory for its test report:

```powershell
ml\.venv\Scripts\python.exe -m aidl_ml.detection.evaluate --checkpoint ml\runs\detection\new_v2_1_champion_run\runs\final-exact-dfl-mosaic_s42\weights\best.pt --data data\detection\dental_canonical_v2_1\dataset.yaml --split test --confirm-final-test --by-source --output ml\runs\detection\new_v2_1_champion_run\final_test --device 0
```

The evaluator verifies the checkpoint sidecar and V2.1 lock. Keep validation
and test outputs separate. Do not select a confidence threshold or model from
the final test output. The completed run's compact metrics are in
  [final V2.1 run report](results/dental_v2_1_final_champion/README.md).
The test has 355 images and 1,189 boxes. Image F1 is 0.800 when negatives are
limited to the 36 complete normal controls; it is 0.718 if every unlabelled
condition is assumed absent. These scores answer different questions. The
second can count a real but unrecorded condition as a false alarm.

The report needed two evaluator fixes after training: the training process hit
an old checkpoint-provenance import after saving valid weights; a later report
attempt exposed a missing policy import and healthy-control images being
reported as box sources. The saved checkpoint was verified, then the identical
model and test split were rerun to complete the report. No model or threshold
was selected from those test results. The final report records the exact
corrections and artifact hashes.

## Use Scan

The API looks for `ml/checkpoints/toothpic_detector/best.pt` and the matching
`best.provenance.json` sidecar by default. Copy both files there only after the
group has chosen a local model and agreed where its weights will live. Or set
`TOOTHPIC_DETECTOR_CHECKPOINT` to the local checkpoint path; the sidecar must
sit beside it. Set `TOOTHPIC_ML_PYTHON` if the ML interpreter is elsewhere.
`TOOTHPIC_DETECTOR_DEVICE` defaults to `cpu`; set it to `0` for CUDA.

Start the app with `start-dev.bat`. The Scan route is in the web app, the API
adapter is `services/api/app/dental/screening.py`, and the inference worker is
`ml/src/aidl_ml/detection/worker.py`. The model emits six findings classes;
the worker now maps them by the checkpoint's numeric output positions. Scores
are uncalibrated, and no boxes does not mean that the image is healthy. The
feature is experimental and has no independent clinical validation.

## Research and code map

| Work | Main location | What it owns |
| --- | --- | --- |
| Dataset acquisition and policy | `docs/data/`, `scripts/build_dental_dataset.py`, `scripts/dental/build_dental_v2_1.py` | Source records, filtered manifests, locks and YOLO export |
| Shared detector code | `ml/src/aidl_ml/detection/` | Dataset validation, training, loss, evaluation, checkpoint provenance and inference |
| Run plans and recipes | `ml/configs/`, `scripts/dental/run_v2_yolo_challenges.py` | Controlled training settings and resumable experiment records |
| Tracked compact results | `ml/results/`, `docs/ml/results/` | Shareable tables and summaries; full run logs and weights remain local |
| App integration | `services/api/app/dental/`, `apps/web/src/features/home/` | Separate-process Scan inference and user-facing camera flow |
| Earlier experiments | `docs/archive/`, `docs/ml/`, `ml/notebooks/` | Historical methods and outcomes; check dataset versions before comparing |

For a new experiment, copy the current champion recipe, change one named
variable, retain the same dataset lock and test boundary, and record the
results and configuration. Do not edit historical summaries to imply that an
old experiment used V2.1. Keep source archives and image-level prediction
exports out of Git.

## Claim and evidence map

| Claim | Evidence |
| --- | --- |
| V2.1 has 3,589 images and removes 1,720 teacher boxes | `data/detection/dental_canonical_v2_1/dataset_lock.json` (local), `docs/data/DENTAL_CANONICAL_V2_1.md` |
| The V2.1 export currently passes its lock | `scripts/dental/build_dental_v2_1.py --verify` output and `test_dental_freeze.py` |
| One source input does not match its historical hash | `scripts/dental/verify_dental_source_inputs.py` output, summarized in `docs/data/DATASET_ACQUISITION.md` |
| Exact DFL plus mosaic is the best-supported general recipe | `ml/results/dental_v2_1_appearance_augmentation/run_summary.md`, `ml/results/dental_v2_1_p2_small_box_head_confirmation/run_summary.md`, `ml/results/dental_v2_1_zoom_placement_confirmation/run_summary.md`, and `docs/research/CHRONOLOGY_AND_EXPERIMENT_REGISTRY.md` |
| V1, V2 and V2.1 model scores are not directly interchangeable | Their distinct dataset locks and the research chronology |
| AI work was directed and checked by a developer | Available conversation requests, Git commits, experiment configs and the attributed records in `docs/research/DECISIONS_AND_AI_ORCHESTRATION.md`; complete chat history is not stored in Git |

## Limits and remaining work

The current labels can omit a real condition, and different datasets draw
boxes around different amounts of tooth or gum. A photo grouping cannot prove
patient independence. Plaque is absent. Some source archives require accounts
or have unclear reuse terms. The tracked run summary does not replace the full
local logs. The final V2.1 model result and checkpoint hash are in the
[run report](results/dental_v2_1_final_champion/README.md). The data and model
weights still need an approved shared location for independent reproduction.
