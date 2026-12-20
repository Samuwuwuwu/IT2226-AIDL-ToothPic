# School teacher and pseudo-label pipeline

The completed run's shareable aggregates and provenance are in
[school teacher results](../../ml/results/school_teacher_full_v1/README.md).

The local pipeline reads every supported image in `data/dataset.zip` in sorted
path order. It keeps the source path, original folder label, canonical image
label, split if present, dimensions and SHA-256. IDs are derived from the source
name and relative path. The archive has no verified box labels or known split.
Normal and hypodontia images pass through both models like every other image.
Folder labels never select detector classes or determine pseudo-label acceptance.

## Windows commands

Run from the repository root in Command Prompt. Set up the ML environment and
local teacher assets as described in [the ML guide](../../ml/README.md) and
[the HI BOGI evaluation](HIBOGI_TEACHER_EVALUATION.md). The pipeline requires the
local ToothVLM checkpoint and source trees used by the pilot, a working PyTorch
installation, and Ollama with the vision model installed and serving on
`127.0.0.1:11434`.

~~~bat
setup-dev.bat
ollama list
ml\.venv\Scripts\python.exe scripts\run_school_teacher_resilient.py --smoke --output data\annotations\school_teacher_smoke
ml\.venv\Scripts\python.exe scripts\run_school_teacher_resilient.py --output data\annotations\school_teacher_full_v1
~~~

If Ollama is not running, start `ollama serve` in a separate terminal. The smoke
run selects the first image per source label and performs real inference. Use a
different output directory for the full run. GPU memory and runtime depend on
the machine. The full run can take many hours.

Resume after interruption with the same settings and policy.

~~~bat
ml\.venv\Scripts\python.exe scripts\run_school_teacher_resilient.py --resume --output data\annotations\school_teacher_full_v1
~~~

Stages can be run separately. Start a new run with one stage, then use
`--resume` for the others. Complete ToothVLM before consistency.

~~~bat
ml\.venv\Scripts\python.exe scripts\run_school_teacher_resilient.py --stage toothvlm --output data\annotations\school_teacher_staged
ml\.venv\Scripts\python.exe scripts\run_school_teacher_resilient.py --stage consistency --resume --output data\annotations\school_teacher_staged
ml\.venv\Scripts\python.exe scripts\run_school_teacher_resilient.py --stage qwen --resume --output data\annotations\school_teacher_staged
ml\.venv\Scripts\python.exe scripts\run_school_teacher_resilient.py --stage report --resume --output data\annotations\school_teacher_staged
~~~

Use `--device cpu` for CPU ToothVLM inference or `--model NAME` for another
installed Ollama vision model. Keep these settings unchanged on resume. For
custom thresholds, copy `ml/configs/annotation/school_pseudo_policy.json` and
pass `--policy PATH` on every command. Start a new run after changing settings.

## Outputs and recovery

All outputs live under gitignored `data/`. The run records the archive and image
hashes, model digests, source hashes, prompts, configuration and per-image
timing. `toothvlm.jsonl` retains the adapter's proposals at scores of 0.10 and
above in source pixel coordinates. The adapter clips boxes to the image and
maps its four classes. `qwen.jsonl` retains status, anatomy, issues and reason
separately. `consistency.jsonl` retains transformed predictions for images
with uncertain proposals. The streams are append-only for complete records.
An interrupted final partial line is truncated on resume. Checkpoints follow
each durable record. A process lock prevents concurrent writers. Resume checks
the manifest, input, configuration, model digests and completed stream prefix.
Use a new directory if validation fails.

The resilient entry point retries invalid Qwen JSON with token budgets of 512
and 768 after the initial 180-token attempt. If only the final reason is
truncated and all preceding fields validate, it preserves the raw response and
marks the result uncertain. Such a result cannot pass the default media gate.
Each new result records the options used. When resuming an original run with the same Qwen configuration,
the original config and prefix count are preserved in the recovery files.
The existing valid results remain unchanged. If all format attempts fail, the
run stops at that image for inspection or a later resume.

Open `final/index.html` for paginated contact sheets with 0.40 display boxes.
`final/joined.jsonl` includes all images, raw outputs and per-proposal acceptance
decisions. `final/review_queue.jsonl` ranks cases for optional inspection.
`final/summary.json` contains source-class quality, detection and acceptance
counts. `final/pseudo_labels.jsonl` contains accepted proposals only, with
their image paths and hashes. Final artifacts are published together after
both models and consistency have finished.

## Automated selection

The policy uses Qwen status and blocked media issues as an image-level gate.
Each proposal must pass its class threshold and geometry checks for finite,
in-bounds coordinates, minimum size, area fraction and aspect ratio. Proposals
within the configured margin of their class threshold require same-class
matches under a horizontal flip and a brightness/contrast adjustment. Matching
uses one-to-one IoU. Same-class duplicate boxes are suppressed by score.
Higher-scoring proposals outside the margin still require media and geometry
checks. Scores and defaults are uncalibrated heuristics. The policy does not
establish clinical accuracy.

No images are deleted or relabeled. An image with no accepted boxes remains
in the manifest and joined results. It is not a verified negative. Pseudo-labels
are unreviewed training candidates, never ground truth. The six-class CNN
continues to use its original image-level data and split protocol. A detection
student needs its own box-based dataset and evaluation plan. Missing pseudo
boxes can represent missed findings, so account for incomplete labels before
training a detector. Do not use the unsplit archive as held-out evaluation.

## Tests

~~~bat
set PYTHONPATH=ml\src
ml\.venv\Scripts\python.exe -m pytest ml\tests\test_school_teacher_pipeline.py -q
~~~

The automated tests use synthetic images and fake predictions. The live smoke
command above additionally exercises the local checkpoint and Ollama.

