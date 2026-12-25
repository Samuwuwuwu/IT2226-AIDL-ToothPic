# V2 detector challenge plan

This file defines the V2 detector ablation protocol and its runner.

The versioned arm list and required run-record fields are in
[`ml/configs/dental_v2_challenges.yaml`](../../ml/configs/dental_v2_challenges.yaml).
The active detector has six classes. Plaque is unsupported because the locked
V2 dataset has no positive plaque examples; the application can retain its
seven-condition interface and report plaque as unsupported.

## Champion and challenger sequence

Start with the six-class baseline at 640px, batch 8, seed 42 and 10 epochs.
Each challenger inherits the current champion's settings and changes exactly
one item. A challenger that wins on validation becomes the parent for the next
arm. Otherwise, keep the existing champion. Shear and 960px input are excluded.

The order is cross-class negative supervision, family-balanced sampling,
CLAHE, illumination normalization, perspective warp, box-loss emphasis,
DFL-loss emphasis, and a 50-epoch maximum with early stopping. The first eight
arms are matched 10-epoch screens; the final arm compares the champion recipe
at 50 epochs. CLAHE and illumination normalization are separate challengers.
Perspective and shear are not bundled; shear is removed from this plan.

The family sampler counts each photo family once as an independent example.
Repeated training presentations use fresh on-the-fly transforms; they do not
create saved copies or inflate the family count. Source/class box removal is
not part of this plan because no automatic geometry repair has been established.

## Comparison rules

Use validation box mAP50-95 as the primary score. A challenger must improve by
at least 0.01 to advance the one-seed screen; smaller differences are treated
as noise for now. Record per-class AP,
precision/recall, known-negative false alarms and false-positive/false-negative
contact sheets. Image-presence F1 is supplementary. The test split is not used
to select settings and is evaluated once after champion selection.

Seed 42 screens each challenger. A promising or close result must be confirmed
with seeds 42, 43 and 44 before promotion. If the three-seed results are close,
keep the simpler existing champion. Every run record must include code and
dataset hashes, full arguments, environment, timing, best epoch, metrics and
the promotion decision.

## Run the screen

The runner uses one persistent session directory. It writes each run's generated
six-class YAML view, command, log, validation score, per-class metrics, known
negative counts and champion error sheets to an atomic `session.json` ledger.
On restart, it checks the plan, code, V2 manifest and initial checkpoint hashes,
then resumes the interrupted arm from `last.pt`. Failed challengers are recorded
and the current champion continues. The runner
never evaluates the test split. It creates no new dataset export; six-class
views reference the locked V2 images, labels and family split.

```powershell
$env:PYTHONPATH = "$PWD\ml\src"
ml\.venv\Scripts\python.exe scripts\dental\run_v2_yolo_challenges.py `
  --session ml\runs\detection\v2_yolo_challenges_night1 --device 0 --seed 42 --batch 8
```

The baseline and ordinary challenger arms use 10 epochs; the `longer-training`
arm uses 50. A 50-epoch V2 run previously took about 96 minutes on the RTX 3060,
so the matched short screens should finish in a few hours. The final winner is
provisional until the planned three-seed, 50-epoch confirmation is run.
