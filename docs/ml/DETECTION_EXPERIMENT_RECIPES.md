# Detection experiment recipes

Training plans should name a recipe and list only the changes being tested.
Check the [detection experiment index](DETECTION_EXPERIMENT_INDEX.md) before
starting a run, then record its dataset manifest, resolved recipe, seed,
comparable metrics and decision there when it finishes.
Shared settings live in [`ml/configs/detection_recipes.yaml`](../../ml/configs/detection_recipes.yaml)
and are resolved by [`experiment_recipes.py`](../../ml/src/aidl_ml/detection/experiment_recipes.py).
The runner writes the resolved recipe, its SHA-256, the recipe-catalog SHA-256,
dataset manifest digest, model digest, seed and environment into each session.
Each YOLO run also records the recipe snapshot and the effective Ultralytics
arguments in `experiment.json`.

## Current profiles

| Profile | Use | Key settings |
|---|---|---|
| `v2_champion_mosaic_100ep` | Promoted V2 final run | YOLO11s, 640px, batch 16, AdamW, lr 0.001, cross-class closed-world negatives, mosaic 0.25, close mosaic for final 5 epochs, 100 epoch cap, minimum 50, patience 20 |
| `v2_champion_mosaic_20ep` | Short ablations on the promoted recipe | Same optimizer, augmentation and mosaic settings; 20 epoch cap, no early-stop minimum |
| `v2_round2_control_20ep` | Historical no-mosaic fixed control | Champion screening schedule with mosaic disabled |
| `v2_round2_cosine_20ep` | Historical cosine/no-mosaic screen | Historical control plus cosine learning-rate decay |
| `v2_1_soft_dfl_mosaic_20ep` | Current V2.1 DFL ablation | Promoted mosaic screening recipe; exact DFL, sigma 0.5, sigma 1.0 arms |

The recipe also owns the geometric and photometric training augmentation values
(translation, scale, flips, perspective, color changes, mosaic, mixup and
copy-paste). This prevents a plan from looking matched while the actual
augmentation is hiding in a Python default.

## Running a matched V2.1 soft-DFL screen

The old V2.1 DFL screen used cosine decay and no mosaic. Those results remain
valid for comparisons inside that screen, but are not a comparison against the
promoted V2 mosaic model. The new plan fixes that mismatch: all three arms use
the same pseudo-free V2.1 data, initialization, seed, batch, image size,
optimizer, closed-world scope and mosaic schedule. Only `soft_dfl_sigma`
changes. Validation selects the arm; the test split is not used.

From the repository root in PowerShell:

```powershell
$env:PYTHONPATH = "$PWD\ml\src"
ml\.venv\Scripts\python.exe -u scripts\dental\run_v2_yolo_challenges.py `
  --plan ml\configs\dental_v2_1_soft_dfl.yaml `
  --session ml\runs\detection\v2_1_soft_dfl_mosaic_s42 `
  --device 0 --seed 42
```

`--batch` can override the recipe, but the effective batch is written into the
resolved arm recipe and changes its recipe digest. Existing session folders
cannot silently resume after plan, code, model, dataset or recipe-catalog
changes.

## Keeping results

Local sessions contain checkpoints, logs and validation visuals and stay out of
Git. Export only metadata, per-class validation metrics and epoch histories:

```powershell
ml\.venv\Scripts\python.exe -B scripts\dental\export_v2_yolo_run_records.py `
  --session ml\runs\detection\v2_1_soft_dfl_mosaic_s42 `
  --output ml\results\dental_v2_1_soft_dfl_mosaic
```

That existing exporter is reusable for future sessions. The shareable bundle
contains no checkpoints, source photographs, predictions or contact sheets.

## Queued V2.1 loss and domain study

[`dental_v2_1_next_study.yaml`](../../ml/configs/dental_v2_1_next_study.yaml)
queues seven one-method arms after the matched soft-DFL screen. Rank order is
Quality Focal Loss, WIoU v3, stochastic CLAHE, deterministic end-to-end CLAHE,
Varifocal Loss, mild MixStyle, then stronger MixStyle. All use the same V2.1
split, initial weights and 20-epoch mosaic recipe. The queue is intentionally
runnable: each method hook is implemented, and the runner fails closed on unsupported settings.

The recipe contract is explicit and fail-closed: 640px, batch 16, AdamW,
cosine decay off, mosaic 0.25, mosaic closed for the last five epochs, and
exact DFL. Every screen challenger changes only its named method from that
control. A promising or close screen gets three paired 20-epoch runs at seeds
42, 43 and 44. Promotion uses the
paired mean and sample standard deviation plus per-class results. If a
challenger is promoted, the next ranked challenger is tested against that
promoted recipe with only its own method added. After the champion is confirmed,
run one final 100-epoch recipe (minimum 50, patience 20) with the same mosaic
contract. We do not spend three 100-epoch runs on every idea.

Every arm must preserve its resolved config and hash, parent recipe and hash,
dataset manifest hash, starting-weight hash, code revision, seed, effective
training settings, per-class results and checkpoint hash. Promotion decisions
go to an append-only ledger with the compared parent and challenger hashes,
seed-level deltas, mean, standard deviation, decision and reason. This keeps
the losing configurations inspectable and makes the active winner reproducible.

The CLAHE arms answer different questions. Deterministic CLAHE is preprocessing,
so validation, test and deployed inference must receive the exact same transform
as training. Stochastic CLAHE is augmentation, so it is sampled only during
training and evaluation/inference stay raw. Mixing those contracts would make
the scores meaningless.

MixStyle has two separate strengths: mild uses probability 0.25, beta alpha
0.1, and one early backbone stage; strong uses probability 0.5, beta alpha
0.3, and two early stages. The released MixStyle implementation describes
probabilistic mixing of feature means and variances and recommends applying it
in early rather than final layers. Its common reference setting is p=0.5,
alpha=0.1. The mild/strong pair deliberately brackets that setting rather than
pretending a single arbitrary strength is definitive. The correct MixStyle
paper is [arXiv:2104.02008](https://arxiv.org/abs/2104.02008) and the
[authors' released implementation](https://github.com/KaiyangZhou/mixstyle-release).
The similarly numbered arXiv:2104.00680 is LoFTR, not MixStyle.

WIoU v3 changes regression weighting between samples; its moving loss state
must survive checkpoints and resume. QFL and VFL are separate classification
arms, each fed the existing task-aligned assignment quality targets. They must
retain V2.1's known-negative coverage masks and leave matching, box regression
and DFL unchanged. This distinction matters because the current YOLO11 loss
already trains against soft task-aligned classification targets; these are
specific loss-formula comparisons, not a switch from binary labels to quality
labels.

Each arm first gets a matched 20-epoch screen. Promising or close arms need
three matched 20-epoch seed pairs before promotion. Do not run the test split for
selection. No combinations are in the initial screen; a follow-up interaction
is allowed only after an individual method has survived confirmation.
