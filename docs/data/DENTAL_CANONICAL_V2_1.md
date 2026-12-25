# ToothPic V2.1 dataset

ToothPic V2.1 is the V2 photo-family split with **all school-teacher boxes
removed**. It is the current training dataset policy for experiments that
should not use teacher pseudo-labels. The frozen V2 export remains unchanged
for historical comparisons.

The V2.1 build removes 1,720 active teacher boxes and omits 15 training images
that had no native annotations after removal. It retains native source boxes on
148 affected training images. The resulting split has 2,880 training, 354
validation and 355 test images. Validation and test targets are unchanged from
V2, and the test split is not used for model selection.

## Build and verify

The dataset files are local-only. From the repository root:

```powershell
$env:PYTHONPATH = "$PWD\ml\src"
ml\.venv\Scripts\python.exe -B scripts\dental\build_dental_v2_1.py
ml\.venv\Scripts\python.exe -B scripts\dental\build_dental_v2_1.py --verify
```

The builder refuses to replace an existing V2.1 export. Remove or archive the
local destination deliberately before rebuilding. Images and YOLO labels are
materialized under `data/detection/dental_canonical_v2_1/`; nothing from that
directory is committed. The portable dataset lock is
[`dental_canonical_v2_1.lock.json`](dental_canonical_v2_1.lock.json).

The V2.1 manifest is derived from the locked V2 export. It keeps the same
family IDs, split assignments, original raster choices and source-native
annotations. Teacher evidence is removed from the active annotation list. A
row with no remaining native annotation is omitted rather than silently
turning a disease-folder pseudo-positive into an all-zero negative.

Training uses the six supported classes. Plaque remains absent because V2 has
no positive plaque supervision. Use the V2 partial-label trainer; the training
policy and the six-class application output are separate from the seven-name
V2 export interface.

## Soft box supervision screen

The first V2.1 exact-loss and soft-DFL screen scored 0.2673, 0.2813 and 0.2845
validation mAP50-95 for exact, 0.5-bin and 1.0-bin DFL. Those arms were matched
to each other but used cosine decay without mosaic. They are not recipe-matched
to the promoted V2 model, which used non-cosine AdamW with mosaic 0.25. The old
results remain in
[`V2.1 soft box results`](../../ml/results/dental_v2_1_soft_box/README.md).

A new matched screen uses the promoted mosaic recipe for the exact and both
soft-DFL arms; only the DFL sigma changes. Its plan and run records are tracked
separately. See the
[`detection experiment recipe guide`](../ml/DETECTION_EXPERIMENT_RECIPES.md)
for the profiles, runner and reusable export command. Neither screen uses the
test split for selection.
