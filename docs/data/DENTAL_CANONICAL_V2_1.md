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

The V2.1 exact-loss baseline scored 0.2673 validation mAP50-95 in one 20-epoch
seed-42 screen. Gaussian-softened DFL edge targets at 0.5 and 1.0 bins scored
0.2813 and 0.2845. This is promising but single-seed evidence, not a promoted
checkpoint. The test set remains untouched. See
[`V2.1 soft box results`](../../ml/results/dental_v2_1_soft_box/README.md) for
per-class metrics, visual findings and research references.
