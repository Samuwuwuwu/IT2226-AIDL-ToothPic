# V2.1 seed-42 objective and domain screen: interpretation

The screen used the frozen pseudo-free V2.1 validation population (354 images,
1,077 boxes), 640px input, batch 16, AdamW, exact DFL, and the promoted mosaic
recipe. It did not evaluate the test split.

| Arm | AP50-95 | Delta vs control | Decision |
|---|---:|---:|---|
| Exact DFL mosaic control | 0.29496 | 0.00000 | Reference |
| Quality Focal Loss | 0.24814 | -0.04682 | Reject this screen |
| WIoU v3, first implementation | 0.16706 | -0.12790 | **Invalid implementation result; do not interpret as a WIoU comparison** |
| Stochastic CLAHE, training only | 0.28091 | -0.01405 | Below control; inspect paired class behavior before any further spend |
| Deterministic CLAHE, end to end | 0.26597 | -0.02899 | Reject this screen |
| Varifocal Loss | 0.23766 | -0.05730 | Reject this screen |
| Mild MixStyle | 0.29297 | -0.00199 | Near tie; confirm with matched seeds |
| Strong MixStyle | 0.28275 | -0.01221 | Below control |

## Wise-IoU v3 implementation and effect

The earlier WIoU run was invalid: its overlap loss had shape `[N]`, while
Ultralytics `BboxLoss.forward` multiplies by assignment weights shaped `[N, 1]`.
That silently broadcast to `[N, N]`. `WiseIoUBboxLoss._iou_and_dist` now adds
the singleton column dimension, so the inherited loss reduces one overlap per
positive anchor.

The corrected implementation in `ml/src/aidl_ml/detection/partial.py` matches
the [authors' WIoU v3 implementation](https://github.com/Instinct323/Wise-IoU/blob/v2/iou.py)
and [paper](https://arxiv.org/abs/2301.10051): `WiseIoUv3.forward` computes
`1-IoU`, updates the detached running mean with momentum 0.01, calculates the
detached outlier ratio, applies the non-monotonic gain, and multiplies by the
center-distance attention term. Its saved `iou_mean` is finite and tracks
0.43750, 0.28418, and 0.24072 at epochs 1, 10, and 20. Its gradient still
passes through the IoU loss and center-distance term; only the relative gain
and enclosing diagonal are detached. A direct same-prediction check produced
finite gradients.

The other YOLO pieces did not move: `ScopeLoss` inherits the same task-aligned
assigner, `WiseIoUBboxLoss` inherits exact `DFLoss`, the DFL gain stays 1.5,
and Ultralytics applies the same `target_scores_sum` denominator and box gain
7.5. However, WIoU does not preserve CIoU's actual box-loss scale. On the same
16 training images / 65 ground-truth boxes and same model predictions, the
WIoU-to-CIoU box-loss ratios were 0.747, 0.785, and 0.805 at the saved epoch
1, 10, and 20 checkpoints. At epoch 20, the box-only output-gradient norm was
0.669 of CIoU. That's a real recipe interaction, not a broken denominator.

A separate train-only focusing diagnostic used a 72-image deterministic
class-stratified union (14-20 positive images per class), 300 boxes, and 2,814
positive task-aligned anchors.
The WIoU gain median was 0.903 (p10 0.513, p90 1.068); 34.6% of anchors were
below 0.8 and 31.6% were above 1. The class pattern was not uniform: median
gain was 0.696 for caries and 0.720 for calculus, with 63.9% and 62.2% of
their anchors below 0.8. The other classes had median gains 0.953-1.007. This
is consistent with the corrected one-seed AP changes, but does not prove the
mechanism caused them.

The checkpoint-scale values and classwise gain statistics are in
[`wiou_loss_scale_diagnostic.csv`](wiou_loss_scale_diagnostic.csv) and
[`wiou_focus_gain_by_class.csv`](wiou_focus_gain_by_class.csv).

At 20 epochs, WIoU scored 0.28793 mAP50-95 versus 0.29496 for the matched
control. Its class deltas were caries -0.0043, calculus -0.0116, hypodontia
+0.0010, ulcer +0.0005, discoloration -0.0295, and gingivitis -0.0052. The
curve rose normally from 0.042 at epoch 1 to 0.288 at epoch 20; there was no
localization collapse. The score is close enough to require matched-seed
confirmation before rejecting WIoU, but it has no one-seed promotion signal.

The fixed-threshold image-presence macro F1 at confidence 0.25 moved in the
opposite direction: control 0.6967, WIoU 0.7052, box-guided zoom 0.7067, and
mild MixStyle 0.7063. That does not make those recipes detector winners. The
same six-class population shows tradeoffs: WIoU lost 0.046 caries F1 while
gaining 0.034 gingivitis and 0.094 hypodontia; zoom and MixStyle gained about
0.05 discoloration F1 and 0.03-0.04 hypodontia F1 while losing 0.027-0.033
caries F1. The image-level counts are useful secondary evidence, but the
localization promotion metric remains box AP50-95.

## First size-weight run was an identity arm

The first `capped-box-size-weight` run saved the size-weight flag but its
training metrics and all model tensors were bit-for-bit identical to the
control. The reason is concrete: `get_assigned_targets_and_loss` passes
`target_bboxes / stride_tensor` into `BboxLoss`, so the boxes in
`SizeWeightedBboxLoss.forward` are in feature-grid units. The first
implementation divided their grid-area by full pixel image area. Almost every
box therefore hit the 2x cap; the per-batch mean normalization then canceled
that common factor back to 1. Only 14 of 9,060 training boxes exceed the
0.618-image-area threshold at stride 8 that could avoid the cap; at strides
16 and 32 all boxes cap.

The current implementation restores image-space area with `stride ** 2`
before dividing by `imgsz[0] * imgsz[1]`. On the same 16-image / 65-box
training batch and same predictions, the corrected size loss changed box loss
from 1.331816 to 1.337896 and exact-DFL loss from 1.297246 to 1.250650; class
loss stayed 1.090129. The old arm is not evidence against size weighting and
must remain marked invalid.

The corrected global reference also has a class-level consequence worth
watching. In the 9,060 training boxes, the median normalized area is 1.931%.
Before per-batch mean normalization, 2,475 boxes reach the 0.5 lower cap and
2,628 reach the 2.0 upper cap. Ulcer boxes have median area 0.431% and median
raw factor 2.0, while gingivitis boxes have median area 3.438% and median
factor 0.562. So this is a genuine small-box weighting policy, but it also
pushes localization emphasis toward ulcer and away from gingivitis. The fixed
screen will show whether that trade is useful.

The pre-normalization factor distribution is in
[`size_weight_expected_distribution.csv`](size_weight_expected_distribution.csv).

### Correction: the full size-weight training screen was still a no-op under AMP

The stride-unit correction above was necessary but not sufficient. A live
forward trace through 180 training batches found that the loss receives
`imgsz` in float16 under AMP. Multiplying 640 by 640 in float16 overflows to
infinity, so every computed area fraction became the `1e-8` floor, every raw
weight became 2.0, and per-batch normalization canceled that common factor to
1.0. The old full size-weight checkpoints therefore did not test size
weighting at all; their identical tensors were a real implementation failure,
not evidence that the idea is useless.

`SizeWeightedBboxLoss` now performs box-area and image-area arithmetic in
float32, then casts the bounded factors back for the inherited loss. It also
clips after mean normalization, so the final per-anchor factors actually stay
inside the declared 0.5-2.0 range. The repaired live trace reached 60/60
nontrivial training batches: the first batch ranged from 0.5 to 2.0 before
normalization, and its final bounded factors ranged from 0.5 to 1.30 with
standard deviation 0.34. This verifies that the AMP bug is fixed at runtime;
it does not yet establish a model-performance gain. The corrected 20-epoch
screen is tracked separately in
[`dental_v2_1_size_weight_amp_safe.yaml`](../../configs/dental_v2_1_size_weight_amp_safe.yaml).

## Mild MixStyle class tradeoff

| Class | Control AP50-95 | Mild MixStyle AP50-95 | Delta |
|---|---:|---:|---:|
| Caries | 0.4498 | 0.4448 | -0.0050 |
| Calculus | 0.4622 | 0.4432 | -0.0191 |
| Hypodontia | 0.0880 | 0.1294 | +0.0414 |
| Mouth ulcer | 0.2351 | 0.2397 | +0.0046 |
| Tooth discoloration | 0.2966 | 0.2584 | -0.0382 |
| Gingivitis | 0.2363 | 0.2310 | -0.0053 |

The overall near-tie hides a useful but potentially costly tradeoff. Keep mild
MixStyle only as a paired-seed challenger; do not promote from seed 42.

## Ground-truth box-size distribution

Areas are normalized to image area. The first table describes validation
labels; the second evaluates the frozen control checkpoint in four independent
size bins. For a given bin, same-class predictions that match a ground-truth
box in another size bin are ignored instead of being counted as false
positives. Counts under 30 should be read as noisy diagnostics, not precise
class estimates.

| Class | Boxes | Median area | Under 0.5% | Under 1% |
|---|---:|---:|---:|---:|
| Caries | 124 | 2.500% | 4.0% | 20.2% |
| Calculus | 247 | 2.193% | 4.5% | 13.4% |
| Hypodontia | 28 | 1.793% | 0.0% | 10.7% |
| Mouth ulcer | 245 | 0.436% | 55.5% | 70.6% |
| Tooth discoloration | 149 | 2.577% | 2.0% | 10.1% |
| Gingivitis | 284 | 3.552% | 17.6% | 26.4% |

This makes size weighting most consequential for ulcers, not uniformly across
classes. The proposed experiment caps the multiplier at 2x and normalizes its
weighted mean to 1 so it does not silently increase the overall localization
loss scale.

| Class | <0.5% (n / AP50-95) | 0.5-1% (n / AP50-95) | 1-5% (n / AP50-95) | >=5% (n / AP50-95) |
|---|---:|---:|---:|---:|
| Caries | 5 / 0.070 | 20 / 0.146 | 61 / 0.272 | 38 / 0.525 |
| Calculus | 11 / 0.029 | 22 / 0.114 | 167 / 0.467 | 47 / 0.094 |
| Hypodontia | 0 / n/a | 3 / 0.000 | 21 / 0.089 | 4 / 0.072 |
| Mouth ulcer | 136 / 0.106 | 37 / 0.113 | 55 / 0.295 | 17 / 0.267 |
| Tooth discoloration | 3 / 0.001 | 12 / 0.035 | 114 / 0.241 | 20 / 0.390 |
| Gingivitis | 50 / 0.006 | 25 / 0.005 | 102 / 0.130 | 107 / 0.333 |

This is the useful signal behind the small-box experiment: ulcer performance
falls to about 0.11 AP50-95 for boxes under 1% of the image, and gingivitis is
near zero there despite much better scores for larger regions. Caries and
calculus show the same direction at the smallest sizes. The size-weight arm is
therefore aimed at measured weak bins; it is still capped because increasing
the influence of tiny boxes can also magnify annotation noise.

## Next queue

The first seed-42 screen completed with a fresh exact-DFL mosaic control and
four isolated challengers. None cleared the +0.01 promotion threshold. Mild
MixStyle, box-guided zoom and unscaled WIoU are close enough, and/or have class
effects large enough, to justify matched seeds after the corrected size and
scale checks.

The next seed-42 screen uses the same frozen validation population and tests
two targeted corrections: pixel-area-correct capped size weighting, and WIoU
with box gain 9.6. The latter comes from the observed 0.75-0.80 WIoU/CIoU loss
ratio; it asks whether the unscaled WIoU result was mostly an aggregate
regression-scale penalty. These are separate arms against a fresh control.

After the screens, only close or useful challengers receive matched 20-epoch
seed confirmation. A validation-only native tiling comparison (2,048 and 1,280
source-pixel tiles) will check whether high-resolution V2.1 photos lose lesion
detail when resized to 640. The test split stays untouched until one final
recipe is selected; then it gets one evaluation. No three-seed 100-epoch grid.

## WIoU implementation audit and decision

The WIoU code was checked against the [paper](https://arxiv.org/abs/2301.10051)
and the [authors' reference implementation](https://github.com/Instinct323/Wise-IoU/blob/v2/iou.py).
The implementation uses `1 - IoU` as the base loss, updates the EMA from the
detached mean loss with momentum 0.01, forms the detached outlier degree
`beta = loss / iou_mean`, applies `beta / (delta * alpha ** (beta - delta))`,
and multiplies by the WIoU-v1 distance-attention term. The enclosing-box
diagonal is detached; the prediction-dependent IoU and center-distance terms
remain connected to autograd. This is the reference WIoU-v3 mechanism, not a
custom substitute.

The wrapper also passes an `[N, 1]` overlap tensor to Ultralytics' inherited
`BboxLoss` reduction, avoiding the earlier `[N]` by `[N, 1]` broadcast bug.
The task-aligned assigner and target-score denominator are unchanged, and the
inherited DFL loss is unchanged. A focused integration check on the installed
Ultralytics loss produced finite, nonzero box gradients; the WIoU arm's DFL
output was exactly equal to the CIoU arm's DFL output for identical inputs.
The EMA buffer is registered in the loss module state and has no gradient.

The corrected WIoU run did not collapse: validation AP50-95 rose from 0.042
at epoch 1 to 0.288 at epoch 20. Its smaller score against the control was
partly explained by a lower aggregate box-loss scale: WIoU's same-prediction
box loss was 0.75-0.80 of CIoU under the same box gain. Raising the box gain
from 7.5 to 9.6 tested that interaction without changing WIoU's per-example
focusing.

| Arm, seed 42, 20 epochs | Box gain | Val AP50-95 | Delta vs control |
|---|---:|---:|---:|
| Exact DFL + CIoU control | 7.5 | 0.29496 | 0.00000 |
| WIoU v3 + exact DFL | 7.5 | 0.28793 | -0.00703 |
| WIoU v3 + exact DFL, scale adjusted | 9.6 | 0.29371 | -0.00125 |

The scale-adjusted result is effectively a near-tie on one seed, not a
catastrophic failure. It still shows no validation gain to justify replacing
the simpler CIoU recipe. The class trade is also not a broad win: scale-adjusted
WIoU moved AP50-95 by caries -0.0113, calculus +0.0027, hypodontia +0.0396,
mouth ulcer -0.0010, discoloration -0.0383, and gingivitis +0.0008. The
single-seed screen cannot establish that the -0.00125 aggregate gap is real;
the practical decision is that neither corrected WIoU arm supplied a positive
promotion signal, so WIoU is removed from the active challenger queue. The
invalid pre-fix 0.16706 result remains explicitly unusable historical evidence.
The frozen test split was not evaluated.

## Source coverage: what the split can and cannot prove

I counted unique `split_group_id` families per annotation source in the locked
V2.1 provenance. The counts below are source-positive families, not raw images.
The training split contains 2,880 files across 2,784 families; 76 families have
more than one retained image (maximum five). Per-class source annotation counts
also match the final exported YOLO label counts for every training image, so the
source sampler can key its weights to the actual boxes used for training.

| Class | Training families by source | Validation families by source | Test families by source |
|---|---|---|---|
| Caries | Sonata 378 | Sonata 55 | Sonata 57 |
| Calculus | Sonata 351 | Sonata 51 | Sonata 51 |
| Hypodontia | Dental Dataset 299; LnA 53; Hypodontia 11 | Dental Dataset 19 | Dental Dataset 30 |
| Mouth ulcer | AutoOral 253; LESI 194; OralTriD 152 | AutoOral 35; LESI 24; OralTriD 22 | AutoOral 36; LESI 20; OralTriD 20 |
| Tooth discoloration | Oral Diseases 2 205; Sonata 56 | Oral Diseases 2 28; Sonata 7 | Oral Diseases 2 25; Sonata 10 |
| Gingivitis | GingivitisSeg 724; LESI 255 | GingivitisSeg 109; LESI 12 | GingivitisSeg 111; LESI 8 |

This is a material limit on the current claims. Caries and calculus are held out
by family but only within Sonata; hypodontia has multiple training sources but
only Dental Dataset in validation and test. There is no held-source evidence for
those three classes. Discoloration and especially gingivitis have very small
minority-source slices. Ulcer is the only class with reasonably represented
validation and test families from all of its selected sources. The ordinary
test score is still valid for its sampled population; it does not establish
cross-source transfer for classes whose split contains one source.

The visual error banks also need source labels. `write_error_bank` previously
saved contact sheets and aggregate TP/FP/FN but not the source or family beside
each error. It now writes `error_records.jsonl` with the image, source, family,
focused box and same-class predictions, and records source-positive-slice
TP/FP/FN at confidence 0.25 and IoU 0.50. Those slices contain only images with
positive annotations from that source; they are diagnostic views, not held-source
benchmarks and not source-negative evaluation. The shareable result exporter
puts them in `per_source_class_metrics.csv`.

This makes a source-class sampling ablation worth one controlled screen. V2.1
training families are 74/26 GingivitisSeg/LESI for gingivitis, 79/21 Oral
Diseases 2/Sonata for discoloration, and 82/15/3 Dental Dataset/LnA/Hypodontia
for hypodontia. Applying the exact proposed image probabilities (inverse
square-root source-family counts, cap 2.0, then divide each family's weight by
its number of retained images) changes expected class-source draws to about
65/35, 70/30, and 67/27/6 respectively. Ulcer changes only from 42/32/25 to
38/33/29. Caries and calculus are single source in this dataset, so the source
term leaves them unchanged. Families stay the sampling unit, and labels and
splits are untouched. This is a direct test of the user's earlier
source-balanced-training idea against the actual V2.1 population. The
implementation weights family sampling over an epoch; it does not promise that
every mini-batch contains an exact source quota, and it does not assume equal
source exposure is automatically better.

Multi-source detection research treats sources as domains rather than assuming
that putting them in one pool produces transfer; the classic group-DRO work
also warns that worst-group training can fail without appropriate regularization
and evaluation. The proposed sampler is deliberately a small, measurable step,
not a full domain-adaptation method: [multi-source object detection](https://openaccess.thecvf.com/content/ICCV2021/papers/Yao_Multi-Source_Domain_Adaptation_for_Object_Detection_ICCV_2021_paper.pdf),
[group-shift generalization](https://arxiv.org/abs/1911.08731).

## Why normalized Wasserstein is not next in line

NWD is a plausible tiny-target method: it replaces abrupt IoU sensitivity with
a smooth Gaussian-box distance, including in assignment. The paper's central
setting is genuinely tiny objects. ToothPic's training boxes have mean
square-root area 91.2 pixels and median 76.5 pixels at 640; ulcers are the
smallest class (median 39.8 pixels), with 183/1,800 below 16 pixels. That leaves
a minority of truly tiny instances, while many under-1%-area ulcer boxes are
still tens of pixels wide. A stride-4 P2 head directly tests whether the model
is losing small lesion evidence spatially and preserves the current box metric;
NWD changes assignment and regression and is a worse first diagnostic. This is
why P2 is queued before NWD, not because NWD is dismissed: [NWD paper](https://arxiv.org/abs/2110.13389).
