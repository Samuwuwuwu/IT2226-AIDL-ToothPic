# ToothPic V2.1 and soft box supervision screen

> Historical recipe correction: this screen used `cos_lr=true` and `mosaic=0`.
> The promoted V2 final recipe used `cos_lr=false`, `mosaic=0.25`, and closed
> mosaic for the final five epochs. The three arms below are matched to one
> another, so their internal deltas remain useful. Their direct deltas against
> the promoted V2 champion are not recipe-matched and must not be used to claim
> that soft DFL beat or lost to that champion. The matched follow-up is recorded
> separately under `ml/results/dental_v2_1_soft_dfl_mosaic/` when complete.

## Dataset decision

V2.1 removes every school-teacher box. From V2 it removes 1,720 active teacher boxes and 15 pseudo-only training images; 148 affected images remain with their source-native boxes. The train split is 2,880 images. Validation (354) and test (355) image populations and targets are unchanged. The official V2 export remains frozen and untouched. The local V2.1 export is reproducible with `scripts/dental/build_dental_v2_1.py`; its portable lock is `docs/data/dental_canonical_v2_1.lock.json`.

## Screened training result

Three six-class YOLO11s runs used seed 42, the same pretrained initialization and 20-epoch AdamW/cosine recipe on V2.1. Only the DFL edge-distance target changed. Validation was the same 354 images; test was not evaluated.

| Arm | Best epoch | Validation mAP50-95 | Delta vs V2.1 baseline | Delta vs V2 champion |
|---|---:|---:|---:|---:|
| Exact DFL target | 20 | 0.26734 | 0.00000 | -0.01406 |
| Gaussian DFL, sigma 0.5 bins | 20 | 0.28130 | +0.01395 | -0.00011 |
| Gaussian DFL, sigma 1.0 bins | 18 | 0.28455 | +0.01721 | +0.00314 |

This is a one-seed screening result. It supports a matched multi-seed confirmation; it does not establish a new champion.

## Per-class box AP50-95

| Class | V2.1 exact | Sigma 0.5 | Delta | Sigma 1.0 | Delta |
|---|---:|---:|---:|---:|---:|
| Caries | 0.406 | 0.440 | +0.033 | 0.437 | +0.030 |
| Calculus | 0.405 | 0.392 | -0.013 | 0.439 | +0.034 |
| Hypodontia | 0.103 | 0.132 | +0.029 | 0.129 | +0.026 |
| Mouth ulcer | 0.211 | 0.229 | +0.018 | 0.226 | +0.015 |
| Tooth discoloration | 0.253 | 0.273 | +0.020 | 0.268 | +0.016 |
| Gingivitis | 0.227 | 0.223 | -0.003 | 0.209 | -0.018 |

## Visual inspection

Reviewed 31 validation examples where the V2.1 exact-loss and sigma-1.0 checkpoints differed in same-class true-positive count at confidence 0.25 and IoU 0.50 (six each for five classes and one for hypodontia). Contact sheets are local under the ignored run directory and are not committed because they contain dental images.

- Caries: the softened run recovers some missing tooth-level boxes, but also loses matches on other Sonata cases. The gains are real in aggregate but not uniformly tighter boxes.
- Calculus: the 1.0-bin run often covers more affected teeth than the exact-loss model and AP rises; the 0.5-bin run drops calculus AP. Some matched cases still vary sharply in count.
- Hypodontia: the sample of changed-match images is tiny (one); the metric gain is too sparse for a visual conclusion.
- Mouth ulcer: both models usually aim at the same small tongue/mucosal regions; differences are mainly missed instances and box extent. Sigma 1.0 gives only a small AP gain.
- Tooth discoloration: softened targets recover some tooth boxes and AP rises modestly.
- Gingivitis: the softened model more often emits no box for broad gingival regions that the baseline detects. Precision rises while recall and AP fall. This is a concrete tradeoff, not evidence that the gum labels moved.

Across the inspected examples, detections generally stay in the annotated anatomy. The change is more often whether a detection survives or overlaps enough to count than a wild spatial displacement. This is consistent with a boundary-loss adjustment affecting IoU matching without rewriting source annotations. The contact-sheet sample is targeted to disagreement cases, not a random estimate of all validation behavior.

## Method and research basis

The experiment replaces DFL's two-bin interpolation target with a normalized Gaussian distribution over the existing 16 bins for each left/top/right/bottom distance. Sigma is measured in DFL bins. Box coordinates, assignment, CIoU, class loss, augmentation, and validation labels stay fixed. GFL/DFL motivates distributed edge targets; this is a small adaptation, not a full GFL reproduction. He et al.'s KL uncertainty regression predicts variance and uses a different head. OA-MIL selects candidate boxes using object-aware classification and is a much larger change. Wang et al. study relative boundary noise and teacher-student correction; their work does not justify arbitrary label jitter.

- [Generalized Focal Loss / DFL, NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/file/f0bda020d2470f2e74990a07a607ebd9-Paper.pdf)
- [Bounding Box Regression with Uncertainty, CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/He_Bounding_Box_Regression_With_Uncertainty_for_Accurate_Object_Detection_CVPR_2019_paper.pdf)
- [Robust Object Detection with Inaccurate Boxes / OA-MIL, ECCV 2022](https://www.ecva.net/papers/ECCV_2022/papers_ECCV/papers/136700052.pdf)
- [Narrowing the Gap, 2022](https://arxiv.org/abs/2206.05708)

## Distinct next method

A tolerance-region loss would reduce penalty inside an allowed band around each edge; it is not Gaussian DFL. Its band width must be estimated from reliable exact-photo, cross-source disagreements, excluding teacher labels, same-source duplicates, and merely related family variants. Existing aggregate evidence mixes those cases, so no arbitrary tolerance width was tested.
