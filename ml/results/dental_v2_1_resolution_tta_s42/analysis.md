# V2.1 validation inference study

Frozen seed-42 exact-DFL/mosaic checkpoint; validation only. Test was not evaluated.
All all-validation arms used the same 354 photos and 1,077 boxes. Six active classes have annotations; plaque has zero reference boxes.

| View | mAP50-95 | Delta vs 640 | AP50 | ms/photo | Windows |
|---|---:|---:|---:|---:|---:|
| 640 raw | 0.2945 | 0.0000 | 0.5007 | 8.3 | 354 |
| 1024 raw | 0.2465 | -0.0480 | 0.4336 | 14.3 | 354 |
| Tile 2048 | 0.2475 | -0.0470 | 0.4164 | 26.6 | 1325 |
| Tile 1280 | 0.2246 | -0.0699 | 0.3686 | 44.5 | 2859 |
| 640 + TTA | 0.3049 | 0.0104 | 0.5057 | 17.8 | 354 |

## Per-class AP50-95: raw 640 vs TTA

| Class | Raw | TTA | Delta |
|---|---:|---:|---:|
| caries | 0.4503 | 0.4832 | 0.0329 |
| calculus | 0.4611 | 0.4432 | -0.0179 |
| hypodontia | 0.0909 | 0.1164 | 0.0255 |
| mouth_ulcer | 0.2350 | 0.2519 | 0.0169 |
| tooth_discoloration | 0.2931 | 0.2979 | 0.0049 |
| gingivitis | 0.2366 | 0.2367 | 0.0001 |

## Readout

- Full-frame 640 + YOLO TTA is the only inference change that helped the same validation population: mAP50-95 rose +0.0104 (+3.5% relative), while inference time rose from 8.3 to 17.8 ms/photo.
- 1024 input reduced mAP50-95 by -0.0480. Tile 2048 used 1325 windows and changed AP by -0.0470; tile 1280 used 2859 windows and changed AP by -0.0699.
- TTA is not a universal per-class win: calculus fell, while caries, hypodontia, ulcer, discoloration and gingivitis were flat-to-up. Keep it as a candidate inference setting until one final untouched test evaluation after selection.
- Larger input or tile windows did not rescue this model. TTA gives another view at the scale the model learned. Tiling also changes context and box framing; treat it as a separate question, not a generic small-lesion fix.

## Large-photo slices

| Slice | Photos | Boxes | Full 640 AP50-95 | Tile AP50-95 |
|---|---:|---:|---:|---:|
| max side > 2048 | 121 | 239 | 0.3643 | 0.2181 (tile 2048) |
| max side > 1280 | 130 | 245 | 0.3535 | 0.1630 (tile 1280) |

The output includes native resolutions down to 256x256 and up to 7286x4863. The largest resolution mode is one source cluster; full-frame and tiling are therefore being compared on a mixed domain, not just on tiny lesions.

## Image-level performance and confidence thresholds

These counts use the exact V2 `ImagePresenceValidator`, all six class-image pairs, confidence 0.25, IoU 0.70 and max_det 300. Missing classes are negatives under the experiment policy.

| View | Macro F1 | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|
| Raw 640 | 0.6946 | 282 | 79 | 84 | 1679 |
| 640 + TTA | 0.6922 | 299 | 104 | 67 | 1654 |

The TTA view gains 17 true-positive image-class calls and loses 17 false negatives, but adds 25 false positives. Macro F1 therefore slips by 0.0024 even while box AP50-95 rises by 0.0104. The user-facing trade is real: TTA is a localization-AP win at a fixed image-presence threshold, not an across-the-board win.

| Class | Raw F1 | TTA F1 | Delta |
|---|---:|---:|---:|
| caries | 0.7833 | 0.7576 | -0.0258 |
| calculus | 0.6355 | 0.6066 | -0.0290 |
| hypodontia | 0.4865 | 0.4737 | -0.0128 |
| mouth_ulcer | 0.9186 | 0.9195 | +0.0009 |
| tooth_discoloration | 0.4776 | 0.4857 | +0.0081 |
| gingivitis | 0.8661 | 0.9099 | +0.0438 |

### Family-grouped threshold check

The one fixed 0.25 cutoff is also leaving some image-level performance on the floor. We selected one threshold per class on four folds and evaluated it on the fifth, keeping every photo family in one fold. This is validation-only cross-validation, not a frozen deployment threshold.

| View | Fixed 0.25 macro F1 | 5-fold group-CV tuned macro F1 | Change |
|---|---:|---:|---:|
| raw_640 | 0.6946 | 0.7165 | +0.0219 |
| tta_640 | 0.6922 | 0.7048 | +0.0126 |

Raw 640 improves from 0.6946 to 0.7165 in held-out-family predictions after threshold fitting. The largest stable shift is gingivitis: its fold thresholds are all 0.10 (it was undercalled at 0.25). Calculus also consistently wants a higher threshold around 0.43-0.46. Discoloration has unstable fold thresholds, so that class is not ready for a confident threshold claim. This is a useful low-cost candidate, but any final thresholds still need one untouched test evaluation.

## TTA by primary source

This is a source-stratified validation readout, with no per-image source switching. Small groups are noisy; the four-image Hibogi row is included for completeness, not as a stable estimate.

| Primary source | Photos | Boxes | Raw AP50-95 | TTA AP50-95 | Delta |
|---|---:|---:|---:|---:|---:|
| autooral | 38 | 152 | 0.2316 | 0.2352 | +0.0037 |
| gingivitisseg | 107 | 251 | 0.1606 | 0.1766 | +0.0160 |
| hibogi | 4 | 13 | 0.7057 | 0.7608 | +0.0551 |
| kaggle | 14 | 56 | 0.2290 | 0.2111 | -0.0179 |
| oral_diseases | 17 | 73 | 0.1937 | 0.2202 | +0.0265 |
| oral_diseases_2 | 19 | 54 | 0.2888 | 0.3122 | +0.0235 |
| oraltrid | 22 | 32 | 0.4854 | 0.5155 | +0.0301 |
| sonata | 97 | 446 | 0.2727 | 0.2766 | +0.0039 |

Sonata contains 446 of the 1,077 validation boxes. Its overall AP rises 0.0039 with TTA, but the calculus slice drops from 0.4991 to 0.4837 while caries rises from 0.4709 to 0.5093. The aggregate TTA result is therefore hiding a class trade inside the dominant source. MIO Healthy and School Normal have no boxes and are correctly absent from box AP; they remain negatives in the image-level table.

## Repeated family-fold threshold check

The first five-fold threshold pass gave raw-view macro F1 0.7165 versus 0.6946 at the fixed 0.25 threshold. That single fold assignment made the gain look larger than it is. I repeated five-fold validation 100 times with randomized family-preserving folds and tuned only the three classes whose thresholds were stable: calculus, mouth ulcer and gingivitis. Caries, hypodontia and discoloration stayed at 0.25 for every held-out fold.

| Measure | Macro F1 |
|---|---:|
| Fixed 0.25 on all classes | 0.6946 |
| Selective threshold CV mean | 0.7080 |
| Fold-assignment SD | 0.0028 |
| 5th-95th percentile over repeats | 0.7032-0.7120 |

Per-class mean F1 was caries 0.7833 (unchanged), calculus 0.6439 (+0.0084), hypodontia 0.4865 (unchanged), ulcer 0.9274 (+0.0087), discoloration 0.4776 (unchanged), and gingivitis 0.9291 (+0.0630). The fitted thresholds were stable for gingivitis at 0.10, ulcer around 0.19-0.23, and calculus around 0.33-0.46. This is a validation-only operating-point result, not a new detector or a final test score.

![Repeated family-fold image-level threshold results](repeated_threshold_cv.png)

The exact fold assignments, class metrics and threshold distributions are in [repeated_threshold_cv.json](repeated_threshold_cv.json). The repeated analysis is the better estimate; the original single split remains in `image_threshold_group_cv.json` as its historical first pass.

## What the source slices say about false calls

At the fixed 0.25 image threshold, AutoOral has 38/38 ulcer-positive validation photos and zero ulcer-negative photos. Its ulcer F1 of 1.0 therefore does not test ulcer-versus-non-ulcer discrimination inside that source. GingivitisSeg has the same problem for gingivitis: 107/107 images are gingivitis-positive. On its 106 calculus-negative images, the model nevertheless calls calculus on 8.

Sonata gives a more useful within-source mix: caries F1 0.872 (41/49 positives found, 4 false calls among 48 negatives), calculus F1 0.732 (30/46 positives, 6 false calls among 51 negatives), and discoloration F1 0.444 (8/18 positives, 10 false calls among 79 negatives). The model also fires calculus once on the 24 MIO Healthy controls and caries once on the 12 School Normal controls.

These are small validation slices under the chosen closed-world label rule, not clinical truth estimates. They do show why raw per-source F1 can be deceptive when a source contains only one condition, and why gingivitis/calculus need stronger within-photo discrimination.
