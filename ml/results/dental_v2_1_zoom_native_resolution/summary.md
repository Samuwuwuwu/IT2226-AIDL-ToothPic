# dental-v2.1-native-resolution-box-guided-zoom

- Status: screen_complete_confirmation_pending
- Seed: 42
- Dataset manifest SHA-256: c2e40ea6baaccaab73b5aeaad2d7d423add9d8b3556a4d1e6611b41c1ed35d68
- Recipe profile: v2_1_soft_dfl_mosaic_20ep
- Base recipe SHA-256: e7e5d9bb7cb5af33fdf9dcc42e6157fafe59f0b8fff1b57beac7c8ecf7ad83b2
- Test split: not evaluated
- Control arm: exact-dfl-mosaic-control

## Overall results

| Arm | Hypothesis | Best epoch | Val mAP50-95 | Delta vs control | Delta vs paired seg control | Runtime (min) | Decision |
|---|---|---:|---:|---:|---:|---:|---|
| exact-dfl-mosaic-control | Same-code and same-recipe control for native-resolution box-guided crop. | 20 | 0.29496 | +0.00000 |  | 13.0 | control |
| native-resolution-box-guided-zoom-p025-f2 | Crop around small boxes from the original source pixels before the image is reduced to the training canvas; preserve the previous 2x crop and p=0.25 settings. | 20 | 0.28829 | -0.00667 |  | 12.7 | not promoted |

## Per-arm record

### exact-dfl-mosaic-control

- Recipe profile: v2_1_soft_dfl_mosaic_20ep
- Effective recipe SHA-256: e7e5d9bb7cb5af33fdf9dcc42e6157fafe59f0b8fff1b57beac7c8ecf7ad83b2
- Suspected: Same-code and same-recipe control for native-resolution box-guided crop.
- Changed: {}
- Happened: status completed, best epoch 20, validation mAP50-95 0.29496.
- Conclusion: fixed 20-epoch reference control

### native-resolution-box-guided-zoom-p025-f2

- Recipe profile: v2_1_soft_dfl_mosaic_20ep
- Effective recipe SHA-256: 9be9103d96a44fd6397c42a9545e270e7d1c2155746f47c636c64225da825915
- Suspected: Crop around small boxes from the original source pixels before the image is reduced to the training canvas; preserve the previous 2x crop and p=0.25 settings.
- Changed: {"box_guided_zoom_factor": 2.0, "box_guided_zoom_max_area_fraction": 0.01, "box_guided_zoom_native_resolution": true, "box_guided_zoom_placement": "before_mosaic", "box_guided_zoom_probability": 0.25}
- Happened: status completed, best epoch 20, validation mAP50-95 0.28829.
- Conclusion: did not exceed fixed control by the 0.005 screening margin

