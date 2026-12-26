# dental-v2.1-caries-targeted-box-guided-zoom

- Status: cancelled_invalid_configuration
- Seed: 42
- Dataset manifest SHA-256: c2e40ea6baaccaab73b5aeaad2d7d423add9d8b3556a4d1e6611b41c1ed35d68
- Recipe profile: v2_1_soft_dfl_mosaic_20ep
- Base recipe SHA-256: e7e5d9bb7cb5af33fdf9dcc42e6157fafe59f0b8fff1b57beac7c8ecf7ad83b2
- Test split: not evaluated
- Control arm: exact-dfl-mosaic-control

## Overall results

| Arm | Hypothesis | Best epoch | Val mAP50-95 | Delta vs control | Delta vs paired seg control | Runtime (min) | Decision |
|---|---|---:|---:|---:|---:|---:|---|
| exact-dfl-mosaic-control | Same-code and same-recipe control for caries-only zoom. | 20 | 0.29496 | +0.00000 |  | 12.7 | control |
| caries-only-box-guided-zoom-p050-f2 | Previous matched post-Mosaic zoom improved caries AP in all three seeds while hurting discoloration on average. Restrict the crop to small caries boxes and raise the per-candidate chance to 0.5, leaving all other classes untouched. |  |  |  |  |  | pending |

## Per-arm record

### exact-dfl-mosaic-control

- Recipe profile: v2_1_soft_dfl_mosaic_20ep
- Effective recipe SHA-256: e7e5d9bb7cb5af33fdf9dcc42e6157fafe59f0b8fff1b57beac7c8ecf7ad83b2
- Suspected: Same-code and same-recipe control for caries-only zoom.
- Changed: {}
- Happened: status completed, best epoch 20, validation mAP50-95 0.29496.
- Conclusion: fixed 20-epoch reference control

### caries-only-box-guided-zoom-p050-f2

- Recipe profile: v2_1_soft_dfl_mosaic_20ep
- Effective recipe SHA-256: not run
- Suspected: Previous matched post-Mosaic zoom improved caries AP in all three seeds while hurting discoloration on average. Restrict the crop to small caries boxes and raise the per-candidate chance to 0.5, leaving all other classes untouched.
- Changed: {"box_guided_zoom_class_probabilities": {"caries": 0.5}, "box_guided_zoom_factor": 2.0, "box_guided_zoom_max_area_fraction": 0.01, "box_guided_zoom_native_resolution": false, "box_guided_zoom_placement": "after_mosaic", "box_guided_zoom_probability": 0.0}
- Happened: status not started, best epoch n/a, validation mAP50-95 n/a.
- Conclusion: pending run



## Invalid attempt

The caries-only arm was stopped after four epochs because the zoom installer returned early when the global probability was zero, before reading class-specific settings. Its metrics are invalid and must not be compared or promoted. The code guard is fixed; a fresh session records the corrected rerun.
