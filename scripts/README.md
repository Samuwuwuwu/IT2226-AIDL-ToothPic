# Script guide

## Current dental pipeline

- [`build_dental_dataset.py`](build_dental_dataset.py) builds or verifies the
  official export. Use `--verify` for the existing dataset. Its imported
  helpers and code hashes remain in this directory for reproducibility.
- [`../ml/src/aidl_ml/detection/train.py`](../ml/src/aidl_ml/detection/train.py)
  and [`evaluate.py`](../ml/src/aidl_ml/detection/evaluate.py) drive training
  and evaluation. The [training guide](../docs/DETECTION_TRAINING.md) gives
  commands and explains the selected checkpoint.
- [`dental/`](dental/) holds the current reports and plots. These tools read
  saved data or predictions unless the command explicitly runs inference.
- [`archive/dental/`](archive/dental/) holds older standalone checks and plots.
  They remain available for historical reproduction. Their original inputs
  may refer to superseded dataset views.

The [quality improvement plan](../docs/ml/DENTAL_SOURCE_QUALITY.md) describes
the next proposed change and the checks for all seven classes.

## Current reports

| Files in `dental/` | Purpose |
| --- | --- |
| `audit_dental_source_quality.py` | Compare source labels and saved validation predictions. |
| `audit_dental_box_consistency.py`, `plot_dental_box_consistency.py` | Measure and plot source geometry. |
| `review_canonical_predictions.py`, `summarize_canonical_visual_review.py` | Run validation inference for a visual sample and summarize the saved review. |
| `plot_dental_canonical.py`, `plot_dental_validation_sources.py` | Plot the frozen distribution and validation source results. |
| `plot_dental_metric_snapshot.py`, `plot_dental_training.py` | Plot saved evaluation and training metrics. |

The [dataset guide](../docs/data/DENTAL_CANONICAL.md) documents the build
helpers. The [school teacher guide](../docs/ml/SCHOOL_TEACHER_PIPELINE.md) and
[teacher experiments](../docs/ml/SCHOOL_TEACHER_EXPERIMENTS.md) cover the other
script families still in this directory. Keep the original helper locations
while they are referenced by the frozen build or historical experiments.
