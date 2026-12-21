# Color damage screening

The experimental view described in the [dataset guide](../../../docs/DATASETS.md#media-quality-and-split-integrity)
retains 7,436 of 7,529 records from the grouped candidate view. It excludes 93
records from that view and leaves every source image and annotation intact.
No color correction, rotation filtering, training or official split changes
were performed.

![Class balance](class_balance.png)

Each count is a photo-group/class pair. Forty affected groups have no remaining
record. Hypodontia loses 39 of 643 group/class pairs, or 6.1%.
The other class changes are caries 3, calculus 1, gingivitis 4 and discoloration
3. Ulcer and plaque are unchanged. A group can contain several classes.
The retained record counts are 5,941 train, 737 validation and 758 test.

## What the screen measures

The audit records RGB channel means, spreads, low and high clipping and
percentiles, HSV saturation percentiles, high-saturation area and RGB chroma
clipping. Chroma clipping means one channel is at least 245 and another is at
most 10 on an 8-bit scale. Measurements use a preview with a maximum side of
512 pixels. The source pixels stay untouched.

![Feature distributions](color_distributions.png)

![Saturation and clipping](saturation_vs_clipping.png)

The original registry used exact hashes and perceptual dHash to find candidates,
then checked image alignment before transferring boxes. The later independent
audit used ORB features and geometric checks to find additional linked photos.
The initial photo-family grouping is preserved. The existing photo-link audit
supplies 482 candidate links in the grouped view. The original conservative
box-transfer matcher accepted 28 for aligned color comparisons. All existing
group links remain grouped, including links without a reliable color alignment.
No new matching or grouping rule is introduced by the color screen.

The screen combines three signals.

* The absolute rule uses at least 30% highly saturated pixels and at least
  1% chromatically clipped pixels. The aligned-copy rule compares saturation
  and clipping with a verified copy. Warm clipping must cover at least 1% of pixels and at least
  half of chromatically clipped pixels. This guard reduced flags on blue gloves
  during the visual pilot.
* A separate rule catches at least 4% warm-clipped pixels with the same guard.
* A global isolation forest flags the highest 1% of color outlier ranks.
  It uses 200 random isolation trees, subsamples of 256 and seed 42. Source-wise
  scores are also recorded for comparison, with global scores used for sources
  smaller than 256 records. Source labels and condition labels do not enter the
  forest features.

The forest is implemented with NumPy and standard random isolation trees.
Ranks are calculated over this collection and change when the collection changes.
The screen identifies extreme color patterns. It cannot prove that an image
was augmented, recover an original or detect all other quality problems.
Rotation alone never triggers exclusion.

## Visual checks

The [method comparison](method_comparison.json) and
[thumbnail judgments](visual_judgments.json) record 280 AI visual judgments.
They were selected across color bands and targeted extremes, and informed the
thresholds. All 93 final flags were judged visibly color-damaged in this
review. Five reviewed color-damaged images remained. These are subjective,
partly repeated-family observations and cannot establish independent accuracy.

Saturation alone at 45% flagged 48 records, including three judged clear and
six unclear. The global forest's top 1% flagged 75 records, all judged damaged
in this review. Its top 5% also flagged 23 clear and six unclear reviewed
records. The source-relative top 5% included 53 clear and 18 unclear reviewed
records. Some records in these broader sweeps were unreviewed. The final union
captures additional obvious cases while keeping the broader cutoffs out of the
filter.

The experimental view is not ready for training. The screened test population
has changed and was included in the unsupervised quality analysis. Patient
separation, remaining annotation quality and the reasons for each color
pattern remain unverified.

## Reproduce locally

From the repository root in PowerShell, with the existing ML environment and
source archives available. Choose fresh output paths for a rebuild.

```powershell
$env:PYTHONPATH = "ml/src"
$py = "ml/.venv/Scripts/python.exe"
& $py scripts/filter_dental_augmentations.py measure --audit data/audits/color_rebuild --workers 4
& $py scripts/fit_dental_color_forest.py fit --audit data/audits/color_rebuild --forest data/audits/forest_rebuild
& $py scripts/audit_dental_augmentation_filter.py build --audit data/audits/color_rebuild --forest data/audits/forest_rebuild --output data/splits/color_rebuild --results ml/runs/color_rebuild
```

The current local view is `data/splits/dental_family_color_screened_v1`.
Its `excluded.jsonl` retains the record IDs, scores and reasons. The run
manifests hash the parent split, source code and outputs. To rebuild the charts
from the original local audit and forest, use

```powershell
& $py scripts/report_dental_color_screen.py --judgments ml/results/dental_augmentation_filter_v1/visual_judgments.json
```

The saved judgments apply to the exact original audit and forest hashes.
The contact sheets and source images remain local.
