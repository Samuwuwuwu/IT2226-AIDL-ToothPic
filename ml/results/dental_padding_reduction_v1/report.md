# Padding reduction experiment

White corners around a tilted rectangular photo often indicate a rotation
export. They do not prove that a photo is augmented. The screen looks for a
neutral border around a rotated rectangle and also checks black padding.
Plain white backgrounds alone do not trigger this rule.

## Two reversible views

| View | Records | Photo groups | Padded records retained |
| --- | ---: | ---: | ---: |
| Color-screened parent | 7,436 | 7,043 | 436 |
| Strict | 7,000 | 6,717 | 0 |
| Family preferred | 7,431 | 7,043 | 431 |

The strict view excludes 404 white-padded and 32 black-padded records. It
removes 326 entire photo groups. The family-preferred view excludes only five
records for which a sibling in the same group passed geometric matching and
covered every source box at same-class IoU >= 0.50. The remaining 431 stay in
the view because that evidence was unavailable. A matching sibling can still
contain other augmentations or incorrect labels.

![Strict class balance](strict_balance.png)

Strict filtering costs 135 of 414 discoloration groups and 98 of 604
hypodontia groups. Caries loses 144 of 3,080 groups. The family-preferred view
preserves all group/class pairs. Counts are photo-group/class pairs and can
overlap across classes.

The [summary](summary.json) contains split counts. The generated views live
under `data/splits/dental_padding_reduction_v1/`. Each contains checksummed
manifests, original records for excluded images, and matching evidence where
available. Source pixels, source annotations and split assignments are
unchanged. Both views require explicit experimental export.

## Evidence and limitations

Codex visually inspected 16 sampled white-rotation flags and 16 black-rotation
flags. White examples showed visible tilted borders, often around otherwise
useful photos. All five removed family-preferred pairs were also compared
visually and showed the same apparent photo. The local sheets are in
`data/audits/dental_dataset_health_v1/sheets/` and
`data/audits/dental_padding_matches_review_v1/`.

The existing matcher was run on temporary rectified previews to verify
siblings. It tries two orientations and requires image agreement plus box
coverage. The previews never enter either dataset. A separate top-candidate
search of the 32 black-padded records found no verified cross-group pairs.
That search can miss copies. The corresponding full white cross-group search
was not run.

The screen misses augmentations without visible padding, including flips,
cropping and color changes. It can flag legitimate edits. Strict filtering
may be useful for a deliberately narrower experiment, but it loses rare-class
coverage. The family-preferred view protects coverage and provides little
augmentation reduction. Neither resolves incomplete annotations. Training
remains paused.

## Reproduce

From the repository root, choose fresh output paths if these already exist.
The health audit requires the local color-screened parent and image archive.

```powershell
$env:PYTHONPATH = "ml/src"
ml/.venv/Scripts/python.exe scripts/audit_dental_dataset_health.py --output data/audits/dental_health_repeat --results ml/results/dental_health_repeat
ml/.venv/Scripts/python.exe scripts/reduce_dental_padding.py --health data/audits/dental_health_repeat --output data/splits/dental_padding_repeat --results ml/results/dental_padding_repeat
```
