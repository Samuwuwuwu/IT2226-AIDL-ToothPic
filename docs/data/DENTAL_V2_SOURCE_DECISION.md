# Historical ToothPic V2 source-selection decision

> Historical proposal and decision record. V2 was built from this source
> policy, then V2.1 removed the school-teacher boxes. Current use, counts and
> rebuild instructions are in [the V2.1 guide](DENTAL_CANONICAL_V2_1.md) and
> [the acquisition guide](DATASET_ACQUISITION.md). Do not follow statements
> below that say the V2 export has not yet been built as current status.

**This revised source policy is materialized as official V2.** V1 remains
frozen and untouched. V2's manifest hash is
`b8b1e0d53068c29ff9cf2ee1a1e112b916a21895f6ddccabe7d557a78f43a044`; its
lock is [`dental_canonical_v2.lock.json`](dental_canonical_v2.lock.json).
The export contains 3,604 images: 2,895 train, 354 validation and 355 test.
The saved family graph has zero cross-split groups. Validation and test use
source-native original images only. All 4,375 school image identities remain
in the manifest's `source_memberships`, including school images that do not
become exported representative photographs.

## Current V2 source policy

This policy admits whole source cohorts by class, preserves native boxes and
source identity, and keeps each photo family in one split. If a family occurs
in multiple admitted sources for a class, one source is selected by this
fixed order; boxes from different sources are never unioned.

| Class | V2 annotation sources, in family-level priority order | Positive families | Boxes |
| --- | --- | --- |
| Caries | Sonata | 537 | 1,373 |
| Calculus | Sonata | 521 | 3,325 |
| Hypodontia | Dental Dataset, LnA v6, Hypodontia | 457 | 701 |
| Mouth ulcer | LESI, OralTrID, AutoOral | 788 | 2,337 |
| Tooth discoloration | Oral Diseases 2, Sonata | 342 | 2,230 |
| Gingivitis | GingivitisSeg, LESI | 1,232 | 3,080 |
| Plaque | None selected | 0 | 0 |

The V2 YAML retains the seven-name model interface for compatibility, but
plaque has no positive supervision and is not a trainable or reportable
condition in this version. Do not describe the current model as a complete
seven-condition detector.

The 317 retained controls are 119 school-normal and 198 MIO healthy-gingiva
photographs. They are all-zero disease controls and positive examples for an
image-level `normal` output: 245 train, 36 validation and 36 test. `normal` is not a YOLO box
class. It is stored in each manifest row's `image_labels` and as an empty YOLO
label file. All seven disease labels are covered negatives for these controls.

School teacher boxes are retained in training only as unmatched pseudo-labels.
They add 50 caries, 99 calculus, 17 ulcer and 34 discoloration positive
families in training; they never enter validation or test. Their counts and
provenance are separate from source-native rows in the linked CSV.

The build applies source ownership before refined box merging. The selected
source keeps its distinct boxes on a family; competing source boxes are not
merged into it. Normal controls receive complete all-zero scope. Other images
keep unknown classes masked by the partial-label trainer.

The [realized V1/V2 class-family chart](../../ml/runs/detection/v2_reconstruction_audit/official_v2_class_families.png)
and [source/class counts](../../ml/runs/detection/v2_reconstruction_audit/official_v2_source_class_counts.csv)
come from the locked manifest. The earlier proposal chart remains historical.

## Historical proposal (superseded)

The three-source plan below and its school-recovery optimization are retained
as audit evidence only. They do not define V2 after the user's explicit
override.

**Recommend three annotation sources.** Use **LESI Intraoral** for caries,
calculus, gingivitis and mouth ulcer. Use **Oral Diseases 2** for visible
missing-tooth gaps and affected-tooth discoloration. Use **Teeth Detection
v2** for plaque. Each class has one owner across the entire dataset.
BMC, Sonata and OralScan remain available as evidence and comparison
datasets.

This ownership recovers boxes on **694 distinct school photo families** under
the audit's automated projection checks. The two-source option recovers 679.
The best school result among the tested two-to-five-source assignments is
696. The three-source choice spends one extra source on better deposit
and lesion geometry, and leaves two additional recoverable school families
on the table relative to that maximum. All **4,375 school member identities**
are retained regardless of whether a detector label can be recovered.

## BMC has substantial image and annotation inflation

| Measurement | Result |
| --- | ---: |
| BMC files with masks | 3,365 |
| Unique image byte hashes | 2,702 |
| Strong photo families | 367 |
| Extra files over one per family | 2,998 (89.1%) |
| Byte-identical extra copies | 663 |
| Nonidentical extra files over one per family | 2,335 |
| Nonidentical files directly aligned to one BMC family reference | 2,012 |
| Direct comparisons with reflection, at least 5 degrees rotation, or grayscale MAE >=20 | 1,888 |

The last line measures edits relative to a family reference, with the
rotation and pixel-error bands used only as audit descriptions. There is
no input-to-original ledger in the release. The reference prefers visibly
ordinary, higher-resolution siblings and can itself be edited.
There are 1,009 files with byte-identical copies in the school archive (557 distinct
hashes across 229 BMC families), which establishes reuse. None of the 3,365
files carries EXIF camera make, model or date/time in the inspected tags. The
actual count of camera originals and direction of every edit **cannot be
established**. There are 367 potential primary views under this photo graph,
including any families for which the original was never supplied.
The paper describes interactive lesion outlining and 3,365 images.
[Oral-Mamba methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC11515110/#Sec2)

- **Identical image, different masks.** At original mask resolution, only
  1 of 663 exact-image duplicate/reference pairs had identical masks.
  Among 662 pairs with any foreground, median foreground IoU was **0.587**,
  240 had IoU below 0.50, and 220 had different sets of declared conditions.
  The condition test combined BMC codes 3 and 4 as caries. This comparison
  needs no image registration and includes 55 photo families with at least
  one sub-0.50 exact-copy pair.
- **Different image, warped masks.** All masks match their image dimensions.
  Under the existing strong ORB gate, the 2,012 aligned comparisons had
  median foreground IoU **0.425** over the common image area (2,011 nonempty
  pairs). There were 1,253 below 0.50 and 534 with differing visible condition
  sets. Crops and registration can lower this number. The exact-image
  disagreements independently establish that the masks are not simply one
  label propagated consistently through augmentations.
- **What we give up.** BMC has evidence on 44 photo families absent from the
  proposed core in the verified graph. Same-class BMC labels beyond LESI
  cover 39 caries, 63 calculus and 122 gingivitis families, counting
  overlapping classes separately. On school photos, BMC offers nine caries
  and three calculus families beyond LESI if the two sources are combined.
  As a fixed replacement it recovers 167 caries families versus LESI's 169,
  and 45 calculus versus 81. Those gains from stitching individual families
  across sources do not justify treating the BMC masks as a second authority.

[Exact-image masks](../../ml/runs/detection/v2_source_selection/bmc_exact_masks.jpg) |
[Transformed masks](../../ml/runs/detection/v2_source_selection/bmc_transformed_masks.jpg) |
[BMC counts](../../ml/runs/detection/v2_source_selection/bmc_lineage.json)

## School recovery and geometry

I counted recovery only when a school folder's own condition has source
geometry that can be placed on a school raster that passed the existing
mechanical screen. I used byte identity, verified registry coordinates or
a directly verified transform. I excluded teacher labels, combined
calculus/stain and calculus/plaque labels, family membership alone, and
transfers that clip boxes under the existing policy. For unmatched cases,
the audit tried up to five distinct donor rasters and three school rasters
per family/condition. That search budget bounds this audit. The eventual
build can use every eligible member. Some old source archives retain only
metadata and a verified raster projection. The count includes those
source-native coordinates when recoverable.

The family graph groups the 4,375 members into 1,215 photo families, including
933 with a disease folder. Across the compared sources, **778** disease
families have a matching-condition projection on an eligible school raster,
and **822** have a matching-condition family link before projection.
The recommended assignment verifies **694/933 (74.4%)** and has a linkage
ceiling of 721 within the measured graph. These are counts of geometric
recovery, with originality and source-label quality gates still to apply
before release.

| Source or policy | Caries / 182 | Calculus / 141 | Missing tooth / 236 | Ulcer / 197 | Discoloration / 198 | Distinct families |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OralScan | 134 | 0 | 28 | 3 | 14 | 179 |
| Sonata | 91 | 67 | 0 | 65 | 54 | 273 |
| BMC | 167 | 45 | 0 | 0 | 0 | 205 |
| LESI | 169 | 81 | 0 | 184 | 0 | 427 |
| Oral Diseases 2 | 171 | 71 | 139 | 177 | 135 | 679 |
| Kaggle | 182 | 0 | 0 | 177 | 162 | 521 |
| Dental Dataset, explicit classes | 144 | 0 | 136 | 0 | 117 | 396 |
| DentalModel v2 | 0 | 0 | 40 | 0 | 31 | 71 |
| Missing Tooth v6 | 0 | 0 | 39 | 0 | 0 | 39 |
| Focused Calculus | 0 | 81 | 0 | 0 | 0 | 81 |
| Focused Discoloration | 0 | 0 | 0 | 0 | 137 | 137 |
| **Recommended owners only** | **169** | **81** | **139** | **184** | **135** | **694** |

Family totals can be lower than the sum of columns because school families
can appear in more than one folder. School Normal has 286 files in 282
families. It has no spatial target. The project decision assigns School
Normal and the visually inspected MIO healthy-gingiva cohort as image-level
`normal_healthy` controls. They receive all seven disease labels as negative
and no detector boxes. Preserve their two source identities and report them
separately. This is an explicit project label assumption, not a claim that
the sources exhaustively screened every disease. Family-deduplicate the
controls against all positive cohorts before splitting. The school archive
has no gingivitis or plaque folder.

- **Marginal gains.** For classes LESI would take from Oral Diseases 2,
  the same-class overlaps are 163 caries, 67 calculus and 169 ulcer
  families. LESI has 6, 14 and 15 respective families beyond Oral Diseases 2,
  while Oral Diseases 2 has 8, 4 and 8 beyond LESI. Fixed ownership makes
  those substitutions explicit. With the proposed ownership, LESI covers
  427 distinct school families and Oral Diseases 2 covers 273, with six
  shared. Plaque adds class coverage and no school-labelled recovery.
- **Redundant sources.** Focused Calculus and LESI project onto exactly the
  same 81 school calculus families. On 60 exact-image overlaps their
  median matched IoU is 0.996. There is no school reason to add that export.
  Kaggle covers many school files but the projected caries/discoloration
  panels show several teeth in one box on some images. The all-source
  recovery ceiling would buy back some of those images at the cost of
  mixing different target units.
- **Actual geometry disagreements.** The table compares boxes by greedy
  one-to-one same-class IoU, retaining unmatched boxes in the symmetric
  match rate. Each exact cell counts a shared photograph once per source
  pair. Values establish agreement, not clinical correctness.

| Exact-photo source pair | Class | Families | Median matched IoU | Boxes with one-to-one IoU >=0.50 |
| --- | --- | ---: | ---: | ---: |
| BMC / Sonata | Calculus | 37 | 0.211 | 7.7% |
| BMC / LESI | Calculus | 18 | 0.621 | 40.3% |
| BMC / LESI | Caries | 156 | 0.552 | 43.0% |
| LESI / Oral Diseases 2 | Calculus | 47 | 0.426 | 24.2% |
| LESI / Oral Diseases 2 | Caries | 162 | 0.465 | 34.3% |
| LESI / Oral Diseases 2 | Ulcer | 167 | 0.641 | 62.7% |
| Oral Diseases 2 / OralScan | Hypodontia | 7 | 0.388 | 22.2% |

The inspected pairs show calculus deposits versus larger tooth-surface
boxes, extra or omitted caries sites, and one continuous missing-tooth gap
versus several small boxes. For example, the same school photo `(1116).JPG`
has one gap in Oral Diseases 2 and two in OralScan. Discoloration boxes can
agree in extent yet target different teeth. The proposed gap convention
accepts a visible contiguous absence region, including a multi-tooth gap.
It makes no per-tooth location or congenital diagnosis claim. LESI
gingivitis uses the native annotated gingival region, ranging from site to
band. Teeth Detection likewise has local and contiguous plaque patches.
The detector retains that regional unit and cannot claim one box per
affected tooth for those classes.

[School counts by source/class](../../ml/runs/detection/v2_source_selection/school_source_counts.csv) |
[Overlap and marginal gains](../../ml/runs/detection/v2_source_selection/school_source_overlap.csv) |
[Exact box agreement](../../ml/runs/detection/v2_source_selection/exact_box_agreement.csv) |
[School pair overlays 1](../../ml/runs/detection/v2_source_selection/paired_school_1.jpg) |
[School pair overlays 2](../../ml/runs/detection/v2_source_selection/paired_school_2.jpg) |
[Discoloration overlaps](../../ml/runs/detection/v2_source_selection/paired_school_3.jpg)

## Ranked alternatives

I enumerated fixed class-owner assignments for two to five sources. A class
can draw from only one source. All selections require explicit positive
labels for all seven conditions. The candidate pool admits compatible
annotation conventions from the inspected sources. I excluded BMC from
the eligible search on duplicate-mask stability, Sonata's broad caries and
calculus from local supervision, and ODS plaque from the default on
macro framing and unresolved reuse terms. I still scored named alternatives
using BMC and Sonata to show their opportunity cost. Additional quantitative
geometry is in the exact and school-frame agreement tables above. Box area
alone is not used as a penalty because it depends on framing.

Of 4,400 eligible assignments, 26 sit on the Pareto front under four
objectives. Minimize source count and repeated-file burden, maximize
verified school recovery and the smallest class's family count. There is no
weighted sum or source quota. The family union is reported as a separate
diversity measure. Repeat burden is class-positive source files per
class-positive family, counting the plaque export files before
deduplication. It measures upstream repetition, including alternate
encodings and crops, and is not a training sampling multiplier.

| Decision rank | Source set and owner changes | Sources | School families | Positive families by class* | Family union | Repeat burden | Geometry and tradeoff |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| **1** | **LESI + Oral Diseases 2 + Teeth Detection** | **3** | **694** | **402 / 473 / 239 / 263 / 478 / 365 / 649** | **2,322** | **5.26** | Pareto. Local LESI lesions/deposits and one native gap/tooth convention. Best balance of quality, school recovery and source count. |
| 2 | Same sources, Oral Diseases 2 owns caries | 3 | 695 | 446 / 473 / 239 / 263 / 478 / 365 / 649 | 2,204 | 5.36 | Pareto. One more school family. More tooth-sized caries boxes and lower agreement with LESI local boxes. |
| 3 | Oral Diseases 2 + Teeth Detection | 2 | 679 | 446 / 288 / 239 / 233 / 478 / 249 / 649 | 1,659 | 6.74 | Pareto. Smallest full-coverage option. Less deposit coverage and more tooth-level calculus boxes. |
| 4 | Core + GingivitisSeg owns gingivitis | 4 | 694 | 402 / 473 / 239 / 263 / 478 / 948 / 649 | 3,102 | 4.46 | Pareto. Lower repeated-file burden and many regional positives. No school gain and no change to the smallest class. |
| 5 | LESI + OralScan + Teeth Detection | 3 | 466 | 402 / 473 / 309 / 263 / 426 / 365 / 649 | 2,366 | 5.04 | Pareto. Larger minimum class and predominantly site-level gaps. Loses 228 school families and inherits stretched rasters. |
| 6 | Core + GingivitisSeg + Focused Discoloration, with Oral Diseases 2 caries | 5 | 696 | 446 / 473 / 239 / 263 / 140 / 948 / 649 | 2,926 | 4.68 | Pareto. Highest audited school recovery and a smaller class floor due to replacing discoloration. |
| 7 | Core + Sonata owns ulcer | 4 | 575 | 402 / 473 / 239 / 124 / 478 / 365 / 649 | 2,220 | 5.41 | Dominated. Local ulcer geometry, much less school overlap and positive diversity. |
| 8 | BMC + Sonata + OralScan + Teeth Detection | 4 | 311 | 207 / 109 / 309 / 124 / 426 / 258 / 649 | 1,578 | 7.74 | Comparison only. BMC owns caries/calculus/gingivitis, Sonata ulcer, OralScan gap/discoloration. Mask instability and the weakest calculus coverage. |

*Order is caries, calculus, hypodontia, mouth ulcer, discoloration,
gingivitis, plaque. Counts are intake estimates on the saved strong graph
before media, projection or holdout gates. The plaque count uses filename groups plus direct verified representative matches. The plaque
recheck found 52 V1 links and five V2 links, with no match into either
selected owner pool on the saved graph. Further matches could lower the
family union. The local
[complete ranking](../../ml/runs/detection/v2_source_selection/all_configurations.json)
includes other Pareto points, including a high-volume YOLO Dental caries
option and a dedicated missing-tooth source.

### What the recommendation sacrifices

- **84 geometrically reachable school families** relative to the union
  of all audited sources. Five-source optimization would recover two more
  of them. The remaining gain requires per-family fallback or mixing
  geometry conventions. Preserve all their identities and folder labels.
- **Single-source supervision for every class.** Geometry is easier to
  interpret and the class-to-camera shortcut can be stronger. For
  localization, keep an original-only grouped test. For source transfer,
  keep disjoint photo families from excluded sources as a separately
  labelled challenge when their class conventions are compatible. A
  source-held score with zero training positives for a class does not
  measure the same problem. Report the challenge separately.
- **Plaque has a training source and no established clean test source.**
  The archive documents stretching, contrast processing and augmentation.
  Where no native raster is verified, use one usable export raster in train
  only. Report no primary plaque localization score if original holdout
  support remains insufficient. Keep ODS plaque outside the core. Its
  macro framing and high edge incidence would give a different task.
- **Hypodontia is a visible-gap task and discoloration an affected-tooth
  task.** The available source annotations cannot establish cause or a
  complete assessment of unpictured teeth. Neither one-box-per-missing-tooth
  evaluation nor all-class negative supervision follows from these sources.

## Implementation status and next steps

The source-selection decision is approved as the V2 target, but the official
V2 dataset has not yet been built or frozen. V1 remains the only official
locked export until the following steps complete and produce a new V2 lock.

1. **Lock the ownership map and provenance.** Add the seven source/class
   entries to the existing V2 adapter route in `scripts/dental_dataset_inputs.py`
   and `scripts/dental/audit_v2_candidates.py`. Keep the raw shape, source
   member identity, image and label hashes, and any exact or verified
   transformation evidence. Serialize the school member map with all 4,375
   member paths, hashes, folder labels, families and eligibility reasons.
   The school archive can provide pixels and identities. The class owner
   provides geometry even when a different archive supplies the raster.
2. **Build one representative per strong photo family.** Reuse
   `dataset_families.photo_graph`, the existing hash and geometric matchers,
   and `dataset_quality.quality_decision` / `originality`. Keep broader
   links for split exclusion. Select an eligible raster and project one
   owner's annotation set per class using `build_dental_registry.project_boxes`.
   Exact duplicates within that set can be removed. Never combine alternative
   box extents or switch owners for an individual photo. If the owner has
   no usable annotation on a family, retain unknown or presence evidence
   and withhold the detector target. Reject uncertain transfers, including
   color-transformed derivatives as discoloration truth, with a reason code.
3. **Stage and validate in a separate V2 output.** Extend
   `dataset_pipeline.py`, `build_dental_pooled_splits.py` and
   `dataset_export.py` through the same export route. Use seeded 80/10/10
   family targets, freeze the school cohort, reserve original-only
   validation/test, and independently check the final split with
   `audit_dental_split_leakage.py`. Materialize one representative, keep
   distinct valid instances from its authority and carry explicit coverage
   masks for positive-only classes. Use no source caps, rescue routes,
   alternative owners, annotation unions, or manual review queue.
4. **Gate training on the staged counts, not the intake estimates.** Produce
   a locked manifest, one YOLO export, exposure counts by class and original
   status, withhold reasons, and school recovery by folder and owner.
   Verify all school IDs, fixed ownership, no cross-split family matches,
   reproducibility and no transformed holdouts. Keep V1's comparison lock
   separate and compare models only on a fixed cohort with shared,
   compatible references and neither model's training exposure. Keep
   unavailable class/holdout scores explicit.

Local evidence is in `ml/runs/detection/v2_source_selection/`. The audit
scripts there produce the comparisons and estimates from the pinned
registry/V1/V2 manifests and archives. The official manifests and training
were outside this reassessment.
