# ToothPic V2 dataset audit and reconstruction proposal

This is the earlier audit and reconstruction proposal. Its source-selection
and merge recommendations were superseded by the
[V2 source-selection decision](DENTAL_V2_SOURCE_DECISION.md). The source
observations below remain useful as historical evidence.

The current V2 inventory contains **2,709 photo families**. There are 1,072
with known V1 links and 1,637 without. Both are eligible. The reconstruction
preflight selects **3,598 families across six classes**, plus up to **649
plaque groups** before cross-source deduplication and quality gates. The main
gains are explicit plaque, broader ulcer coverage and school-photo recovery.
The main tradeoff is giving up weak or redundant caries and calculus targets
from V1. This is a proposal for `feat/multi-condition-detection`. The official
dataset and training were outside the scope of this audit.

All build decisions are automatic. Unresolved labels have a machine-readable
reason and stay out of the targets or metrics they cannot support. There is
no manual review, screening or annotation queue.

## What the annotations describe

I read 56,301 source observations from the V1 registry's original evidence,
its candidate adapters and the three V2 sources. I inspected 262 annotated
panels, 20 cross-source pairs, 60 plaque and background examples, and the
school projection sheet. The samples span box areas and families. They
identify failure modes and conventions. Estimating missed disease prevalence
would require exhaustive references. The
[sample index](../../ml/runs/detection/v2_reconstruction_audit/sample_index.csv)
identifies the source members and families.

### V2 geometry

The entries are 10th / 50th / 90th percentiles on one example per source,
class and strong family. Area is a percentage of the image. Aspect is
normalized width divided by normalized height. Density is boxes per
positive image. The example prefers a non-training export member when a
source split is known, then lexical member name. This is a measurement
sample and does not certify image originality.

| Source | Condition | Families | Area % | Aspect | Density |
| --- | --- | ---: | --- | --- | --- |
| BMC | Caries | 208 | 0.13 / 0.64 / 2.04 | 0.37 / 0.72 / 1.32 | 1 / 3 / 8 |
| BMC | Calculus | 109 | 0.06 / 0.75 / 3.52 | 0.36 / 0.70 / 1.33 | 1 / 3 / 6 |
| BMC | Gingivitis | 258 | 0.21 / 3.03 / 19.90 | 0.46 / 1.24 / 3.56 | 1 / 2 / 4 |
| OralScan | Caries | 490 | 0.52 / 1.53 / 3.69 | 0.40 / 0.62 / 0.96 | 1 / 2 / 6 |
| OralScan | Calculus/plaque | 273 | 0.49 / 1.17 / 3.29 | 0.35 / 0.59 / 0.96 | 1 / 2 / 7 |
| OralScan | Gingivitis | 276 | 0.61 / 1.24 / 2.83 | 0.38 / 0.60 / 0.90 | 1 / 4 / 9 |
| OralScan | Hypodontia | 311 | 1.43 / 3.12 / 6.51 | 0.36 / 0.65 / 1.18 | 1 / 2 / 3 |
| OralScan | Mouth ulcer | 42 | 0.30 / 0.94 / 4.45 | 0.56 / 0.83 / 1.65 | 1 / 1 / 2 |
| OralScan | Discoloration | 426 | 0.68 / 1.78 / 4.39 | 0.28 / 0.50 / 0.81 | 1 / 4 / 12 |
| Sonata | Caries | 533 | 0.66 / 2.35 / 12.34 | 0.45 / 0.71 / 1.19 | 1 / 2 / 5 |
| Sonata | Calculus | 531 | 0.88 / 2.11 / 5.81 | 0.35 / 0.52 / 0.85 | 1 / 4 / 9 |
| Sonata | Mouth ulcer | 125 | 0.45 / 1.72 / 8.21 | 0.50 / 0.73 / 1.17 | 1 / 1 / 2 |
| Sonata | Discoloration | 135 | 1.05 / 2.62 / 6.85 | 0.32 / 0.53 / 0.83 | 1 / 1 / 11 |

The [geometry CSV](../../ml/runs/detection/v2_reconstruction_audit/v2_geometry.csv)
adds center distributions, edge incidence and same-class overlap. Median
centers are near the image midpoint in most cells. Discoloration and
hypodontia boxes are typically vertical tooth/site regions. OralScan caries
has 12% of boxes within 1% of an edge versus 3.4% for BMC. Same-class IoU
above 0.5 within a representative image is uncommon. Cross-source agreement
is far worse than the within-source overlap suggests.

- **OralScan.** Keep hypodontia gap boxes, affected-tooth discoloration and
  local ulcer/caries. Gingivitis is usually a site beside a tooth.
  Hypodontia also includes broader gaps and multi-site spans. The downloaded
  export declares 640x640 stretching and no augmentation at export. It
  contains upstream rotations, border fill and severe color damage, such as
  `gingivitis-837` and `hypodontia-547`. Use its rasters for training only
  where an eligible native sibling is unavailable. Fibroma, generic lesion
  and leukoplakia occur in 43, 134 and 279 families. Keep these targets as
  out-of-scope evidence. [Overlays 1](../../ml/runs/detection/v2_reconstruction_audit/v2_01.jpg) |
  [Overlays 2](../../ml/runs/detection/v2_reconstruction_audit/v2_02.jpg) |
  [Other lesions](../../ml/runs/detection/v2_reconstruction_audit/other_oralscan_01.jpg)
- **Sonata.** All 6,206 shapes are rectangles. Ulcer boxes are usually local
  and discoloration frequently uses one affected tooth per box. Caries and
  calculus often use whole-tooth extents. On identical `77.jpg` /
  `Dental_Diseases_Caries_52`, BMC marks local caries and Sonata calls several
  of the same teeth calculus. On `(1226).jpg` / `Dental_Diseases_Calculus_70`,
  both mark caries on different teeth. Keep ulcer and discoloration geometry.
  Keep Sonata calculus and general caries as presence/coarse evidence.
  Allow Sonata caries boxes as tagged coarse training-only school rescue.
  [Overlays](../../ml/runs/detection/v2_reconstruction_audit/v2_03.jpg) |
  [Exact pairs](../../ml/runs/detection/v2_reconstruction_audit/pairs_02.jpg)
- **BMC.** Use mask 1 for gingivitis, 2 for calculus, and **3 and 4 for
  caries** per the visual and filename evidence and the project decision.
  Preserve both raw codes. Take connected components on their caries union
  so adjacent code fragments on one lesion do not generate separate boxes.
  Keep disconnected lesions. Gingivitis masks span small papillae or long
  gum bands. The 3,365 files collapse to 367 families with many rotated,
  padded and color-altered copies. Use mask geometry as primary evidence
  on aligned, suitable photos. [Mask evidence](../../data/detection/v2_working/mask_code_evidence.json) |
  [BMC and OralScan pairs](../../ml/runs/detection/v2_reconstruction_audit/pairs_01.jpg)
- **Exact and geometric overlap.** For 37 exact BMC/Sonata calculus
  families, the median of photo-level median best box IoU is 0.223 BMC to
  Sonata and 0.213 in reverse. On 61 exact caries families it is 0.203 and
  0.240. One OralScan/Sonata discoloration pair has four boxed teeth
  versus one. The paired ulcer examples show closer boundaries.
  [Exact pair metrics](../../ml/runs/detection/v2_reconstruction_audit/exact_pair_geometry.csv) |
  [OralScan/Sonata pairs](../../ml/runs/detection/v2_reconstruction_audit/pairs_03.jpg) |
  [Discoloration pairs](../../ml/runs/detection/v2_reconstruction_audit/pairs_04.jpg)

There are 18 empty BMC masks, 205 Sonata records with zero shapes and
414 empty OralScan files. Another 759 OralScan files have labels but no
unambiguous active class. Empty files and other-condition labels say
little about absence. Exact photos with different boxed teeth also show
incomplete localization within recorded classes. That is a separate
problem from having too few positive families.

## Source decisions and projected coverage

V1's selected YOLO11s scored 0.127 box mAP50-95 on test. Calculus AP50 was
0.109 and discoloration 0.191. Ulcer image recall at 0.25 was 0.849 while
its box AP50 was 0.523. The same-population ODS caries holdout fell from
0.780 to 0.493 image AP in the frozen-head study. V1 had 3,444 training
calculus targets supported only by a combined stain label. It had no
independent plaque transfer AP. V1 standard loss beat partial loss
(0.150 vs 0.077 validation mAP50-95), with the same incomplete references.
The previous partial-loss comparison does not establish V2 negative labels.
[Training report](../DETECTION_TRAINING.md) |
[Source quality study](../ml/DENTAL_SOURCE_QUALITY.md) |
[Failure map](../ml/DENTAL_FAILURE_MAP.md)

| Source / subset | Decision and evidence |
| --- | --- |
| Teeth Detection v2 plaque | Promote explicit plaque polygons. All 649 filename groups have positives, yielding 1,322 bounds on one annotated variant per group. Median area 0.55%, aspect 1.17 and density 1. The sample shows local tooth-surface patches and contiguous cervical bands. The 8,158 files include stretched and contrast-adjusted rasters, flips, and exposure variants. 267 filename groups span source splits. Five representatives verified against V2 and an earlier check found 52 against V1. Keep variants together. Train only unless a suitable original is recovered. 649 is an intake ceiling. [Overlays](../../ml/runs/detection/v2_reconstruction_audit/plaque.jpg) |
| ODS plaque | Keep as a separately tagged macro-domain reserve. 670 families and 1,276 boxes, with median area 5.96% and 82.8% of boxes touching an edge. The sample includes partial tooth surfaces at extreme close range. Its dataset permission is unresolved in the register. Keep outside the default build. If permission is established, use as a separate localization transfer panel or scoped fallback. Leave ODS caries and calculus out of the default pool. [Overlays](../../ml/runs/detection/v2_reconstruction_audit/recovery_06.jpg) |
| OralTriD and Autooral | Promote OralTriD benign-ulcer OBU polygons, 199 families and 351 boxes, with no strong link to the V2 pool in the joined graph. They add varied views and multiple ulcers. Keep OLK and OLP outside the target set. Reserve Autooral's 341 families and 1,525 component boxes for academic/scoped use. Its macro images and density of three versus one for OralTriD change the localization task. [OralTriD](../../ml/runs/detection/v2_reconstruction_audit/recovery_08.jpg) | 
| LESI | Promote local calculus, caries and ulcer polygon bounds, plus gingival-region evidence. Calculus has 473 source families with median area 0.64%, close to BMC 0.75%. Some caries polygons are broad. LESI gingivitis mixes gum bands and sites. Keep the native geometry with a source convention tag and use original rasters where recoverable. [Overlays](../../ml/runs/detection/v2_reconstruction_audit/recovery_04.jpg) |
| GingivitisSeg | Promote up to 500 families including priority school matches from 948 geometric families. Median 3.32% box area aligns with BMC regional coverage. Keep contiguous mask extents rather than creating artificial tooth boxes. Verify secondary-image terms against the register. [Overlays](../../ml/runs/detection/v2_reconstruction_audit/recovery_03.jpg) |
| DentalModel v2, LnA v6, Missing Tooth v6 | Promote gap/site evidence and DentalModel/LnA tooth-discoloration evidence. Their hypodontia pools have 120, 79 and 312 strong families, with 87, 50 and 184 already on the V2 graph respectively. DentalModel/LnA add seven selected hypodontia families after OralScan/Missing Tooth priority. This is useful but limited diversity. Require original siblings for holdout. Leave LnA broad caries/calculus outside the primary box pool. [DentalModel](../../ml/runs/detection/v2_reconstruction_audit/recovery_02.jpg) |
| YOLO Dental, focused calculus and Oral Diseases 2 | Promote up to 450 YOLO Dental caries families. Keep eligible school matches with an explicit exception to caps. Its local boxes include small lesions and nested coarse boxes on the same site. Keep the local authority shapes. Focused calculus and Oral Diseases 2 fill explicit deposit coverage gaps. Oral Diseases 2 also fills hypodontia, with other classes restricted to school rescue. The poor upstream variants in the sheets require a clean sibling or exclusion. [YOLO Dental](../../ml/runs/detection/v2_reconstruction_audit/recovery_08.jpg) |
| Kaggle, Seer and other recovery exports | Retain permitted local Kaggle caries/ulcer. Use Kaggle gingivitis/discoloration, Focused Discoloration, older Discoloritation and unambiguous Dental Dataset labels for school rescue. Use Seer discoloration as tooth geometry only through an eligible color-preserving raster. Keep HI BOGI caries for school rescue only due face framing and scale. Its D0 tags supply neither tooth-wide absence nor all-class negative supervision. Keep the private Hypodontia export and non-selected generic detector sources as evidence only. Teeth Calculus is school rescue only. [Recovery overlays](../../ml/runs/detection/v2_reconstruction_audit/recovery_03.jpg) |
| Dental Dataset combined calculus/stain | Remove from strict calculus and discoloration targets even on school photos. Retain raw label and geometry as ambiguous evidence. Sample boxes include whole stained teeth, multi-tooth areas and a single occlusal surface. [Overlays](../../ml/runs/detection/v2_reconstruction_audit/recovery_01.jpg) |
| School Normal and MIO | Preserve the school-normal cohort for separate false-alarm reporting against its folder label. Images include tongue-only views, partial dentition and dark/restored-looking teeth. Use MIO healthy gingiva for gingivitis-negative training and a family-held false-alarm cohort scoped to that class. The sample shows largely frontal views, so cap MIO at 10% of training presentations. Hold out all other class negatives. [School normals](../../ml/runs/detection/v2_reconstruction_audit/school_normal.jpg) |
 
The [native geometry CSV](../../ml/runs/detection/v2_reconstruction_audit/native_geometry.csv)
covers the recovery sources. Additional inspected sheets cover
[LnA](../../ml/runs/detection/v2_reconstruction_audit/recovery_05.jpg),
[Oral Diseases 2](../../ml/runs/detection/v2_reconstruction_audit/recovery_07.jpg)
and [MIO](../../ml/runs/detection/v2_reconstruction_audit/healthy_gingiva.jpg).
The [source register](../DATASETS.md) records known terms and unresolved
rights. Keep unestablished uses out of the resulting export. Preflight
counts include candidate availability before source-rights exclusions.

### Families and boxes

V1 uses accepted source boxes. Current V2 box estimates use one source per
family and class in BMC, OralScan, Sonata order. The preflight joins the
saved strong V1/V2 graphs through verified V1 membership and exact raw
hashes. That joins 21 previously separate V2 families. It then chooses one
authority per class and family using the policy below. Estimates precede
media gates, current-rights eligibility, projection, BMC component union,
conflict suppression and split assignment.

| Condition | V1 frozen families / boxes | Current V2 families / boxes | Proposed V2 families / boxes |
| --- | ---: | ---: | ---: |
| Caries | 5,944 / 17,386 | 911 / 2,659 | 1,277 / 4,288 |
| Calculus | 2,191 / 8,727 | 567 / 2,456 | 711 / 2,907 |
| Hypodontia | 661 / 1,175 | 311 / 549 | 640 / 1,041 |
| Mouth ulcer | 944 / 2,711 | 161 / 242 | 583 / 1,029 |
| Tooth discoloration | 589 / 3,637 | 519 / 2,795 | 719 / 3,499 |
| Gingivitis | 1,439 / 4,284 | 375 / 1,081 | 1,149 / 3,039 |
| Plaque | 660 / 1,285 | 0 / 0 | Up to 649 / 1,322 |
| Calculus/plaque combined | Outside taxonomy | 273 / 866 | Evidence only |

The six-class replay selects **3,598 distinct families and 15,803 box
proposals**. Including plaque, the intake ceiling is **4,247 families**
before joining its graph. Classes overlap. The table includes gingivitis
regional and site evidence, and a small coarse school caries reserve.

| Selected authority | Caries | Calculus | Hypodontia | Ulcer | Discoloration | Gingivitis | Plaque |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OralScan | 252 | | 309 | 34 | 426 | 112 | |
| Sonata | 8 | | | 53 | 80 | | |
| BMC | 207 | 109 | | | | 258 | |
| LESI | 234 | 427 | | 263 | | 208 | |
| YOLO Dental | 450 | | | | | | |
| Oral Diseases 2 | 73 | 163 | 129 | 13 | 76 | 71 | |
| Missing Tooth v6 | | | 146 | | | | |
| DentalModel + LnA | | | 7 | | 45 | | |
| OralTriD | | | | 199 | | | |
| GingivitisSeg | | | | | | 500 | |
| Seer | | | | | 59 | | |
| Kaggle | 18 | | | 21 | | | |
| Dental Dataset school rescue | 35 | | 49 | | 18 | | |
| Focused / older narrow recovery | | 12 | | | 15 | | |
| Teeth Detection | | | | | | | <=649 |

The [detailed contribution CSV](../../ml/runs/detection/v2_reconstruction_audit/reconstructed.csv)
has box counts by authority. [Current vs proposed chart](../../ml/runs/detection/v2_reconstruction_audit/proposed_balance.png)

### Recovering the school dataset

The original school archive has 4,375 files and **1,215 strong families**
in the joined graph. There are 485 school families represented in V2
and **848** linked to at least one active source-native box. The source
policy replay retains **834** of the latter before media/geometry gates.
The last column includes any active spatial class present in a linked
candidate. It does not require it to match the school folder.

| School folder | Files | Families | Linked to V2 | With candidate source boxes |
| --- | ---: | ---: | ---: | ---: |
| Caries | 219 | 182 | 177 | 182 |
| Calculus | 1,296 | 141 | 81 | 107 |
| Hypodontia | 1,251 | 236 | 99 | 209 |
| Mouth ulcer | 265 | 197 | 66 | 197 |
| Discoloration | 1,058 | 198 | 80 | 174 |
| Normal | 286 | 282 | 0 | 0 |

Folder counts overlap at family level. School supplies neither plaque nor
gingivitis folder targets. Preserve archive path, SHA-256, folder label
and family ID for all members. Prefer an eligible original school photo
where native boxes project directly. A non-original or unusable file retains
its identity and can use a clean sibling. Keep unmatched school image labels
and saved teacher boxes as provenance, outside the first detector's targets.

The school ZIP supplies no fixed split or boxes. Preserve the historical
classification cohorts by notebook recipe, ordered member list and archive
hash wherever reproducing them is possible. The
[EfficientNet notebook](../../ml/notebooks/03_Matthew%20Ico_EfficientNet.ipynb)
uses a seeded stratified 70/15/15 split. Define the new school detection
cohort from eligible original school-linked families in V2 test. Where a
historical school benchmark is reused for model comparison, reserve its full
photo/split groups or mark exposed rows. The
[school projection sheet](../../data/audits/school_original_recovery_probe_v1/sample.jpg)
shows useful native geometry and also padded rasters that must fail the
holdout test.

## Automatic construction

1. **Normalize source evidence.** Reuse `build_dental_registry.py` and
   `dental_dataset_inputs.Inputs`. Extend `audit_v2_candidates.source_records`
   to include Sonata rectangles and OralScan spatial labels, retaining raw
   strings and out-of-scope classes. Use the same source adapter contract
   for Teeth Detection polygons, school members and MIO. Read native
   shapes or registry `original` records. Compacted V1 archives may have
   lost individual rasters. Use the saved verified native-to-raster
   transform when its destination is available and hash-verified.
   Preserve original coordinates, source member path, annotation reference,
   source split, image hash and annotation hash. V1's merged boxes do not
   serve as V2 annotation authority.
2. **Match before selecting.** Reuse `photo_graph`, saved exact/SIFT/ORB
   edges and the same matching code for uncovered cross-pool pairs.
   Strong edges form photo families and broader related edges form
   indivisible split groups. Use the existing strong ORB correlation
   >=0.95, 35 inliers and 0.50 inlier fraction. Keep plaque filename
   variants together regardless of provider split and join any known
   capture groups. A filename token alone does not establish patient
   identity. Rerun the independent cross-split search after selecting
   representatives. Join new linked groups and reallocate until no
   known cross-split match remains.
3. **Choose one raster per family.** Reuse `quality_decision`,
   `originality` and `representative_rank` in `dataset_quality.py`.
   Reject unreadable images, existing confirmed severe flags, extreme
   exposure, uniform images and guarded extreme warm clipping. Prefer an
   eligible verified original carrying projectable positives, with clean
   school originals winning otherwise comparable ties. Reject known
   augmentations. Restrict unverified clean fallbacks, stretched exports
   and contrast-adjusted exports to train. Require positive evidence of
   acceptable originality for holdout. Leave Qwen disabled. The mechanical
   checks can miss renders, collages and upstream edits. The overlays
   make that limitation visible without creating a human screening step.
4. **Choose authority by family and class.** An earlier eligible source
   wins on overlapping geometry. A fallback can supply a distinct site or
   the class if an earlier source lacks usable spatial evidence.
   - **Caries, local lesion** BMC, LESI, OralScan, YOLO Dental, Kaggle.
     School-only fallback in order is Sonata, Dental Dataset, Oral
     Diseases 2 and HI BOGI. Tag this fallback coarse/train-only unless
     independent compatible local evidence exists.
   - **Calculus, visible deposit** BMC, LESI, focused calculus, Oral
     Diseases 2. Teeth Calculus is school rescue. Retain broad Sonata
     boxes and combined stain proxies as non-spatial evidence.
   - **Hypodontia, visible missing-tooth site** OralScan, Missing Tooth,
     DentalModel, LnA, Oral Diseases 2. Dental Dataset missing tooth
     is school rescue. Do not infer cause of absence. Keep native gap
     widths and distinguish source site conventions from broad spans in
     evaluation. Avoid converting a rectangle into a guessed tooth count.
   - **Mouth ulcer, lesion** OralTriD OBU, LESI, Sonata, OralScan, Kaggle.
     Oral Diseases 2 is school rescue.
   - **Discoloration, affected tooth** OralScan, Sonata, DentalModel, LnA,
     Seer. Focused Discoloration, Discoloritation, Kaggle, Oral Diseases 2
     and Dental Dataset are school rescue. Reject known severe color
     changes. For altered-raster color labels, require a geometrically
     aligned sibling without known color distortion and retain color
     provenance. Treat broad school rescue as training-only.
   - **Gingivitis, site or continuous gum region** BMC, GingivitisSeg,
     LESI, then OralScan. Keep mask-component and site-box conventions
     tagged for scoring. Kaggle and Oral Diseases 2 serve school rescue.
     A contiguous annotated band remains one extent.
   - **Plaque, annotated tooth-surface patch or band** Teeth Detection
     polygons only for the default build. No label from OralScan's combined
     category contributes here.
5. **Resolve conflicts automatically.** Reuse `project_boxes`,
   `same_region`, containment and distinct-instance handling from
   `merge_family_refined`. A verified direct transform to the selected
   raster is mandatory. Broader/transitive matching alone authorizes
   neither projection nor pseudo ground truth. Use the authority's
   coordinates on agreeing sites instead of unioning extents. Keep
   distinct boxes from compatible sources when verified and separate.
   A broad box that covers several local targets remains linked evidence.
   Do not split it synthetically. For incompatible labels from different
   sources on the same tooth-surface site, the declared local lesion or
   deposit annotation outranks a tooth-level proxy. Use existing
   same-region IoU/containment to detect candidates for this rule, with
   the annotation convention controlling whether a conflict exists.
   If equally ranked local sources disagree, withhold the competing
   targets unless they have independent compatible support. Log
   `label_conflict` and retain both originals. Distinct sites or different
   structures such as the tooth and gingival margin can coexist.
6. **Record supervision scope.** Use states `positive_local`,
   `positive_region`, `present_box_unknown`, `verified_negative`
   and `unknown` per class, with region ignore evidence. Scope is a
   claim the source can support, not an inference from blank pixels.
   OralScan's calculus/plaque and Dental Dataset's calculus/stain
   preserve the combined name and box, with both possible classes
   unknown at that region unless separately supported. Missing-class,
   opaquely labeled and empty positive-only files do not create
   negatives. Retain trustworthy boxes and mask uncertain supervision
   where labels conflict. Zero-box training rows require a scoped
   negative. Scope for MIO is gingivitis only. School Normal supplies
   a separate false-alarm cohort against the folder label.
7. **Prioritize school, then cap.** Recover all compatible source-backed
   school families that survive the gates, even if their V1 link is
   known. Then cap YOLO Dental caries at 450 and GingivitisSeg at 500
   total families by authority, counting school picks first. Exempt
   school families from the cap if they exceed it. Fill the remainder
   in stable SHA-256 order salted by seed 42. Preserve other useful
   targets on a family whose source/class exceeds its cap.

## Split, train and evaluate

- **Split.** Allocate broader split groups with seed 42 and 80/10/10
  family-count targets. Stratify by positives, authority source and school
  membership. Pin holdout eligibility first. If a group has an eligible
  original and train-only relatives, holdout materializes only the original
  and excludes the entire group from training. Extract the school cohort
  and source challenge cohorts before training and freeze IDs, labels,
  scopes, and exclusion counts. For source holdout, remove every family
  linked to that source from training, including other source copies.
  Report achieved split counts and class/source shortages. Use at least
  20 original positive families for a standalone source/class metric as
  in the prior failure map. State the count when coverage falls short.
- **First training run.** Reuse YOLO11s at 640px, the same base pretrained
  weights, seed 42, 50 epochs and batch 8 as the V1 reference, with the
  training schedule pinned for the matched comparison. Use modest
  translate/scale, feasible horizontal flip and small exposure changes on
  train only. Disable mosaic, mixup, copy-paste, vertical flips and strong
  hue changes in the first V2 model. Transform boxes and ignore regions
  together. Sample by family with natural prevalence after source caps.
  Track batch exposure and make source-balanced sampling an explicit
  configuration if rare classes starve. Run no hyperparameter sweep
  before building and validating the dataset.
- **Loss.** Extend `partial.ScopeTrainer` to consume explicit V2 scopes.
  Train assigned positives and their box regression. For a localized
  class, unmatched anchors contribute background loss except where
  known ambiguous, missing-instance or out-of-scope regions mask that
  class. Mask absent classes unless there is an applicable scoped
  negative. MIO contributes negative weight to gingivitis only.
  Image-only positives stay outside this detector's loss. Add tests for
  boxes/scopes under letterbox and flip, and background-only batches.
- **Score.** Report one-to-one localization recall at IoU 0.50 and 0.75,
  matched IoU, and size-stratified errors for known boxes. Include
  image-level positive recall, support by class/source, and false alarms
  per image on scoped negative cohorts. Report strict AP where closed
  class coverage is established. Otherwise mark conventional AP as
  agreement with the available references. Give gingivitis regional and
  site cohorts separate scores. Report school detection and school
  folder-label results separately. If too few eligible original plaque
  photos can be recovered, show plaque training coverage and mark its
  strict holdout score unavailable. Never substitute augmented plaque
  export images into the primary test.
- **Compare with V1.** Use the same compatible locked images and reference
  boxes. An unseen comparison excludes every family exposed to either
  model, including V1 train aliases. The saved graph already found 11
  strong groups spanning V1 splits. Keep old metrics as historical
  results. Where the published checkpoint cannot supply a sufficiently
  large shared unseen population, train a V1-label baseline and V2 with
  common family holdouts and the same initialization. Pick thresholds
  and checkpoints on validation. Judge the change using per-class
  localization, source/size slices and scoped false alarms alongside
  aggregate performance.

## Implementation sequence and acceptance gates

| Step | Existing code to extend | Output and check |
| --- | --- | --- |
| Source policy and preview | `scripts/dental/audit_v2_candidates.py`, `scripts/dental_dataset_inputs.py`, `scripts/build_dental_registry.py` | Versioned sources, geometry/scope normalization, 4,375 verified school identities, source hash table and deterministic preflight. Test BMC 3/4 union with adjacent and detached regions. Test combined and empty labels. |
| Graph and quality | `aidl_ml/detection/dataset_families.py`, `dataset_quality.py`, `scripts/audit_dental_split_leakage.py` | Family and split-group map, quality reason codes and match evidence. Verify exact, strong and broader links separately. Check one raster per photo family and original-only holdout. |
| Merge and allocate | `aidl_ml/detection/family_merge.py`, `dataset_pipeline.py`, `scripts/build_dental_pooled_splits.py`, `scripts/build_dental_dataset.py` | Select a staged V2 build route and export source projections, school member map, conflict scores/reasons, scope and split assignments. Test same-site authority, preservation of distinct lesions and no silent shape unions. |
| Validate and freeze | `aidl_ml/detection/dataset_export.py`, `scripts/dental/plot_dental_canonical.py` | One V2 manifest, one derived YOLO export in a separate output root, cohort lock and coverage/exclusion report. Repeat dry run to compare stable IDs, all annotation/scope hashes and split hashes. Run export validator and cross-split check before promotion. |
| Training and evaluation | `aidl_ml/detection/partial.py`, `train.py`, `evaluate.py` | Scope smoke tests first, then controlled training with locked populations. Each metric report names the dataset and checkpoint hashes, exact cohort, label coverage and omitted/ignored predictions. |

The build is ready for training once it reproduces family, label, and split
hashes, represents all seven classes with explicit source positives, retains
school identities, exports one representative per family, and records zero
known cross-split matches. Evaluation readiness also requires usable
originals with adequate scope and coverage for each reported metric.
Remaining unknowns are upstream image transformations, incomplete disease
coverage, source rights, and patient identity. Each limits the strength of
the metrics independently of the number of photos.

### Local evidence

The [audit summary](../../ml/runs/detection/v2_reconstruction_audit/summary.json)
pins the manifests and graph used here. The evidence directory
`ml/runs/detection/v2_reconstruction_audit/` is gitignored because it contains
dental images. The local `audit_evidence.py`, `audit_supplements.py`,
`audit_plaque_families.py` and `estimate.py` read the existing data and generate
the samples, tables and estimates from the repo root. The plaque estimate
uses the 649 filename groups after representative dHash/SIFT checks, with
full cross-variant matching deferred to construction. Some compacted
archive samples use verified projection instead of their original raster.
