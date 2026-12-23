# Dental shortcut study

The study tests whether source appearance predicts disease labels and whether
source balancing, label masking or extra healthy gingiva improves transfer.
The [frozen dataset](../data/DENTAL_CANONICAL.md), Scan and selected checkpoints
remain unchanged. All new views and checkpoints are local research artifacts.

## What was tested

[`shortcut_study.py`](../../ml/src/aidl_ml/detection/shortcut_study.py) trains a
linear source classifier and seven-label heads on pinned ImageNet ResNet18
features. It compares the same 25-epoch head setup across ordinary sampling,
source-balanced sampling, masking ODS-only calculus positives, and adding the
candidate negatives. Masked labels contribute no loss. Other unlabelled pairs
remain weak negatives, so disease metrics measure agreement with recorded labels.

For each held source, every training photo in a matching family is removed.
The held-source evaluation uses only train and validation photos, with positive
labels tied to that source. Missing labels remain uncertain. The official test
split is used only to screen added images for duplicates. Exact hashes and ORB
matching among eight nearest frozen embeddings exclude likely duplicates. This
search can miss edited copies. The study also tests grayscale, center crop,
center masking and equal-area corner masking on a fixed validation sample.
Perturbations can remove real findings and clinically relevant color.

## Added negative candidates

[MIO](https://zenodo.org/records/22047269) by Izquierdo Vega and colleagues is
CC BY 4.0. The [associated study](https://doi.org/10.3390/biomedinformatics6040043)
describes clinically classified healthy gingiva and gingivitis photographs.
The original archives are `SANO.zip` and `GINGIVITIS.zip`, with MD5
`bf581c25aa846037b0cac4673de9df90` and `db12175001086a685a5aa1579c82b961`.
Only gingivitis is supervised. Other conditions are unknown. Numeric filename
prefixes group possible repeats. Patient identity is not independently verified.
The school archive's `Normal` folder supplies weak negative candidates for all
classes. A folder name cannot verify the absence of each finding.

Download the two archives from the Zenodo record into
`data/external/mio_22047269/`. The existing school archive is `data/dataset.zip`.
The study reads the archives directly. No images or derived checkpoints belong
in Git.

The study retained 507 MIO photos and 253 school normals after excluding 50 exact
and 14 geometric matches from 824 candidates. Group hashing assigned 525 to
training and 235 to the candidate holdout. The MIO holdout contains 106
gingivitis and 52 healthy-gingiva photos. The school holdout contains 77 photos.

[AIRC-LABDEN](https://data.mendeley.com/datasets/g8yhdvgjy2/3) and its
[second part](https://data.mendeley.com/datasets/xjs4bfgzj5/3) are promising
plaque candidates with dentist-reviewed severity labels. The two downloads are
about 20 GB combined and include augmented orthodontic views. The lowest
severity band includes mild plaque, so it cannot automatically serve as a
plaque-free class. Neither part was downloaded.

The existing [Teeth Detection v2](https://universe.roboflow.com/amir-hxydn/teeth-detection-xdkru-aqwzm/dataset/2)
archive is CC BY 4.0. Its 8,158 exports collapse to 649 filename groups. Every
label file has a plaque polygon. The exports were stretched, contrast adjusted
and augmented. The study selects one deterministic export per filename group,
groups possible related views by the first filename segment, and checks for
matches against the existing images. These candidates are training-only.
Other classes and plaque absence remain unknown. The source supplies no
verified plaque-free negatives.

[The preliminary plaque comparison](../../ml/results/dental_shortcut_plaque_preliminary_v1.json) retained
607 candidates after 42 geometric matches. Of these, 514 were assigned to
training. Held-ODS plaque AP rose from 0.626 to 0.661, while frozen validation
plaque AP fell from 0.648 to 0.556. Held-ODS macro AP fell from 0.491 to 0.484.
The candidate has no confirmed negative pairs. A second check uses the existing
registry's dHash and geometric verifier and blocks entire linked prefix groups
before full-model training. The preliminary comparison does not apply that block.

The verifier found 52 linked photos in 18 of 24 prefix groups. Blocking those
groups left 32 candidates, with 31 assigned to training. In the
[clean comparison](../../ml/results/dental_shortcut_plaque_clean_v1.json),
held-ODS plaque AP rose from 0.626 to 0.646, but frozen validation plaque AP fell
from 0.648 to 0.597 and held-ODS macro AP fell from 0.491 to 0.483. The full-model
pilot excludes this source.

## Source and negative results

The [study results](../../ml/results/dental_shortcut_study_v1.json) and
[paired results](../../ml/results/dental_shortcut_pairs_v1.json) contain the
per-class metrics and source breakdowns. The source probe recognized 8 primary
sources with 87.8% accuracy and 79.6% balanced accuracy. The majority baseline
was 38.2%. Predicting disease from source prevalence alone reached 0.589 macro
image AP on validation. The existing classifier reached 0.786 on the same labels.
Source recognition and score correlations show a shortcut opportunity. The
classifier's gingivitis scores correlated 0.890 with source-derived prevalence,
and plaque scores 0.822. These associations cannot establish how much any
individual prediction relies on source appearance.

Plaque is the clearest data gap. ODS supplied 488 of 497 training positives.
Gingivitis had 697 of 1,120 from `gingivitisseg`. In the source sheets,
ODS often showed tight tooth crops while HI BOGI often showed a face and gloves.
The school normal examples varied from teeth to other mouth views.

Each positive is counted under one supporting source in this breakdown.

| Class | Largest source | Positive images | Share |
| --- | --- | ---: | ---: |
| Caries | `dental_dataset` | 1,572 / 4,813 | 32.7% |
| Calculus | `lesi` | 364 / 645 | 56.4% |
| Hypodontia | `dental_dataset` | 315 / 605 | 52.1% |
| Mouth ulcer | `autooral` | 249 / 736 | 33.8% |
| Discoloration | `sultan` | 136 / 506 | 26.9% |
| Gingivitis | `gingivitisseg` | 697 / 1,120 | 62.2% |
| Plaque | `ods` | 488 / 497 | 98.2% |

The following macro AP averages classes with at least five positives and five
unlabelled examples in each evaluation. Each held source has a different class
mix. `Curated` masks ODS-only calculus positives. `Extra` adds the candidate
training photos to curated, source-balanced training.

| Evaluation | Baseline | Balanced | Curated | Extra |
| --- | ---: | ---: | ---: | ---: |
| Frozen validation | 0.668 | 0.670 | 0.660 | 0.673 |
| Held ODS | 0.484 | 0.480 | 0.480 | 0.492 |
| Held Kaggle | 0.672 | 0.693 | 0.705 | 0.707 |
| Held oral_diseases_2 | 0.667 | 0.677 | 0.676 | 0.672 |

The candidate holdout is more informative for gingivitis. The curated head's
MIO AUC rose from 0.410 to 0.694 with extra data, and visual-pair ranking rose
from 0.558 to 0.769 across 52 pairs. At 0.5, recall was 0.943 and the false
positive rate on healthy gingiva was still 0.808. The MIO source appeared in
training, so this is a within-source result. Other held-source results are mixed.
No head or dataset change was promoted.

Eight matched MIO pairs were inspected visually. Several show similar frontal
views with different gum color, while others differ in flash, crop or retractors.
The pairs use visual similarity and have no established patient pairing. The
inspection did not verify clinical labels. A local sheet is saved as
`ml/runs/shortcut_study_v1/mio_pairs.jpg`.

The existing classifier's visually matched same-source pairs ranked correctly
in 0.898 of 118 caries pairs, 0.710 of 138 calculus pairs and 0.829 of 82 plaque
pairs. Their unlabelled partners can contain the finding. Grayscale reduced
sample AP from 0.830 to 0.657. The center crop scored 0.807, and center and
corner masking scored 0.786 and 0.827. Those perturbations also change useful
visual information. The sample
contains 236 positive-selected validation photos.

[Gray-world white balance](../../ml/results/dental_shortcut_color_v1.json) reduced
sample AP from 0.830 to 0.775. The CPU-refitted source probe fell from 0.835 to
0.771. This color adjustment has no demonstrated benefit for deployment.

The study ran before the `paired` and `color` stages and threshold precision and
F1 fields were added. The recorded study hash is the earlier file hash. The
tracked results derive those fields from saved counts and record the raw report
hash. The training procedures stayed unchanged. The color stage refits the
source probe on CPU with the same seed.

## Teacher-box pilot

[`study_dental_teacher_geometry.py`](../../scripts/dental/study_dental_teacher_geometry.py)
compares original boxes with teacher proposals on identical selected training
photos. It keeps distinct unmatched boxes and replaces only a same-class,
one-to-one match with IoU at least 0.2 and teacher confidence at least 0.35.
The student excludes ODS families. Evaluation includes non-ODS validation and
an ODS challenge using ODS reference boxes. The existing teacher was trained
with ODS data, so the challenge is not independent of the teacher. Proposals
have no clinical verification.

The [five-epoch results](../../ml/results/dental_teacher_geometry_v1.json) used
1,200 training photos and 1,363 matched proposals. Teacher boxes raised non-ODS
validation mAP50-95 from 0.0493 to 0.0626. ODS challenge mAP50-95 fell from
0.0176 to 0.0138. The proposal sheets showed many nearly overlapping boxes and
some shifts around small lesions. The pilot does not support replacing labels.
Epoch histories are included in the result file.

## Full classifier transfer pilot

[`classifier_transfer.py`](../../ml/src/aidl_ml/detection/classifier_transfer.py)
uses the existing ResNet18 trainer for two equal-length runs. Both use fixed
source-weighted draws and exclude the held source's families. The second adds
scoped MIO labels and weak school normals. Checkpoints are selected on the
remaining validation photos. The held source and candidate holdout are scored
after selection. The candidate holdout shares its source with training.
Temporary resized archive images are removed when the run ends.

In the [ODS pilot](../../ml/results/dental_classifier_transfer_ods_v1.json),
non-ODS validation macro AP moved from 0.818 to 0.807. Held-ODS caries AP rose
from 0.465 to 0.508, while calculus fell from 0.325 to 0.286 and plaque from
0.578 to 0.560. The non-ODS validation macro excludes plaque, which has no
positive labels in that view. On 52 visually matched MIO pairs, gingivitis ranking rose from
0.558 to 0.692. MIO AUC rose from 0.498 to 0.695, with a false positive rate of
0.865 at 0.5. The baseline flagged every healthy MIO photo. The full model shows
a useful within-source signal, with substantial errors and mixed ODS transfer.
No checkpoint or dataset was promoted. The held-source option was added after
the ODS run and leaves its training and selection logic unchanged.

In the [oral_diseases_2 pilot](../../ml/results/dental_classifier_transfer_oral2_v1.json),
the same mixed recipe raised held-source gingivitis AP from 0.696 to 0.714 and
recall at 0.5 from 0.482 to 0.547. Hypodontia AP fell from 0.884 to 0.732.
Caries, calculus and ulcer AP also fell. This combination is too disruptive to
use as the general training recipe. The next comparison keeps the original
training draws fixed and changes only the gingivitis supervision on MIO photos.
Both arms see the same MIO pixels, with all MIO labels masked in the control.

The [scoped Kaggle pilot](../../ml/results/dental_classifier_transfer_scoped_kaggle_v1.json)
improved MIO gingivitis AUC from 0.517 to 0.774 and matched-pair ranking from
0.462 to 0.750. On held Kaggle, gingivitis AP fell from 0.975 to 0.963 and F1
at 0.5 fell from 0.896 to 0.850. Non-Kaggle validation macro AP fell from
0.750 to 0.738. The MIO improvement did not transfer to this source. The
scoped training view stays in research, and the selected model remains unchanged.

## Hard-negative and source-cue follow-up

[`classifier_transfer.py`](../../ml/src/aidl_ml/detection/classifier_transfer.py)
supports two additional experimental views. `hard_negatives` gives school normals
all-zero targets and gives the other classes full negative weight on single-positive
photos. Explicitly ambiguous classes remain masked. `mio_all_zero` compares
gingiva-only supervision with all-zero targets on the healthy MIO folder.
Gingivitis-positive MIO images retain their scoped positive label. Both comparisons
use identical photo draws within each pair of runs.

I inspected 36 healthy and 36 gingivitis MIO photos from distinct filename groups
within each folder. Most are frontal views. Some have strong color shifts,
retractors or limited views of the back teeth. The healthy-gingiva folder does
not independently establish the absence of every other condition. All-zero labels
are an explicit training assumption in this pilot. The local sheets are in
`ml/runs/shortcut_study_v1/mio_audit_healthy.jpg` and
`ml/runs/shortcut_study_v1/mio_audit_gingivitis.jpg`.

[`source_forensics.py`](../../ml/src/aidl_ml/detection/source_forensics.py)
uses a fixed, source-stratified sample of train and validation photos. It probes
dimensions and file properties, brightness, chromatic features, borders and
frozen image embeddings. It measures source prediction within each recorded
condition and within exact recorded label signatures. Exact signatures can be
small. The sample enriches positive conditions, so its AP is specific to this
sample. The held source and its known photo families are excluded from training.

The view comparisons cover white balance, an outer-eighth crop, square framing,
combined white balance and crop, fixed geometric and photometric augmentation,
and a small gradient-reversal source head. Crop removes the outer image region
and cannot identify semantic background. The augmentation tests use one fixed
transformed view per training photo and score original held-source photos.
Other normalization views are applied to both training and evaluation.

The [source report](../../ml/results/dental_source_forensics_v1.json) uses 1,469
photos. The balanced eight-source probe scored 0.765 on 200 validation photos.
Recorded labels alone scored 0.505. Matching complete recorded signatures left
121 validation photos and scored 0.587 for image embeddings and 0.281 for labels
alone. The signature subset has a 0.355 majority baseline. The two populations
differ, so their accuracy gap cannot be attributed entirely to disease labels.

File properties scored 0.540, color 0.430, brightness 0.260 and border statistics
0.430 on the balanced overall probe. Within caries, HI BOGI and Kaggle were
separable at 1.000 on 60 validation photos, with metadata alone at 0.970.
For mouth ulcers, Autooral and OralTriD scored 1.000 on 50 photos. Pairwise
results include sample counts for every class and source pair. The inspected
source sheet shows close ODS crops and glove or face views in HI BOGI. The
school `Normal` sheet includes many tongue and partial-mouth views, which limits
what an all-zero label can establish. Its local sheet is
`ml/runs/shortcut_study_v1/school_normal_audit.jpg`.

A separate visual check inspected 64 family-distinct HI BOGI caries photos with
source boxes and enlarged box crops. Many frames include faces or gloves and
small tooth boxes. Some crops show dark tooth areas, while others are too blurry
to judge. One sample appears rendered. The four local sheets are under
`ml/runs/shortcut_study_v1/hibogi_visual/`. HI BOGI was left unchanged.

| View | Source accuracy | Held-source macro AP |
| --- | ---: | ---: |
| Original | 0.765 | 0.559 |
| White balance | 0.745 | 0.545 |
| Crop | 0.750 | 0.553 |
| Square | 0.730 | 0.517 |
| White balance and crop | 0.805 | 0.551 |
| Geometry augmentation | 0.785 | 0.546 |
| Photometric augmentation | 0.755 | 0.557 |

The held source is `oral_diseases_2`. The small gradient-reversal head scored
0.552 macro AP versus 0.559 without reversal. A fresh probe on its representation
scored 0.829 versus 0.823 without reversal. These are frozen-encoder pilots.
No normalization or adversarial head earned promotion.

The [hard-negative CNN pilot](../../ml/results/dental_hard_negatives_oral2_v1.json)
raised held-source caries AP from 0.643 to 0.662 and gingivitis from 0.729 to
0.742. Calculus fell from 0.597 to 0.587 and hypodontia from 0.859 to 0.846.
The experiment combines school and single-positive negatives, so it cannot
separate their effects. The [MIO all-zero pilot](../../ml/results/dental_mio_zero_oral2_v1.json)
raised held-source caries AP from 0.522 to 0.638 and gingivitis from 0.728 to
0.760, while calculus fell from 0.613 to 0.587. Checkpoints were selected on
non-held validation. Each comparison uses one seed.

The [held-Kaggle MIO pilot](../../ml/results/dental_mio_zero_kaggle_v1.json)
raised caries AP from 0.962 to 0.974. Gingivitis moved from 0.938 to 0.933,
and non-Kaggle validation macro AP fell from 0.754 to 0.710. The all-zero MIO
view remains experimental. Its gain on `oral_diseases_2` did not repeat across
the full set of metrics on Kaggle. No frozen data or selected checkpoint changed.

## Reproduce

From the repository root with the ML environment installed and pinned weights
available, use a new output directory for each run.

~~~bat
set PYTHONPATH=ml\src
ml\.venv\Scripts\python.exe -m aidl_ml.detection.shortcut_study cache --output ml\runs\shortcut_study_v1 --device cuda
ml\.venv\Scripts\python.exe -m aidl_ml.detection.shortcut_study study --output ml\runs\shortcut_study_v1 --device cuda
ml\.venv\Scripts\python.exe -m aidl_ml.detection.shortcut_study paired --output ml\runs\shortcut_study_v1 --device cpu
ml\.venv\Scripts\python.exe -m aidl_ml.detection.shortcut_study color --output ml\runs\shortcut_study_v1 --device cpu
ml\.venv\Scripts\python.exe -m aidl_ml.detection.shortcut_study plaque --output ml\runs\shortcut_study_v1 --device cpu
ml\.venv\Scripts\python.exe -m aidl_ml.detection.shortcut_study plaque_links --output ml\runs\shortcut_study_v1 --device cpu
ml\.venv\Scripts\python.exe -m aidl_ml.detection.shortcut_study plaque_clean --output ml\runs\shortcut_study_v1 --device cpu
ml\.venv\Scripts\python.exe scripts\dental\study_dental_teacher_geometry.py --output ml\runs\detection\shortcut_teacher_geometry_cached --device 0 --epochs 5 --batch 8 --limit 1200
ml\.venv\Scripts\python.exe -m aidl_ml.detection.classifier_transfer --cache ml\runs\shortcut_study_v1 --output ml\runs\classification\shortcut_transfer_pilot --epochs 6 --batch 64 --workers 2 --device cuda
ml\.venv\Scripts\python.exe -m aidl_ml.detection.classifier_transfer --cache ml\runs\shortcut_study_v1 --output ml\runs\classification\shortcut_transfer_oral2 --held-source oral_diseases_2 --epochs 6 --batch 64 --workers 2 --device cuda
ml\.venv\Scripts\python.exe -m aidl_ml.detection.classifier_transfer --cache ml\runs\shortcut_study_v1 --output ml\runs\classification\shortcut_transfer_scoped_kaggle --held-source kaggle --scope gingivitis --epochs 6 --batch 64 --workers 2 --device cuda
ml\.venv\Scripts\python.exe -m aidl_ml.detection.classifier_transfer --cache ml\runs\shortcut_study_v1 --output ml\runs\classification\hard_negatives_oral2 --held-source oral_diseases_2 --scope hard_negatives --epochs 5 --batch 32 --workers 2 --device cuda
ml\.venv\Scripts\python.exe -m aidl_ml.detection.classifier_transfer --cache ml\runs\shortcut_study_v1 --output ml\runs\classification\mio_zero_oral2 --held-source oral_diseases_2 --scope mio_all_zero --epochs 5 --batch 32 --workers 2 --device cuda
ml\.venv\Scripts\python.exe -m aidl_ml.detection.source_forensics extract --cache ml\runs\shortcut_study_v1 --output ml\runs\source_forensics_v1 --device cpu
ml\.venv\Scripts\python.exe -m aidl_ml.detection.source_forensics evaluate --cache ml\runs\shortcut_study_v1 --features ml\runs\source_forensics_v1 --output ml\runs\source_forensics_v1\report.json --held-source oral_diseases_2
~~~
