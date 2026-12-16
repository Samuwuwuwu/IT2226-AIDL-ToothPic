# Dataset register

## Shared school dataset

The dataset contains 4,375 images in six classes:

| Canonical class | Files |
| --- | ---: |
| calculus | 1,296 |
| caries | 219 |
| hypodontia | 1,251 |
| mouth_ulcer | 265 |
| normal | 286 |
| tooth_discoloration | 1,058 |

## External training additions (Member 4)

### 1. Caries-Spectra (Run 6 contrast experiment — removed from shared Drive)
- **Source:** *Caries-Spectra: A dataset of Enamel Caries* (Mendeley Data, DOI: `10.17632/9jnf2jvghy.2`), **CC BY 4.0**.
- **Subset tested:** `AdvanceEnamel_Caries` (`800` raw `224×224` macro crops → `261` flip/rot-unique → `240` train / `20` `external_test`, `1` near-dup dropped). Excluded `EarlyStageEnamel_Caries` and `NoEnamel_Caries`.
- **Outcome & status:** Kept `v1/test` `caries` F1 nearly flat (`75.00% → 75.68%`, Macro-F1 `92.15% → 90.88%`) due to tight single-tooth macro-crop framing vs. `v1` full-mouth shots. Removed `dataset/external_raw.zip` from shared Drive after Run 6 while retaining the run in `ml/notebooks/01_Htet Aung_Custom CNN.ipynb` (Drive: `04_member_4.ipynb`) as a documented domain-mismatch ablation.

### 2. HI BOGI AI — ICDAS Dental Caries (Run 7 wide-mouth ablation — evaluated)
- **Source:** Roboflow Universe `research-ncd8x/deteksi-dini-karies-icdas` (mirrored on Hugging Face `Frallex/Caries_Bounding_Box`), **CC BY 4.0** (`3,221` un-augmented `640×640` clinical/smartphone intraoral RGB photos with COCO `D0–D6` bounding boxes).
- **Included subset:** `345` flip/rotation-unique (`dHash <= 6`), non-grayscale `caries` photos staged in shared Drive at `dataset/external_hibogi_caries.zip` (`caries/`):
  - **Pool A (`265`):** numeric clinical intraoral stems (`^\d+(_|-Copy)?(_jpe?g|_png)?$`) with `>= 1` severe cavitated box (`D5`/`D6`).
  - **Pool B (`80`):** `HIBOGI_AI_*` wide-mouth smartphone shots (`seed=42`) with `>= 3` severe cavitated boxes (`D5`/`D6`).
- **Excluded subsets:** Hex/UUID-prefixed stems (visual audit flagged overlap with Kaggle/school `v1` photos) and `D0_only` (far-away child portraits / missing primary teeth colliding with `hypodontia`).
- **Evaluation invariant:** `school_oral_training_v1/val` (`n=378`) and `school_oral_training_v1/test` (`n=382`) remain completely untouched; Run 7 applies strict flip/rotation-invariant `dHash <= 10` + SHA-256 screening against all of `v1/{train,val,test}` and holds out `20` images into `external_test`.
- **Outcome & status:** Strict sym-`dHash <= 10` screening dropped **`55`** cross-dataset near-duplicates against `v1` (`dropped_near_dup_ref_sym`) and **`3`** intra-external near-duplicates (`dropped_near_dup_ext_sym`), keeping **`267`** train images (`caries` `155` → `422`) and **`20`** `external_test` holdout images. On untouched `v1/test` (`n=382`), Run 7 scored **`94.50%` accuracy / `89.01%` macro-F1** (best Epoch 38) vs. Run 5's `95.55%` / `92.15%` (`caries` F1 `75.00% → 65.12%` at `60.9%` precision / `70.0%` recall; `normal` F1 `92.86% → 87.27%`). On `HI BOGI external_test` (`n=20`), Run 5 (`v1`-only) scored **`45.0%` (`9/20`)** vs. Run 7's **`100.0%` (`20/20`)**. Kept **Run 5** as champion and retained Run 7 as a documented ablation showing that even framing-matched external clinical photos expose real `v1` generalization gaps, while single-class external additions introduce source-to-class shortcut bias without matching multi-class external data.
