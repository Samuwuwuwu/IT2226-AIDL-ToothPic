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

## External training addition (Member 4 — Caries-Spectra)

- **Source:** *Caries-Spectra: A dataset of Enamel Caries* (Mendeley Data, DOI: `10.17632/9jnf2jvghy.2`), licensed **CC BY 4.0**.
- **Included subset:** `AdvanceEnamel_Caries` (`800` raw `224×224` clinical RGB crops → **`261` unique** images after flip/rotation-invariant `dHash <= 6` deduplication), mapped to canonical class `caries` and staged in shared Drive at `dataset/external_raw.zip` (`caries/`).
- **Excluded subsets:** `EarlyStageEnamel_Caries` (subtle pit/fissure discoloration visually close to `tooth_discoloration`) and `NoEnamel_Caries` (single-tooth macro crops with restorations/staining unsuitable as canonical `normal`).
- **Evaluation invariant:** `school_oral_training_v1/val` (`n=378`) and `school_oral_training_v1/test` (`n=382`) remain completely untouched; `aidl_ml.dataset_screen` deduplicates against all of `v1/{train,val,test}` before merging `train` and optionally holding out `20` external `caries` images into `external_test`.
