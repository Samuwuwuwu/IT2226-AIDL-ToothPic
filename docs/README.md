# ToothPic documentation

Use these guides for the current project. The [historical archive](archive/README.md)
preserves earlier experiments and audits for reference.

## Product

- [Product status](PRODUCT_STATUS.md) - implemented capabilities and limits
- [Target experience](product/PRODUCT_EXPERIENCE.md) - planned user journeys

## Engineering

- [Architecture](ARCHITECTURE.md) - code boundaries and extension points
- [Assistant decisions](engineering/ASSISTANT_DECISIONS.md) - design tradeoffs and evidence
- [LLM endpoints](engineering/LLM_PROVIDERS.md) - provider setup and evaluation
- [Mantine LLM guide](MANTINE_LLM_GUIDE.md) - UI documentation and conventions
- [ML teammate handoff](handoff/TEAMMATE_HANDOFF.md) - current model, data, setup and inference path

## Data

- [Dataset register](DATASETS.md) - sources, labels and rights
- [Dataset acquisition](data/DATASET_ACQUISITION.md) - source pages, access limits, hashes and rebuild status
- [Canonical dental dataset](data/DENTAL_CANONICAL.md) - build, quality policy and verification
- [ToothPic V2.1 dataset](data/DENTAL_CANONICAL_V2_1.md) - locked pseudo-free training view and soft-box screen
- [Dental registry](data/DENTAL_REGISTRY.md) - matching, selection and coverage
- [Dental V2 source-selection decision](data/DENTAL_V2_SOURCE_DECISION.md) - source comparison, school recovery and reconstruction plan

## Machine learning

- [Detection training](DETECTION_TRAINING.md) - YOLO export, training and Scan
- [Dental quality improvement plan](ml/DENTAL_SOURCE_QUALITY.md) - source findings and next steps
- [Dental image and local-box pilots](ml/DENTAL_IMAGE_MODELS.md) - source rules and classifier results
- [Dental shortcut study](ml/DENTAL_SHORTCUT_STUDY.md) - source transfer, hard negatives and teacher-box pilot
- [Dental failure map](ml/DENTAL_FAILURE_MAP.md) - source-held recognition, box errors and healthy-class experiments
- [V2 detector challenge plan](ml/DENTAL_V2_CHALLENGES.md) - sequential six-class ablations and run-record requirements
- [V2 YOLO training round 2](ml/DENTAL_V2_TRAINING_ROUND2.md) - fixed-control 20-epoch schedule, class-weight and mosaic screen
- [V2 YOLO run records](ml/results/v2_yolo_training_round2/README.md) - sanitized per-run metrics and reusable export command
- [Detection experiment recipes](ml/DETECTION_EXPERIMENT_RECIPES.md) - named recipes, matched V2.1 DFL plan and reusable run-record export
- [Detection experiment index](ml/DETECTION_EXPERIMENT_INDEX.md) - prior and active detector studies, datasets, result links and duplicate checks
- [Final V2.1 champion report](ml/results/dental_v2_1_final_champion/README.md) - final run, per-class test results and evaluation limits
- [Final V2.1 champion report](ml/results/dental_v2_1_final_champion/README.md) - final run, per-class test results and evaluation limits
- [Research chronology](research/CHRONOLOGY_AND_EXPERIMENT_REGISTRY.md) - evidence-linked history and experiment register
- [Engineering decisions and AI orchestration](research/DECISIONS_AND_AI_ORCHESTRATION.md) - accepted decisions, implementation roles and evidence
- [School teacher pipeline](ml/SCHOOL_TEACHER_PIPELINE.md) - local processing
- [School teacher experiments](ml/SCHOOL_TEACHER_EXPERIMENTS.md) - results and limits
- [HI BOGI evaluation](ml/HIBOGI_TEACHER_EVALUATION.md) - caries benchmark
- [DINO and Florence pilot](ml/TEACHER_STUDY.md) - early teacher study

## Contributions

- [Contribution guide](contributions/CONTRIBUTING.md)
- [AI-use log template](contributions/AI_USE_LOG_TEMPLATE.md)
- Individual logs [Samuel Siu](contributions/ai_use_log_samuel_siu.md) and
  [Htet Aung](contributions/ai_use_log_htet_aung.md)
