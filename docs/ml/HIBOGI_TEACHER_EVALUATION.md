# HI BOGI teacher evaluation

## Dataset and protocol

The [pinned source archive](https://huggingface.co/datasets/Frallex/Caries_Bounding_Box/tree/61973c6676ba45a6d51a5e09559c4d9a29dca767)
contains 3,221 images and D0-D6 COCO boxes. Its SHA-256 is
`c32abf9e851714c8eb62e03bcb93416b24b1517a77f9ce5d3e60e635a1a7567a`.
The [Drive subset](https://drive.google.com/file/d/1FZm9jUuUtLSr3-1pihW4h5x9sC52ez9R/view)
contains 345 severe-enriched JPEGs without boxes. The preparation script
checks them against the source. The source listing says CC BY 4.0 while the
mirror card says MIT. Verify terms before redistribution.

The benchmark adds 60 mild-only and 60 D0-only controls, for 465 images and
1,434 D1-D6 reference boxes. D0 is excluded from positives. The 120-image
pilot selects thresholds, which are fixed on the 345-image remainder.
COCO AP uses ranked proposals. Fixed-point metrics use one-to-one IoU matching.
Query-assigned DINO and Florence boxes inherit the query class, so overlap
does not establish disease recognition. The source splits and patients may
overlap. This is a development benchmark.

## Results

| Model | AP50 | AP50:95 | Remainder precision | Remainder recall |
| --- | ---: | ---: | ---: | ---: |
| Dental YOLO11m | 0.89% | 0.21% | 6.96% | 3.49% |
| ToothVLM | 10.76% | 3.49% | 38.64% | 17.79% |
| DINO descriptive query | 11.66% | 3.66% | 19.65% | 29.12% |
| Florence descriptive query | 2.33% | 0.88% | 27.76% | 6.80% |

AP covers all 465 images. Precision and recall use pilot-selected thresholds
on the remainder. The descriptive query was "a dark or brown area on a
tooth". Direct disease prompts were weak. Florence scores are token-likelihood
proxies. The YOLO source sanity sample reached 90.87% AP50 on 16 occlusal
images, suggesting a domain or annotation mismatch on HI BOGI.

Whole-tooth highlights can cover a small reference without a high IoU.
At score 0.40, ToothVLM reached 514/1,147 reference centers. Center hit
precision was 88.8%, coverage recall 44.8% and one-to-one center F1 53.3%.
At 0.001, coverage rose to 61.6% with 80.5% hit precision across 1,597
highlights. Broad boxes can inflate coverage, so keep IoU and area alongside it.

| DINO treatment on remainder | AP50 | AP50:95 |
| --- | ---: | ---: |
| Full image | 13.76% | 3.99% |
| Mouth crop | 12.98% | 3.85% |
| Tooth crops | 11.18% | 3.40% |
| Mouth halves | 11.26% | 2.97% |

Full-image DINO led this crop comparison. Florence crop inference stopped
after the pilot. Crop and tile experiments remain exploratory.
For ToothVLM, the earlier anatomy comparison gave 11.44% AP50 on full images,
12.10% with DINO mouth crops and 11.39% with DINO tooth crops. Center coverage
recall was 32.40%, 31.36% and 33.80% respectively.

## Model provenance

- [Dental YOLO11m](https://github.com/Eeman1113/dental_study/tree/f02596a0227b9eaf767b955cd67196236111a3d5)
  used [Aga Khan occlusal images](https://zenodo.org/records/14827784).
  Checkpoint SHA-256 `7d5f7dcf616f1febbbb28f2552f9d8a2c3e31e90b3c5b03bf26114502dea621d`.
- [ToothVLM](https://huggingface.co/Kellection/dinoV3-ToothVLM-Sonata/tree/49b766587705dd9da1a7490a3c9c07408f0188f0)
  used Sonata labels. Checkpoint SHA-256
  `3ec5ed771c645a1c8f459d9d16d5a61e941607a804614d301e0ef11cf7bb19da`.
  Its [source](https://github.com/A1C1NY/dinoV3_ToothVLM/tree/619d30ba09bc6e3dfbf215c0e9ec2f515d62e02b)
  and [DINOv3](https://github.com/facebookresearch/dinov3/tree/6876159a11b4df116f30f667f8c9888617df0751)
  were pinned. Training preprocessing could not be fully confirmed.
- Check the checkpoint terms before use. ToothVLM lists CC BY-NC 4.0 and
  DINOv3 terms. The YOLO checkpoint uses Ultralytics AGPL-3.0.

## Reproduce

Install the [ML extras](../../ml/README.md), cache the pinned models and prepare
the source files in the paths below. The
[notebook](../../ml/notebooks/05_hibogi_teacher_evaluation.ipynb) runs the same
benchmark scripts. Use fresh output paths or matching `--resume` runs.

```powershell
$py = 'ml/.venv/Scripts/python.exe'
$bench = 'data/external/hibogi/benchmark_v1'
$out = 'data/annotations/hibogi_benchmark_v1'
& $py scripts/prepare_hibogi_benchmark.py --drive-zip data/external/hibogi/external_hibogi_caries.zip --source-zip data/external/hibogi/source_mirror.zip --output $bench
& $py scripts/run_hibogi_benchmark.py --benchmark $bench --teacher dino --output "$out/dino.jsonl"
& $py scripts/run_hibogi_benchmark.py --benchmark $bench --teacher florence --output "$out/florence.jsonl"
& $py scripts/evaluate_hibogi_benchmark.py --benchmark $bench --run "dino=$out/dino.jsonl" --run "florence=$out/florence.jsonl" --output "$out/metrics.json"
& $py scripts/run_dental_teachers_hibogi.py predict --model yolo --output data/annotations/dental_teacher_hibogi_v1/yolo.jsonl
& $py scripts/run_dental_teachers_hibogi.py predict --model toothvlm --output data/annotations/dental_teacher_hibogi_v1/toothvlm.jsonl
$base = 'data/annotations/hibogi_benchmark_v1'
$out = 'data/annotations/hibogi_anatomy_v2'
foreach ($teacher in 'dino', 'florence') {
  & $py scripts/make_hibogi_regions.py --benchmark $bench --teacher $teacher --output "$out/${teacher}_regions.jsonl"
}
$regions = @('--dino-regions', "$out/dino_regions.jsonl", '--florence-regions', "$out/florence_regions.jsonl")
& $py scripts/run_hibogi_spatial.py --benchmark $bench @regions --teacher dino --scope pilot --output "$out/dino_pilot.jsonl"
& $py scripts/run_hibogi_spatial.py --benchmark $bench @regions --teacher florence --scope pilot --batch-size 4 --group-queries --output "$out/florence_pilot.jsonl"
& $py scripts/evaluate_hibogi_spatial.py --benchmark $bench --baseline $base @regions --pilot "dino=$out/dino_pilot.jsonl" --pilot "florence=$out/florence_pilot.jsonl" --output "$out/pilot_metrics.json"
```

Use the selected proposer with `--scope remainder` and pass the resulting
files to the evaluator with `--remainder teacher=PATH`. The spatial scripts
use pinned anatomy regions and pilot-selected treatments.
Local review sheets and raw predictions remain under `data/annotations/`.
Only caries has reference boxes here. These results do not validate the other
classes or clinical use.
