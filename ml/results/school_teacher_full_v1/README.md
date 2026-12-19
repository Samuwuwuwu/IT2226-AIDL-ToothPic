# School teacher run v1

The full unsplit school archive contained 4,375 images. ToothVLM ran on full
images at 1024 pixels, retaining proposals from 0.10. Review counts use 0.40.
Qwen screened media independently. Consistency checks used horizontal flips
and lighting adjustments for proposals near their class threshold.

## Results

| Predicted class | Raw proposals | Accepted | Rejected |
| --- | ---: | ---: | ---: |
| Calculus | 15,404 | 9,068 | 6,336 |
| Caries | 2,056 | 907 | 1,149 |
| Mouth ulcer | 513 | 277 | 236 |
| Tooth discoloration | 2,954 | 999 | 1,955 |
| Total | 20,927 | 11,251 | 9,676 |

2,120 images had at least one accepted pseudo-label. Qwen marked 3,297 usable,
1,039 limited, 31 unusable and 8 uncertain. These are model judgements.
Acceptance is heuristic and does not measure precision, recall or mAP.
Images without accepted proposals remain unverified.

The [summary](summary.json) contains per-source-class counts and rejection
reasons. Reasons can overlap. [Provenance](provenance.json) records model and
input digests, policy, prompt and hashes of local artifacts. Raw logs, image
files and contact sheets remain local under `data/` because they can contain
private dental information.

To regenerate the shareable aggregate from a completed local run on Windows

~~~bat
ml\.venv\Scripts\python.exe scripts\export_school_teacher_summary.py --run data\annotations\school_teacher_full_v1 --output ml\results\school_teacher_full_v1
~~~
