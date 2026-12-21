# Historical dental splits

The earlier v1-v3 split guides and commands were retired. Their populations
are ineligible for official training and evaluation. Historical manifests and
audit reports remain in `data/splits/` and `ml/results/`. The previous guide
is available in Git at revision `395fb06`.

The old v3 family views and supplement are preserved in
`data/detection/history/v3_views_legacy.zip`. To reproduce a historical command,
extract the archive to `data/detection/`. The current pipeline still references
`data/detection/v3_source/images/`, which remains in place.

Use the [canonical dental dataset](DENTAL_CANONICAL.md) for the current
family-aware split and quality policy.
