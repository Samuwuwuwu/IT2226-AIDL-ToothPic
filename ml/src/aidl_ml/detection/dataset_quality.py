"""Conservative, automatic decisions using the existing quality measurements."""

import re

from aidl_ml.detection import CLASSES

_AUGMENTED_NAME = re.compile(
    r"(?:^|[_\- ])(?:aug(?:mented)?|rot(?:ated)?|flip(?:ped)?)(?:[_\- .]|$)", re.I)


def quality_decision(metrics, color=None, recorded=()):
    """Reject clear failures. Ordinary blur, borders and low resolution survive.

    The exposure and uniformity bands come from the existing conservative
    pixel audit. Color uses the existing warm-clipping guard.
    """
    reasons = list(recorded)
    if metrics["white_fraction"] >= .90 or metrics["dark_fraction"] >= .90:
        reasons.append("extreme_exposure")
    if metrics["sharpness_laplacian"] <= 2 and metrics["gray_std"] <= 10:
        reasons.append("near_uniform")
    if color:
        warm = (color["warm_clipped"] >= .01 and
                color["warm_clipped"] / max(color["chroma_clipped"], 1e-9) >= .50)
        if warm and ((color["high_saturation"] >= .30 and color["chroma_clipped"] >= .01)
                     or color["warm_clipped"] >= .04):
            reasons.append("extreme_warm_color_clipping")
    return sorted(set(reasons))


def originality(name, source, declarations, spatial=None):
    """Classify available source evidence without claiming to know upstream history."""
    if source in {"school_normal", "mio_healthy", "sonata"}:
        return "source_native"
    if _AUGMENTED_NAME.search(name):
        return "transformed"
    if spatial and any(spatial[k]["rotated"] for k in ("white_padding", "black_padding")):
        return "transformed"
    lines = declarations.get(source, [])
    if any(("resize" in line.lower() and "stretch" in line.lower())
           or "contrast" in line.lower() or "black edges" in line.lower() for line in lines):
        return "unverified"
    if any("augmentation was applied" in line.lower() or "random rotation" in line.lower()
           for line in lines):
        # The declaration describes the export, which can also contain originals.
        return "unverified"
    if any("no image augmentation" in line.lower() for line in lines):
        return "source_unaugmented"
    if source in {"hibogi", "kaggle", "ods", "autooral", "oraltrid", "gingivitisseg"}:
        return "source_native"
    return "unverified"


def representative_rank(record):
    status = record["originality"]
    return (bool(record["quality_reasons"]),
            {"source_native": 0, "source_unaugmented": 1, "unverified": 2, "transformed": 3}[status],
            record["source"] == "school", record["sha256"], record["id"])


def active_boxes(annotations):
    return [a for a in annotations if a["target"] in CLASSES and a.get("kind") != "pseudo"]
