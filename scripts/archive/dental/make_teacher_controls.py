"""Generate deterministic non-dental images for teacher sanity checks."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Output must be new or empty")
    args.output.mkdir(parents=True, exist_ok=True)
    with Image.new("RGB", (640, 480), "white") as image:
        image.save(args.output / "white.png")
    rng = random.Random(42)
    with Image.frombytes("RGB", (640, 480), rng.randbytes(640 * 480 * 3)) as image:
        image.save(args.output / "noise.png")
    with Image.new("RGB", (640, 480), "#738ca0") as image:
        draw = ImageDraw.Draw(image)
        draw.rectangle((80, 110, 250, 300), fill="#486b53")
        draw.ellipse((340, 100, 510, 270), fill="#ac654a")
        image.save(args.output / "shapes.png")


if __name__ == "__main__":
    main()
