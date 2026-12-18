"""Make a synthetic PNG in memory for a local OCR or upload test."""

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m scripts.make_demo OUTPUT.png")
    path = Path(sys.argv[1])
    if path.suffix.lower() != ".png":
        raise SystemExit("Choose a .png output file")
    if path.exists():
        raise SystemExit("File already exists. Choose a new name or reuse the image.")
    with Image.new("RGB", (1100, 330), "white") as image:
        draw = ImageDraw.Draw(image)
        # Pillow bundles a scalable Latin font. No host fonts or patient files.
        font = ImageFont.load_default(size=36)
        lines = [
            "DEMO LAB REPORT",
            "HGB    138 g/L    120-160",
            "TSH    2.10 mIU/L    0.40-4.00",
        ]
        for i, line in enumerate(lines):
            draw.text((64, 42 + i * 87), line, font=font, fill="black")
        with path.open("xb") as target:
            image.save(target, format="PNG")


if __name__ == "__main__":
    main()
