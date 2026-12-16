"""Decode one bounded document image and send only its pixels to local OCR."""

import io

import pytesseract
from PIL import Image, UnidentifiedImageError

MAX_PIXELS = 16_000_000
MAX_SIDE = 8192
OCR_TIMEOUT_SECONDS = 30


def _decode(image_bytes: bytes, expected_format: str | None) -> Image.Image:
    # Pillow reads the header lazily. Check dimensions before allocating pixels.
    try:
        with Image.open(io.BytesIO(image_bytes), formats=("PNG", "JPEG")) as image:
            if (
                (expected_format and image.format != expected_format)
                or max(image.size) > MAX_SIDE
                or image.width * image.height > MAX_PIXELS
                or getattr(image, "n_frames", 1) != 1
            ):
                raise UnidentifiedImageError("Unsupported document image")
            return image.convert("L")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise UnidentifiedImageError("Invalid or oversized document image") from None


def extract_text_from_image(
    image_bytes: bytes, lang: str = "eng+rus", *, expected_format: str | None = None
) -> str:
    with _decode(image_bytes, expected_format) as image:
        image.info.clear()  # Do not copy document metadata to the OCR temporary file.
        text = pytesseract.image_to_string(image, lang=lang, timeout=OCR_TIMEOUT_SECONDS)
        return text.strip()
