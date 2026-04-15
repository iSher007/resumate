"""Image parser: delegates straight to DeepSeek-OCR."""

from pathlib import Path

from ..ocr import DeepSeekOCR


def parse_image(path: Path, ocr: DeepSeekOCR) -> str:
    return ocr.read(path)
