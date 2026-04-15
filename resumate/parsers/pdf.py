"""PDF parser.

Tries native text extraction first (works for "real" PDFs). If the text
yield is suspiciously low, it falls back to rendering pages to images and
running DeepSeek-OCR — which covers scanned-image PDFs.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from pypdf import PdfReader

from ..ocr import DeepSeekOCR

# Heuristic: if extracted text has fewer characters than this per page, treat
# the PDF as scanned and OCR it. Resumes are dense, so 120 chars/page is low.
NATIVE_TEXT_MIN_CHARS_PER_PAGE = 120


def parse_pdf(path: Path, ocr: DeepSeekOCR) -> str:
    native = _extract_native_text(path)
    reader = PdfReader(str(path))
    if len(native) >= NATIVE_TEXT_MIN_CHARS_PER_PAGE * max(len(reader.pages), 1):
        return native
    return _ocr_pdf(path, ocr)


def _extract_native_text(path: Path) -> str:
    reader = PdfReader(str(path))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages).strip()


def _ocr_pdf(path: Path, ocr: DeepSeekOCR) -> str:
    from pdf2image import convert_from_path

    with tempfile.TemporaryDirectory() as tmp:
        images = convert_from_path(str(path), dpi=200, output_folder=tmp, fmt="png")
        parts: list[str] = []
        for idx, img in enumerate(images, start=1):
            img_path = Path(tmp) / f"page_{idx}.png"
            img.save(img_path)
            parts.append(f"## Page {idx}\n\n{ocr.read(img_path)}")
        return "\n\n".join(parts)
