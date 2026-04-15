"""DOCX parser.

Strategy:
1. Native text extraction with `python-docx` (instant, lossless for typed text).
2. If the result is sparse — typically because the resume was inserted as a
   scanned image into Word — extract every embedded image from the .docx zip
   and run them through DeepSeek-OCR. Append the OCR output.
"""

from __future__ import annotations

import logging
import tempfile
import zipfile
from pathlib import Path

from docx import Document

from ..ocr import DeepSeekOCR

# If native text yields fewer characters than this, treat the DOCX as
# image-bearing and OCR any embedded media. The threshold is intentionally
# permissive — a real resume hits this in the first paragraph.
SPARSE_TEXT_THRESHOLD = 200

# Image extensions that we consider OCR candidates inside word/media/.
_OCRABLE_MEDIA_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif"}

log = logging.getLogger(__name__)


def parse_docx(path: Path, ocr: DeepSeekOCR | None = None) -> str:
    native = _extract_native_text(path)

    if len(native) >= SPARSE_TEXT_THRESHOLD:
        return native

    # Sparse text — check for embedded images and OCR them.
    if ocr is None:
        # Caller didn't provide an OCR client; return what we have.
        log.warning(
            "DOCX %s has sparse text and no OCR client supplied — "
            "embedded images (if any) will not be processed.",
            path,
        )
        return native

    image_texts = _ocr_embedded_images(path, ocr)
    if not image_texts:
        return native

    parts: list[str] = []
    if native:
        parts.append(native)
    parts.extend(image_texts)
    return "\n\n".join(parts).strip()


def _extract_native_text(path: Path) -> str:
    doc = Document(str(path))
    parts: list[str] = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts).strip()


def _ocr_embedded_images(path: Path, ocr: DeepSeekOCR) -> list[str]:
    """Extract images from a DOCX zip and OCR each one."""
    results: list[str] = []
    with zipfile.ZipFile(path) as zf:
        media = sorted(
            n for n in zf.namelist()
            if n.startswith("word/media/")
            and Path(n).suffix.lower() in _OCRABLE_MEDIA_EXTS
        )
        if not media:
            return results

        log.info("DOCX %s: OCR'ing %d embedded image(s)", path.name, len(media))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for idx, name in enumerate(media, start=1):
                ext = Path(name).suffix.lower()
                target = tmp_dir / f"media_{idx}{ext}"
                target.write_bytes(zf.read(name))
                try:
                    text = ocr.read(target)
                except Exception as exc:  # noqa: BLE001
                    log.warning("OCR failed on %s in %s: %s", name, path.name, exc)
                    continue
                if text.strip():
                    if len(media) > 1:
                        results.append(f"## Embedded image {idx}\n\n{text.strip()}")
                    else:
                        results.append(text.strip())
    return results
