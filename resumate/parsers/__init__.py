"""Format-specific parsers that turn a source file into plain/Markdown text."""

from pathlib import Path

# Register HEIC/HEIF opener with Pillow (iPhone default formats).
# AVIF is handled natively by recent Pillow builds, so no registration needed.
from pillow_heif import register_heif_opener

register_heif_opener()

from ..ocr import DeepSeekOCR
from .docx_file import parse_docx
from .image import parse_image
from .pdf import parse_pdf
from .rtf_file import parse_rtf

IMAGE_EXTS = {
    ".png", ".jpg", ".jpeg", ".jfif", ".bmp", ".tiff", ".tif", ".webp", ".gif",
    # iPhone / iOS defaults
    ".heic", ".heif", ".avif",
}


def parse_file(path: str | Path, ocr: DeepSeekOCR) -> str:
    """Dispatch to the right parser based on file extension."""
    p = Path(path)
    ext = p.suffix.lower()

    if ext in IMAGE_EXTS:
        return parse_image(p, ocr)
    if ext == ".pdf":
        return parse_pdf(p, ocr)
    if ext == ".docx":
        return parse_docx(p, ocr)
    if ext == ".rtf":
        return parse_rtf(p)
    if ext in {".txt", ".md"}:
        return p.read_text(encoding="utf-8", errors="ignore").strip()
    if ext == ".doc":
        # .doc is a legacy binary format; convert to .docx first via LibreOffice.
        from .doc_file import parse_doc

        return parse_doc(p, ocr)
    raise ValueError(f"Unsupported file type: {ext}")
