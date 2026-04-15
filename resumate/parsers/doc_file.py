"""Legacy .doc parser — converts to .docx via LibreOffice, then delegates."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from ..ocr import DeepSeekOCR
from .docx_file import parse_docx


def parse_doc(path: Path, ocr: DeepSeekOCR | None = None) -> str:
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        raise RuntimeError(
            "Parsing .doc files requires LibreOffice. Install with: brew install --cask libreoffice"
        )

    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [soffice, "--headless", "--convert-to", "docx", "--outdir", tmp, str(path)],
            check=True,
            capture_output=True,
        )
        converted = Path(tmp) / (path.stem + ".docx")
        if not converted.exists():
            raise RuntimeError(f"LibreOffice did not produce {converted}")
        return parse_docx(converted, ocr)
