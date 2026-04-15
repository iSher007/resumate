"""RTF parser — strips formatting codes to plain text."""

from pathlib import Path

from striprtf.striprtf import rtf_to_text


def parse_rtf(path: Path) -> str:
    # RTF is ASCII-safe on the wire; errors='ignore' guards against stray bytes.
    raw = path.read_text(encoding="utf-8", errors="ignore")
    return rtf_to_text(raw).strip()
