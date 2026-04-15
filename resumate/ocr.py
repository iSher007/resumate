"""DeepSeek-OCR client.

By default talks to the containerized OCR service (`docker compose up ocr`).
Point `OCR_SERVICE_URL` at a remote host to use a different instance.
"""

from __future__ import annotations

import mimetypes
import os
from pathlib import Path
from typing import Optional

import requests

DEFAULT_URL = os.environ.get("OCR_SERVICE_URL", "http://localhost:8000")
DEFAULT_TIMEOUT = int(os.environ.get("OCR_TIMEOUT", "600"))  # seconds
DEFAULT_MODE = os.environ.get("OCR_MODE", "gundam")


class DeepSeekOCR:
    def __init__(
        self,
        url: str = DEFAULT_URL,
        timeout: int = DEFAULT_TIMEOUT,
        mode: str = DEFAULT_MODE,
        use_cache: bool = True,
        **_: object,
    ):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.mode = mode
        self.use_cache = use_cache

    def read(self, image_path: str | Path, prompt: Optional[str] = None) -> str:
        path = Path(image_path)
        mime, _ = mimetypes.guess_type(path.name)
        with path.open("rb") as fh:
            files = {"file": (path.name, fh, mime or "application/octet-stream")}
            data: dict[str, str] = {
                "mode": self.mode,
                "use_cache": "true" if self.use_cache else "false",
            }
            if prompt is not None:
                data["prompt"] = prompt
            try:
                resp = requests.post(
                    f"{self.url}/ocr", files=files, data=data, timeout=self.timeout
                )
            except requests.ConnectionError as exc:
                raise RuntimeError(
                    f"OCR service unreachable at {self.url} — "
                    f"run `docker compose up -d ocr` from the project root."
                ) from exc

        if resp.status_code != 200:
            raise RuntimeError(
                f"OCR service error {resp.status_code}: {resp.text[:500]}"
            )
        return resp.json()["text"]

    def health(self) -> dict:
        resp = requests.get(f"{self.url}/health", timeout=10)
        resp.raise_for_status()
        return resp.json()
