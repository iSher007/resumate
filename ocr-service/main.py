"""DeepSeek-OCR HTTP service.

Exposes `/ocr` (image → Markdown) and `/health`. The model is loaded once at
startup and stays resident. Includes:
- Resolution presets (tiny / small / base / gundam) for speed/accuracy tuning
- CPU thread tuning
- On-disk result cache keyed by sha256(image + prompt + mode)
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import tempfile
from contextlib import asynccontextmanager, redirect_stdout
from pathlib import Path

import torch

# DeepSeek-OCR's shipped `infer()` hard-codes `.cuda()` on tensors. When we run
# CPU-only, those calls either assert or move tensors to a non-existent device.
# Rebind `.cuda()` to a no-op so the remote code runs unchanged on CPU.
if not torch.cuda.is_available():
    torch.Tensor.cuda = lambda self, *args, **kwargs: self  # type: ignore[assignment]
    torch.nn.Module.cuda = lambda self, *args, **kwargs: self  # type: ignore[assignment]

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image
from pillow_heif import register_heif_opener
from transformers import AutoModel, AutoTokenizer

register_heif_opener()

MODEL_ID = os.environ.get("OCR_MODEL_ID", "deepseek-ai/DeepSeek-OCR")
DEFAULT_PROMPT = os.environ.get(
    "OCR_DEFAULT_PROMPT",
    # No <|grounding|> token → the model emits plain Markdown without
    # bounding-box ref/det markers. Callers can opt back in via the prompt form.
    "<image>\nConvert the document to markdown.",
)
DEFAULT_MODE = os.environ.get("OCR_DEFAULT_MODE", "base")

CACHE_DIR = Path(os.environ.get("OCR_CACHE_DIR", "/root/.cache/resumate-ocr"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# DeepSeek-OCR's documented preset modes.
# See https://huggingface.co/deepseek-ai/DeepSeek-OCR#model-zoo
MODES: dict[str, dict] = {
    "tiny":   {"base_size": 512,  "image_size": 512,  "crop_mode": False},
    "small":  {"base_size": 640,  "image_size": 640,  "crop_mode": False},
    "base":   {"base_size": 1024, "image_size": 1024, "crop_mode": False},
    "large":  {"base_size": 1280, "image_size": 1280, "crop_mode": False},
    "gundam": {"base_size": 1024, "image_size": 640,  "crop_mode": True},
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ocr-service")

state: dict = {"model": None, "tokenizer": None, "device": "cpu"}

# Prefixes of lines that DeepSeek-OCR prints for internal stats/debug — we
# strip these out of the captured stdout so the caller only sees OCR text.
_STAT_PREFIXES = (
    "BASE:",
    "PATCHES:",
    "image size:",
    "valid image tokens:",
    "output texts tokens",
    "compression ratio:",
)

# Grounding markers emitted when the prompt contains <|grounding|>.
# Safety net: strip them even if a caller left them in.
_GROUNDING_RE = re.compile(r"<\|ref\|>.*?<\|/ref\|><\|det\|>.*?<\|/det\|>", re.DOTALL)


def _clean_infer_stdout(raw: str) -> str:
    raw = _GROUNDING_RE.sub("", raw)
    cleaned: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.startswith("=") and set(stripped) <= {"="}:
            continue
        if any(stripped.startswith(p) for p in _STAT_PREFIXES):
            continue
        cleaned.append(line)
    collapsed = re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned))
    return collapsed.strip()


def _cache_key(data: bytes, prompt: str, mode: str) -> str:
    h = hashlib.sha256()
    h.update(data)
    h.update(b"\x00")
    h.update(prompt.encode("utf-8"))
    h.update(b"\x00")
    h.update(mode.encode("utf-8"))
    return h.hexdigest()


def _cache_path(key: str) -> Path:
    # Shard by first 2 chars to avoid huge directories.
    d = CACHE_DIR / key[:2]
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{key}.txt"


def _configure_cpu_threads() -> None:
    cpu = os.cpu_count() or 4
    # Leave one core free for FastAPI/uvicorn responsiveness.
    n = max(1, cpu - 1)
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(max(1, n // 2))
    except RuntimeError:
        # set_num_interop_threads can only be called before any parallel work.
        pass
    log.info(
        "CPU threads configured: intra=%d interop=%d (cpu_count=%d)",
        torch.get_num_threads(),
        torch.get_num_interop_threads(),
        cpu,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    _configure_cpu_threads()

    log.info("Loading tokenizer: %s", MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

    log.info(
        "Loading model on CPU in bfloat16 (this takes a few minutes on first run)..."
    )
    model = (
        AutoModel.from_pretrained(
            MODEL_ID,
            trust_remote_code=True,
            use_safetensors=True,
            _attn_implementation="eager",
            torch_dtype=torch.bfloat16,
        )
        .eval()
        .to("cpu")
    )

    state["tokenizer"] = tokenizer
    state["model"] = model
    log.info("Model loaded. Ready for requests.")
    yield
    state.clear()


app = FastAPI(title="DeepSeek-OCR service", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model": MODEL_ID,
        "loaded": state.get("model") is not None,
        "modes": list(MODES),
        "default_mode": DEFAULT_MODE,
    }


@app.post("/ocr")
async def ocr(
    file: UploadFile = File(...),
    prompt: str = Form(DEFAULT_PROMPT),
    mode: str = Form(DEFAULT_MODE),
    use_cache: bool = Form(True),
) -> dict:
    model = state.get("model")
    tokenizer = state.get("tokenizer")
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not yet loaded")

    if mode not in MODES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown mode '{mode}'. Choose one of {list(MODES)}",
        )
    preset = MODES[mode]

    data = await file.read()
    try:
        Image.open(io.BytesIO(data)).verify()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Not a valid image: {exc}") from exc

    key = _cache_key(data, prompt, mode)
    cache_file = _cache_path(key)

    if use_cache and cache_file.exists():
        log.info("cache hit: %s (mode=%s)", key[:12], mode)
        return {"text": cache_file.read_text(encoding="utf-8"), "cached": True, "mode": mode}

    log.info("cache miss: %s (mode=%s)", key[:12], mode)
    suffix = Path(file.filename or "upload").suffix or ".png"
    with tempfile.TemporaryDirectory() as workdir:
        tmp_path = Path(workdir) / f"input{suffix}"
        tmp_path.write_bytes(data)

        buffer = io.StringIO()
        with redirect_stdout(buffer):
            model.infer(
                tokenizer,
                prompt=prompt,
                image_file=str(tmp_path),
                output_path=workdir,
                save_results=False,
                test_compress=True,
                **preset,
            )
        text = _clean_infer_stdout(buffer.getvalue())

    if use_cache:
        cache_file.write_text(text, encoding="utf-8")

    return {"text": text, "cached": False, "mode": mode}
