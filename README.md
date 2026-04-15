# ResuMate

Extract text from resumes in **images, PDF, DOC, DOCX, RTF, and TXT/MD**. OCR is
powered by [DeepSeek-OCR](https://huggingface.co/deepseek-ai/DeepSeek-OCR)
running in a Docker container.

Output is plain text / Markdown — suitable as input to an LLM for structured
parsing downstream.

## Install

```bash
uv sync
```

System extras (install only what you need):

```bash
brew install poppler              # needed for scanned PDFs (pdf2image)
brew install --cask libreoffice   # needed for legacy .doc files
```

## Run the OCR service

```bash
docker compose up -d --build ocr
docker compose logs -f ocr        # wait for "Model loaded. Ready for requests."
curl http://localhost:8000/health
```

First run downloads the DeepSeek-OCR weights (~6 GB) into a persistent Docker
volume. Bump Docker Desktop memory to **12 GB** (Settings → Resources).

## Usage

```bash
uv run resumate parse path/to/resume.pdf          # plain text to stdout
uv run resumate parse path/to/resume.jpg --json   # {"path": ..., "text": ...}
```

Point at a remote OCR service (e.g. a GPU box) with `OCR_SERVICE_URL`:

```bash
OCR_SERVICE_URL=http://gpu-box.local:8000 uv run resumate parse resume.jpg
```

## How it works

| Format      | Strategy                                                                            |
| ----------- | ----------------------------------------------------------------------------------- |
| Images      | DeepSeek-OCR directly                                                               |
| PDF (text)  | Native text extraction via `pypdf`                                                  |
| PDF (scan)  | Rendered page-by-page with `pdf2image`, each page sent to DeepSeek-OCR              |
| DOCX (text) | Native `python-docx` extraction — instant                                           |
| DOCX (scan) | If native text < 200 chars, embedded images in `word/media/` are extracted and OCR'd |
| RTF         | Native `striprtf` extraction — no OCR needed                                        |
| TXT / MD    | Read as UTF-8                                                                       |
| DOC         | LibreOffice converts to DOCX, then the DOCX path (incl. scan fallback)              |

Images include iPhone defaults (HEIC/HEIF via `pillow-heif`), JFIF, and AVIF.

### Scanned-in-Word resumes

Real-world HR pipelines occasionally receive `.docx` / `.doc` files where the
resume is a scanned image inserted as a picture, with no text layer. ResuMate
detects this (`< 200` chars from `python-docx`), unzips the document, and
runs DeepSeek-OCR on every embedded image, concatenating results with any
native text. In the bundled `samples/` set, ~15% of `.docx` files fall into
this category — without the fallback they'd return empty.

## Performance notes

- **CPU** (default Docker on Mac): 60–120 s per image.
- **NVIDIA GPU**: 2–5 s per image. Swap the torch install line in
  `ocr-service/Dockerfile` to the CUDA index, add `--gpus all` to compose,
  done.
