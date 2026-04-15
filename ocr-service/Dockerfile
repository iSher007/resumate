FROM python:3.12-slim

# System deps: libheif for HEIC, libgl/libglib for Pillow + OpenCV-ish paths
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libheif1 \
    libjpeg62-turbo \
    libpng16-16 \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/root/.cache/huggingface \
    TRANSFORMERS_OFFLINE=0

WORKDIR /app

# Install torch CPU wheels explicitly to avoid the default CUDA wheels.
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
    torch==2.7.1 torchvision==0.22.1

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY main.py .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-keep-alive", "120"]
