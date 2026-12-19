# Build (GPU, default):  docker build -t documind-ai .
# Build (CPU only):      docker build -t documind-ai:cpu --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu .
# Newer PyTorch (CUDA 13, needs a recent NVIDIA driver):
#   docker build -t documind-ai --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu130 --build-arg TORCH_VERSION=2.14.1 .

ARG PYTHON_IMAGE=python:3.12-slim-bookworm

# builder
FROM ${PYTHON_IMAGE} AS builder

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
ARG TORCH_VERSION=2.11.0

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

RUN python -m venv /opt/venv

WORKDIR /build

COPY pyproject.toml .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --index-url "${TORCH_INDEX_URL}" "torch==${TORCH_VERSION}" \
 && python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']))" > requirements.txt \
 && pip install -r requirements.txt \
 && find /opt/venv -type d -name "__pycache__" -prune -exec rm -rf {} +

# runtime
FROM ${PYTHON_IMAGE} AS runtime

# Optional OCR for scanned PDFs (adds ~100 MB): --build-arg INSTALL_OCR=true
ARG INSTALL_OCR=false

RUN if [ "$INSTALL_OCR" = "true" ]; then \
        apt-get update \
     && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-fra tesseract-ocr-ara \
     && rm -rf /var/lib/apt/lists/*; \
    fi \
 && groupadd --system --gid 10001 documind \
 && useradd --system --uid 10001 --gid documind --home-dir /data --no-create-home documind \
 && mkdir -p /data \
 && chown documind:documind /data

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUTF8=1 \
    # Everything the app writes lives in the /data volume (models cache included)
    HF_HOME=/data/huggingface \
    CHROMA_PERSIST_DIR=/data/chroma_db \
    SQLITE_DB_PATH=/data/app.db \
    UPLOAD_DIR=/data/uploaded_documents \
    LOG_DIR=/data/log \
    # Ollama runs on the host; see docker-compose.yml
    OLLAMA_BASE_URL=http://host.docker.internal:11434 \
    # Read by the NVIDIA Container Toolkit when the container is started with --gpus
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
# Source is owned by root and read-only for the app user
COPY app/ app/
COPY web/ web/

USER 10001:10001
VOLUME ["/data"]
EXPOSE 8000

# Long start period: the first start downloads the embedding model (~1.2 GB) into /data
HEALTHCHECK --interval=30s --timeout=5s --start-period=10m --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status != 200)"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

LABEL org.opencontainers.image.title="DocuMind AI" \
      org.opencontainers.image.description="Local RAG app: chat with your documents using a local LLM (Ollama)" \
      org.opencontainers.image.licenses="MIT"
