# syntax=docker/dockerfile:1
#
# LyriX API server and GPU worker, with CUDA PyTorch, Demucs, Seed-VC and
# WhisperX. Normally built and run by ../docker-compose.yml; see
# ../docs/DOCKER.md. The host only needs the NVIDIA driver and the NVIDIA
# Container Toolkit: the CUDA libraries come from the PyTorch wheels.

ARG PYTHON_IMAGE=python:3.11-slim-bookworm

# Seed-VC's code (the repository is archived, so main no longer moves).
FROM scratch AS seedvc-src
ARG SEEDVC_REF=main
ADD https://github.com/Plachtaa/seed-vc.git#${SEEDVC_REF} /

# Python packages, built where there is a compiler (pyworld has no Linux wheel).
FROM ${PYTHON_IMAGE} AS deps
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY requirements-gpu.lock ./
RUN pip install -r requirements-gpu.lock
# See requirements-gpu.in for why --no-deps.
RUN pip install --no-deps whisperx==3.3.1
# YouTube changes often, so yt-dlp has its own quick layer: raise the version
# (LYRIX_YTDLP_VERSION with compose) and rebuild when links stop working.
ARG YTDLP_VERSION=2026.12.12
RUN pip install "yt-dlp[default]==${YTDLP_VERSION}"

FROM ${PYTHON_IMAGE} AS runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 lyrix

COPY --from=deps /opt/venv /opt/venv
COPY --from=seedvc-src / /opt/seed-vc

# CTranslate2 (WhisperX) looks for cuDNN and cuBLAS on the library path; use
# the ones PyTorch installed.
ENV PATH=/opt/venv/bin:$PATH \
    LD_LIBRARY_PATH=/opt/venv/lib/python3.11/site-packages/nvidia/cudnn/lib:/opt/venv/lib/python3.11/site-packages/nvidia/cublas/lib \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    HF_HOME=/models/huggingface \
    TORCH_HOME=/models/torch \
    XDG_CACHE_HOME=/models/cache \
    LYRIX_DATA_DIR=/data \
    LYRIX_SEEDVC_DIR=/opt/seed-vc

WORKDIR /app
# Seed-VC downloads its weights to ./checkpoints of wherever it runs: /app in
# in-process mode, its own folder in subprocess mode. Keep both on /models.
RUN mkdir -p /data /models/seed-vc \
    && rm -rf /opt/seed-vc/checkpoints \
    && ln -s /models/seed-vc /opt/seed-vc/checkpoints \
    && ln -s /models/seed-vc /app/checkpoints \
    && chown -R lyrix:lyrix /data /models

COPY lyrix ./lyrix
USER lyrix

# Fail the build, not the first song, if an engine can't even be imported.
RUN XDG_CACHE_HOME=/tmp/cache PYTHONPATH=/opt/seed-vc python -c "import torch, torchaudio, demucs.pretrained, pyworld, whisperx, edge_tts, yt_dlp, uroman, seed_vc_wrapper; assert torch.version.cuda, 'CPU-only PyTorch'" \
    && rm -rf /tmp/cache

VOLUME ["/data", "/models"]
EXPOSE 8000

# /api/health answers as soon as the server is up; models load after that.
HEALTHCHECK --interval=30s --timeout=20s --start-period=120s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=15)"]

# One process only: the job queue and the GPU models live inside it.
CMD ["uvicorn", "lyrix.main:app", "--host", "0.0.0.0", "--port", "8000"]
