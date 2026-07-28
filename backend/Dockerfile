# backend/Dockerfile
#
# Build context is the PROJECT ROOT (see docker-compose.yml's
# `build.context: .`), not this directory - that's required so this image
# can COPY both prompt_to_prompt/ (the inference engine) and backend/
# (the API) into the same image.

FROM python:3.11-slim AS base

# --- OS deps -----------------------------------------------------------
# build-essential: some transitive deps (e.g. tokenizers) build native
#   extensions if a matching wheel isn't available for the image's arch.
# libgl1: Pillow/vae-decode-adjacent operations occasionally pull in
#   OpenCV-family shared libs transitively; harmless to include, avoids a
#   confusing runtime ImportError on some base images.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# --- Python deps ---------------------------------------------------------
# Copy dependency manifests first (better layer caching: code changes
# don't invalidate the (slow) torch/diffusers install layer).
COPY prompt_to_prompt/pyproject.toml prompt_to_prompt/ATTRIBUTION.md /app/prompt_to_prompt/
COPY backend/requirements.txt /app/backend/requirements.txt

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/backend/requirements.txt

# --- App code --------------------------------------------------------------
COPY prompt_to_prompt/ /app/prompt_to_prompt/
COPY backend/ /app/backend/

RUN pip install --no-cache-dir -e /app/prompt_to_prompt

WORKDIR /app/backend

# Non-root user (production hardening)
RUN useradd -m -u 1000 appuser \
    && mkdir -p /app/backend/storage /home/appuser/.cache/huggingface \
    && chown -R appuser:appuser /app /home/appuser/.cache
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=5)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
