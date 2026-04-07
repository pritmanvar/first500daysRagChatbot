# ============================================================
# Dockerfile for First500days AI Agent
# The FAISS index is baked into the image at build time.
# ============================================================

FROM python:3.11-slim

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application source
COPY app/ ./app/
COPY scripts/ ./scripts/
COPY data/ ./data/
COPY static/ ./static/

# ── Build-time args (needed by ingest.py to call the embeddings API) ──
ARG OPENAI_API_KEY
ARG EMBEDDING_MODEL=text-embedding-3-small
# Azure OpenAI (only needed when using Azure instead of OpenAI)
ARG AZURE_OPENAI_ENDPOINT
ARG AZURE_OPENAI_API_KEY
ARG AZURE_OPENAI_API_VERSION=2024-02-01
ARG AZURE_OPENAI_EMBEDDING_DEPLOYMENT

# Expose as env vars so ingest.py can read them
ENV OPENAI_API_KEY=${OPENAI_API_KEY}
ENV EMBEDDING_MODEL=${EMBEDDING_MODEL}
ENV AZURE_OPENAI_ENDPOINT=${AZURE_OPENAI_ENDPOINT}
ENV AZURE_OPENAI_API_KEY=${AZURE_OPENAI_API_KEY}
ENV AZURE_OPENAI_API_VERSION=${AZURE_OPENAI_API_VERSION}
ENV AZURE_OPENAI_EMBEDDING_DEPLOYMENT=${AZURE_OPENAI_EMBEDDING_DEPLOYMENT}
ENV VECTORSTORE_PATH=/app/vectorstore/faiss_index

# Build the FAISS index — baked into the image so the container is self-contained
RUN python scripts/ingest.py

# ── Runtime ──
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
