FROM ghcr.io/astral-sh/uv:0.13.10 AS uv
FROM python:3.11-slim AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY README.md ./
COPY src src
COPY scripts scripts
COPY data/manifest.yaml data/ipc_bns_mapping.csv data/
RUN uv sync --frozen --no-dev
ENV EMBED_CACHE_DIR=/opt/models
RUN uv run --no-sync python scripts/warm_models.py

FROM python:3.11-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN useradd --uid 10001 --create-home app
WORKDIR /app
COPY --from=builder /app /app
COPY --from=builder --chown=10001:10001 /opt/models /opt/models
RUN mkdir -p /app/data /app/eval/results && chown -R app:app /app/data /app/eval
ENV PATH=/app/.venv/bin:$PATH EMBED_CACHE_DIR=/opt/models PYTHONUNBUFFERED=1
USER app

FROM runtime AS api
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)"
CMD ["uvicorn", "nyaya.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-proxy-headers", "--root-path", "/api"]

FROM runtime AS ui
COPY ui ui
COPY .streamlit/config.toml .streamlit/config.toml
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=3)"
CMD ["streamlit", "run", "ui/app.py", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
