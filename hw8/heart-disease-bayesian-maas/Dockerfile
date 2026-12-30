# ==========================================
# Стадия 1: Минимальное Runtime-окружение (со sklearn + skops, без PyMC)
# ==========================================
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock* ./
RUN uv sync --frozen --no-dev --no-group train --no-install-project

# ==========================================
# Стадия 2: Quality Gate (Ruff + ty + Pytest)
# ==========================================
FROM builder AS quality-gate

RUN uv sync --frozen --group train --group dev --no-install-project

COPY transformers.py validation.py service.py tasks.py app.py prepare_data.py train.py test_client.py ./
COPY artifacts/model_pipeline.skops ./artifacts/model_pipeline.skops
COPY tests/ ./tests/

RUN uv run ruff check . && \
    uv run ruff format --check . && \
    uv run ty check . && \
    uv run pytest -v

RUN touch /tmp/quality_passed

# ==========================================
# Стадия 3: Serverless Runtime (FastAPI + Uvicorn + sklearn.Pipeline)
# ==========================================
FROM python:3.12-slim AS runtime

WORKDIR /app
RUN useradd --create-home appuser

COPY --from=builder /app/.venv /app/.venv
COPY --from=quality-gate /tmp/quality_passed /tmp/quality_passed

COPY --chown=appuser:appuser transformers.py validation.py service.py app.py ./
COPY --chown=appuser:appuser artifacts/model_pipeline.skops ./artifacts/model_pipeline.skops

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH="/app/artifacts/model_pipeline.skops" \
    DECISION_THRESHOLD="0.35" \
    UVICORN_WORKERS="2" \
    PORT="8000"

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/health')" || exit 1

CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port ${PORT} --workers ${UVICORN_WORKERS}"]
