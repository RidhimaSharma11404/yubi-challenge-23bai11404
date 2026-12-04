FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

# libgomp1 is required by LightGBM on Debian slim images
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN pip install --no-cache-dir uv==0.13.12 && \
    uv sync --frozen --extra dev --no-install-project

COPY src/ ./src/
COPY tests/ ./tests/

CMD ["sh", "-c", ".venv/bin/pytest -q -m 'not slow' && .venv/bin/python -m src.cli benchmark --profile run --out-dir /tmp/results"]
