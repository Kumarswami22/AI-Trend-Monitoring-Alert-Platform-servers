# syntax=docker/dockerfile:1
FROM python:3.12-slim AS build
WORKDIR /src
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY pyproject.toml README.md alembic.ini ./
COPY app ./app
RUN pip wheel --wheel-dir /wheels ".[postgres]"

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DATABASE_URL=sqlite:////data/ai_trend_monitor.db \
    OUTPUT_DIR=/data/out \
    LOG_JSON=true
RUN useradd --create-home --uid 10001 app && mkdir -p /data && chown app /data
COPY --from=build /wheels /wheels
RUN pip install /wheels/*.whl && rm -rf /wheels
WORKDIR /home/app
USER app
VOLUME ["/data"]
# Default: the local scheduler (every 30 min in testing mode, weekly in production).
# One-off run: docker compose run --rm app python -m app.main --dry-run
CMD ["python", "-m", "app.scheduler"]
