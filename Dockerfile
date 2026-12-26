FROM ghcr.io/astral-sh/uv:0.13.15 AS uv
FROM python:3.11-slim

COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/computetrace-venv \
    UV_LINK_MODE=copy \
    HF_HUB_DISABLE_XET=1 \
    PYTHONUNBUFFERED=1

WORKDIR /study
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-install-project
COPY src/ src/
COPY configs/ configs/
COPY tests/ tests/
COPY results/features.csv results/features.csv
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked

ENTRYPOINT ["/opt/computetrace-venv/bin/computetrace"]
