# syntax=docker/dockerfile:1
FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.9.13 /uv /bin/uv
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app

COPY pyproject.toml uv.lock LICENSE ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-editable

FROM python:3.12-slim
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY configs ./configs
COPY data/synthetic/nominal-v1.json ./data/synthetic/nominal-v1.json
RUN groupadd --system --gid 10001 stand \
    && useradd --system --uid 10001 --gid stand --no-create-home stand \
    && install -d -o stand -g stand /app/results

USER stand
EXPOSE 8000
CMD ["uvicorn", "energy_llm_lab.web:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
