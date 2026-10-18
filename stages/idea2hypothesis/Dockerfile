# Build context: the logos repo root (the uv workspace needs packages/ and the root lock).
FROM python:3.12-slim-bookworm AS builder
COPY --from=ghcr.io/astral-sh/uv:0.11.8 /uv /uvx /bin/
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/app/runtime-env
COPY . .
RUN uv sync --frozen --no-dev --no-editable --package idea2hypothesis --extra api

FROM python:3.12-slim-bookworm AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH="/app/runtime-env/bin:$PATH"
WORKDIR /app
RUN groupadd --system app && useradd --system --gid app --home-dir /app app
COPY --from=builder --chown=app:app /app/runtime-env /app/runtime-env
COPY --chown=app:app stages/idea2hypothesis /app/project
WORKDIR /app/project
RUN mkdir -p /app/project/runs && chown -R app:app /app/project
USER app
EXPOSE 8000
CMD ["uvicorn", "idea2hypothesis.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
