FROM python:3.12-slim-bookworm@sha256:e697c81897302a4c4333bade000d98038fbb21eb064f8ee1fd42d02ebcd9d337
COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /usr/local/bin/uv
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 \
    FASTEMBED_CACHE_PATH=/models/fastembed HF_HOME=/models/huggingface
WORKDIR /app
COPY services/papers/pyproject.toml services/papers/uv.lock /app/
RUN uv sync --locked --no-dev
COPY services/papers/ /app/
EXPOSE 8006
CMD ["uv", "run", "--no-sync", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8006"]
