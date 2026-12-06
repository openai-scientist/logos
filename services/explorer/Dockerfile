# Build context: the logos repo root. The explorer is outside the uv workspace and has its own deps.
FROM python:3.12-slim-bookworm@sha256:e697c81897302a4c4333bade000d98038fbb21eb064f8ee1fd42d02ebcd9d337
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1
WORKDIR /app
RUN groupadd --system app && useradd --system --gid app --home-dir /app app
COPY services/explorer/pyproject.toml /app/pyproject.toml
RUN pip install --no-cache-dir "data_formulator==0.7.0" "fastapi>=0.115" "uvicorn>=0.30" "httpx>=0.27"
COPY --chown=app:app services/explorer/app.py services/explorer/main.py /app/
USER app
EXPOSE 8004
CMD ["python", "main.py"]
