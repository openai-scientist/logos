# Build context: the logos repo root (the uv workspace needs packages/ and the root lock).
FROM python:3.12-slim-bookworm@sha256:e697c81897302a4c4333bade000d98038fbb21eb064f8ee1fd42d02ebcd9d337 AS builder
COPY --from=ghcr.io/astral-sh/uv:0.11.8@sha256:3b7b60a81d3c57ef471703e5c83fd4aaa33abcd403596fb22ab07db85ae91347 /uv /uvx /bin/
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/app/runtime-env
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-editable --package management

# Tectonic compiles a design's analysis plan (workspace/design/exports.py) and a paper to PDF.
FROM debian:bookworm-slim@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc AS tectonic
ARG TARGETARCH
ARG TECTONIC_VERSION=0.15.0
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
RUN case "${TARGETARCH}" in \
      amd64) triple=x86_64-unknown-linux-musl ;; \
      arm64) triple=aarch64-unknown-linux-musl ;; \
      *) echo "unsupported architecture ${TARGETARCH}" >&2; exit 1 ;; \
    esac \
    && curl -fsSL "https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%40${TECTONIC_VERSION}/tectonic-${TECTONIC_VERSION}-${triple}.tar.gz" \
       | tar -xz -C /usr/local/bin tectonic \
    && tectonic --version

FROM python:3.12-slim-bookworm@sha256:e697c81897302a4c4333bade000d98038fbb21eb064f8ee1fd42d02ebcd9d337 AS runtime
# A large table read in a thread leaves less memory held after it with two heaps, not eight for
# each core, and with Arrow on the same allocator, which can hand its free memory back.
ENV MALLOC_ARENA_MAX=2 ARROW_DEFAULT_MEMORY_POOL=system
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH="/app/runtime-env/bin:$PATH" HOME=/app
WORKDIR /app
# pandoc makes the Word file of a paper.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates fontconfig pandoc \
    && rm -rf /var/lib/apt/lists/*
RUN groupadd --system app && useradd --system --gid app --home-dir /app app
COPY --from=tectonic /usr/local/bin/tectonic /usr/local/bin/tectonic
# Warm tectonic's package cache before the code is copied, so this layer stays cached when the code
# changes. A failed download (the bundle host can time out) does not fail the build: the first PDF
# export then fetches what it needs.
RUN mkdir -p /app/.cache /tmp/warm && chown -R app:app /app/.cache /tmp/warm
COPY --chown=app:app services/management/docker/*-warm.tex /tmp/warm/
USER app
RUN cd /tmp/warm && for f in *-warm.tex; do \
      for i in 1 2 3; do tectonic --chatter minimal "$f" && break; sleep 5; done; done; \
    rm -rf /tmp/warm/*; true
USER root
COPY --from=builder --chown=app:app /app/runtime-env /app/runtime-env
COPY --chown=app:app services/management/alembic.ini ./alembic.ini
COPY --chown=app:app services/management/alembic ./alembic
COPY --chown=app:app services/management/scripts ./scripts
RUN mkdir -p /app/var/storage && chown -R app:app /app/var
USER app
EXPOSE 8080
CMD ["uvicorn", "management.main:app", "--host", "0.0.0.0", "--port", "8080", "--timeout-graceful-shutdown", "30", \
     "--timeout-keep-alive", "75"]
