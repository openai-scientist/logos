# Build context: the logos repo root (the uv workspace needs packages/ and the root lock).
FROM python:3.12-slim-bookworm AS builder
COPY --from=ghcr.io/astral-sh/uv:0.11.8 /uv /uvx /bin/
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/app/runtime-env
COPY . .
RUN uv sync --frozen --no-dev --no-editable --package logos-writing

# Tectonic compiles the papers: one static binary that runs BibTeX and fetches TeX packages.
FROM debian:bookworm-slim AS tectonic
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

FROM python:3.12-slim-bookworm AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH="/app/runtime-env/bin:$PATH" \
    HOME=/app MPLCONFIGDIR=/app/.cache/matplotlib
WORKDIR /app
# pandoc converts the paper to a Word file for journals that ask for one.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates fontconfig pandoc \
    && rm -rf /var/lib/apt/lists/*
RUN groupadd --system app && useradd --system --gid app --home-dir /app app
COPY --from=tectonic /usr/local/bin/tectonic /usr/local/bin/tectonic
COPY --from=builder --chown=app:app /app/runtime-env /app/runtime-env
COPY --chown=app:app stages/writing /app/project
WORKDIR /app/project
RUN mkdir -p /app/project/runs /app/.cache && chown -R app:app /app/project /app/.cache
USER app
RUN cd /tmp && cp /app/project/docker/warm.tex /app/project/docker/warm.bib . \
    && tectonic --chatter minimal --reruns 2 warm.tex && rm -f warm.* \
    && python -c "import matplotlib.pyplot"
EXPOSE 8000
CMD ["python", "-m", "logos_writing.main"]
