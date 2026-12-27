# Build context: the logos repo root (the uv workspace needs packages/ and the root lock).
FROM python:3.12-slim-bookworm@sha256:e697c81897302a4c4333bade000d98038fbb21eb064f8ee1fd42d02ebcd9d337 AS builder
COPY --from=ghcr.io/astral-sh/uv:0.11.8@sha256:3b7b60a81d3c57ef471703e5c83fd4aaa33abcd403596fb22ab07db85ae91347 /uv /uvx /bin/
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/app/runtime-env
COPY . .
RUN uv sync --frozen --no-dev --no-editable --package logos-writing

# Tectonic compiles the papers: one static binary that runs BibTeX and fetches TeX packages.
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
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH="/app/runtime-env/bin:$PATH" \
    HOME=/app MPLCONFIGDIR=/app/.cache/matplotlib
WORKDIR /app
# pandoc converts the paper to a Word file for journals that ask for one.
# fonts-noto-cjk: a source's author written in Korean, Japanese or Chinese prints in the PDF.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates fontconfig pandoc \
       fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/*
RUN groupadd --system app && useradd --system --gid app --home-dir /app app
COPY --from=tectonic /usr/local/bin/tectonic /usr/local/bin/tectonic
COPY --from=builder --chown=app:app /app/runtime-env /app/runtime-env
COPY --chown=app:app stages/writing /app/project
WORKDIR /app/project
RUN mkdir -p /app/project/runs /app/.cache && chown -R app:app /app/project /app/.cache
USER app
RUN cd /tmp && cp /app/project/docker/warm.tex /app/project/docker/warm.bib \
       /app/project/docker/warm-cjk.tex . \
    && tectonic --chatter minimal --reruns 2 warm.tex && tectonic --chatter minimal warm-cjk.tex \
    && rm -f warm.* warm-cjk.* \
    && python -c "import matplotlib.pyplot"
EXPOSE 8000
CMD ["python", "-m", "logos_writing.main"]
