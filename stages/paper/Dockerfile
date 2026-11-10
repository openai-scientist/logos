# Build context: the logos repo root (the uv workspace needs packages/ and the root lock).
FROM python:3.12-slim-bookworm AS builder
COPY --from=ghcr.io/astral-sh/uv:0.11.8 /uv /uvx /bin/
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/app/runtime-env
COPY . .
RUN uv sync --frozen --no-dev --no-editable --package logos-paper

# tectonic compiles paper.tex; a pinned release, checked against its published hash.
FROM debian:bookworm-slim AS tectonic
ARG TECTONIC_VERSION=0.17.0
ARG TECTONIC_SHA256=8533d07f9ccbd7a65824b9e0459041bca34af1eb33daba48f59215593753a3b7
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL -o /tmp/tectonic.tar.gz "https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%40${TECTONIC_VERSION}/tectonic-${TECTONIC_VERSION}-x86_64-unknown-linux-musl.tar.gz" \
    && echo "${TECTONIC_SHA256}  /tmp/tectonic.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/tectonic.tar.gz -C /usr/local/bin tectonic

FROM python:3.12-slim-bookworm AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH="/app/runtime-env/bin:$PATH" \
    MPLCONFIGDIR=/app/.cache/matplotlib XDG_CACHE_HOME=/app/.cache
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates fontconfig \
    && rm -rf /var/lib/apt/lists/*
RUN groupadd --system app && useradd --system --gid app --home-dir /app app
COPY --from=tectonic /usr/local/bin/tectonic /usr/local/bin/tectonic
COPY --from=builder --chown=app:app /app/runtime-env /app/runtime-env
COPY --chown=app:app stages/paper /app/project
WORKDIR /app/project
RUN mkdir -p /app/project/runs /app/.cache && chown -R app:app /app/project /app/.cache
USER app
# Warm the TeX bundle cache once, so a run does not download it on its first paper.
RUN printf '\\documentclass{article}\\usepackage{geometry,graphicx,array,booktabs,longtable,caption,xcolor,hyperref}\\begin{document}x\\end{document}' > /tmp/w.tex \
    && tectonic --outdir /tmp /tmp/w.tex && rm -f /tmp/w.*
EXPOSE 8000
CMD ["python", "-m", "logos_paper.main"]
