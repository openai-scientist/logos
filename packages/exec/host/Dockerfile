# The kernel host image: the logos-exec package (KernelHost) and a static docker CLI. With sandboxd
# it is the only image that talks to the docker socket; it starts one kernel container per study
# from the kernel image (task exec:image). Build from the repository root:
# docker build -f packages/exec/host/Dockerfile -t logos-kernel-host .
FROM python:3.12-slim-bookworm@sha256:e697c81897302a4c4333bade000d98038fbb21eb064f8ee1fd42d02ebcd9d337 AS builder
COPY --from=ghcr.io/astral-sh/uv:0.11.8@sha256:3b7b60a81d3c57ef471703e5c83fd4aaa33abcd403596fb22ab07db85ae91347 /uv /uvx /bin/
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/app/runtime-env
COPY . .
RUN uv sync --frozen --no-dev --no-editable --package logos-exec

# The docker CLI only: no daemon.
FROM docker:27.5.1-cli@sha256:851f91d241214e7c6db86513b270d58776379aacc5eb9c4a87e5b47115e3065c AS docker-cli

FROM python:3.12-slim-bookworm@sha256:e697c81897302a4c4333bade000d98038fbb21eb064f8ee1fd42d02ebcd9d337 AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH="/app/runtime-env/bin:$PATH" HOME=/tmp
WORKDIR /app
RUN groupadd --system app && useradd --system --gid app --home-dir /tmp app
COPY --from=docker-cli /usr/local/bin/docker /usr/local/bin/docker
COPY --from=builder --chown=app:app /app/runtime-env /app/runtime-env
# The user reaches the socket through the host's docker group, added at run time (group_add).
USER app
EXPOSE 8080
CMD ["kernel-host"]
