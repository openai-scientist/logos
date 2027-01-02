"""``writing-api``: serve the engine. Infra settings come from ``WRITING_*``; the science settings
come from the Platform with each run."""

import os

from logos_engine.runtime import Settings, serve

from logos_writing.client import make_client_factory
from logos_writing.engine import ENGINE_KEY, build_spec


def main() -> None:
    settings = Settings.from_env(ENGINE_KEY, os.environ)
    serve(build_spec(settings.runs_root), make_client_factory())


if __name__ == "__main__":
    main()
