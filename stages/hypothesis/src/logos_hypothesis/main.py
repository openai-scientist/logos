"""Serve the engine: ``python -m logos_hypothesis.main``. The environment holds
``HYPOTHESIS_SERVICE_KEY`` (required), ``HYPOTHESIS_RUNS_ROOT`` and ``HYPOTHESIS_PORT``. The science
settings come from the Platform with each run; an admin edits them through the Platform's
``/api/v1/admin/engines/hypothesis/settings``.
"""

from logos_engine.runtime import serve

from logos_hypothesis.engine import build_spec
from logos_hypothesis.kit import Kit
from logos_hypothesis.llm.factory import client_factory


def main() -> None:
    serve(build_spec(Kit()), client_factory())


if __name__ == "__main__":
    main()
