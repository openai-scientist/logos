"""``experiment-design-api``: serve the engine. Infra settings come from ``EXPERIMENT_DESIGN_*``;
the science settings come from the Platform with each run."""

from logos_engine.runtime import serve

from logos_experiment_design.client import make_client_factory
from logos_experiment_design.engine import build_spec


def main() -> None:
    serve(build_spec(), make_client_factory())


if __name__ == "__main__":
    main()
