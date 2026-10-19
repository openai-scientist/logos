"""``experiment-design-api``: serve the engine. Infra settings come from ``EXPERIMENT_DESIGN_*``;
the science settings come from the Platform with each run."""

import os

from logos_engine.runtime import Settings, serve

from logos_experiment_design.client import make_client_factory, typesafe_judge
from logos_experiment_design.engine import ENGINE_KEY, build_spec


def main() -> None:
    settings = Settings.from_env(ENGINE_KEY, os.environ)
    spec = build_spec(settings.runs_root, typesafe_judge)
    serve(spec, make_client_factory())


if __name__ == "__main__":
    main()
