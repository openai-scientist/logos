"""``execution-api``: serve the engine. Infra settings come from ``EXECUTION_*``; the behaviour
settings come from the Platform with each run."""

from logos_contract import ModelConfig, ModelRole
from logos_engine import UsageMeter
from logos_engine.runtime import serve

from logos_execution.engine import build_spec
from logos_execution.settings import ExecutionSettings


def no_model(
    role: ModelRole, config: ModelConfig, usage: UsageMeter, settings: ExecutionSettings
) -> None:
    raise RuntimeError("The execution engine calls no model.")


def main() -> None:
    serve(build_spec(), no_model)


if __name__ == "__main__":
    main()
