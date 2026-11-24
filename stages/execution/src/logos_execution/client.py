"""Model clients, built from the run request (keys never touch disk)."""

from logos_contract import ModelConfig, ModelRole
from logos_engine import OpenAIClient, UsageMeter, model_client

from logos_execution.settings import ExecutionSettings


def make_client_factory():
    """The engine ``ClientFactory`` for the roles ``stage`` and ``review``."""

    def factory(
        role: ModelRole, config: ModelConfig, usage: UsageMeter, settings: ExecutionSettings
    ) -> OpenAIClient:
        return model_client(role, config, usage)

    return factory
