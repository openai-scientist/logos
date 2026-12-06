"""Model clients, built from the run request (keys never touch disk)."""

from logos_contract import ModelConfig, ModelRole
from logos_engine import OpenAIClient, UsageMeter, model_client

from logos_writing.settings import WritingSettings


def make_client_factory():
    """The engine ``ClientFactory`` for the roles ``stage`` and ``review``."""

    def factory(
        role: ModelRole, config: ModelConfig, usage: UsageMeter, settings: WritingSettings
    ) -> OpenAIClient:
        return model_client(role, config, usage, retry_base_delay=settings.retry_base_delay)

    return factory
