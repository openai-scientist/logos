"""Model clients, built from the run request (keys never touch disk)."""

from logos_contract import ModelConfig, ModelRole
from logos_engine import OpenAIClient, UsageMeter, model_client

from logos_experiment_design.config import ExperimentDesignSettings


def make_client_factory():
    """The engine ``ClientFactory`` for the roles ``stage`` and ``review``; the retry delay is a
    run setting."""

    def factory(
        role: ModelRole, config: ModelConfig, usage: UsageMeter, settings: ExperimentDesignSettings
    ) -> OpenAIClient:
        return model_client(role, config, usage, retry_base_delay=settings.retry_base_delay)

    return factory
