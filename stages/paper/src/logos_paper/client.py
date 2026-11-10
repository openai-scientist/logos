"""Model clients, built from the run request (keys never touch disk)."""

from logos_contract import ModelConfig, ModelRole
from logos_engine import OpenAIClient, UsageMeter, model_client

from logos_paper.settings import PaperSettings


def make_client_factory():
    """The engine ``ClientFactory`` for the roles ``stage``, ``review`` and ``vision``."""

    def factory(
        role: ModelRole, config: ModelConfig, usage: UsageMeter, settings: PaperSettings
    ) -> OpenAIClient:
        return model_client(role, config, usage)

    return factory
