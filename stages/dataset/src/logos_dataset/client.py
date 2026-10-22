"""Model clients, built from the run request (keys never touch disk).

The client is the shared ``logos_engine.OpenAIClient``.
"""

from logos_contract import ModelConfig, ModelRole
from logos_engine import (
    ConfigError,
    LLMConfig,
    OpenAIClient,
    StepError,
    UsageMeter,
    llm_config_from,
)

from logos_dataset.settings import DatasetSettings


def make_client_factory():
    """The engine ``ClientFactory`` for the roles ``stage`` and ``review``.

    The client charges the run's usage meter (reported tokens, and a bound for unreported ones),
    which the runner turns into ``run.cost``.
    The retry delay is a run setting.
    """

    def factory(
        role: ModelRole, config: ModelConfig, usage: UsageMeter, settings: DatasetSettings
    ) -> OpenAIClient:
        key = config.api_key.get_secret_value() if config.api_key else ""
        if not key:
            raise StepError("VALIDATION_ERROR", f"missing api_key for the {role.value} model")
        base = LLMConfig(
            base_url="http://unset.invalid",
            model="unset",
            retry_base_delay=settings.retry_base_delay,
        )
        try:
            cfg = llm_config_from(config, base)
        except ConfigError as exc:
            raise StepError("VALIDATION_ERROR", str(exc)) from None

        return OpenAIClient(cfg, key, role=role.value, usage=usage)

    return factory
