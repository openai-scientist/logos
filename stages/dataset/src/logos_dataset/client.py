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

    Provider tokens go to the run's usage meter, which the runner turns into ``run.cost``.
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

        def on_call(call: dict) -> None:
            tokens = (call.get("tokens_in"), call.get("tokens_out"))
            if all(isinstance(n, int) and not isinstance(n, bool) for n in tokens):
                cached = call.get("tokens_cached")
                usage.add(role, *tokens, cached if isinstance(cached, int) else 0)

        return OpenAIClient(cfg, key, role=role.value, on_call=on_call)

    return factory
