"""Model clients and the TypeSafe judge, built from the run request (keys never touch disk)."""

from collections.abc import Callable

from logos_contract import ModelConfig, ModelRole
from logos_engine import StepError, UsageMeter

from logos_experiment_design.config import (
    ConfigError,
    ExperimentDesignSettings,
    JevConfig,
    LLMConfig,
    llm_config_from,
)
from logos_experiment_design.runtime.jev import Judge, TypeSafeJudge
from logos_experiment_design.runtime.llm import LLMClient

# (api key, judge model or None) -> a judge
JudgeFactory = Callable[[str, str | None], Judge]


def make_client_factory():
    """The engine ``ClientFactory`` for the roles ``stage`` and ``review``.

    Provider tokens go to the run's usage meter, which the runner turns into ``run.cost``.
    The retry delay is a run setting.
    """

    def factory(
        role: ModelRole, config: ModelConfig, usage: UsageMeter, settings: ExperimentDesignSettings
    ) -> LLMClient:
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
                usage.add(role, *tokens)

        return LLMClient(cfg, key, role=role.value, on_call=on_call)

    return factory


def typesafe_judge(api_key: str, model: str | None) -> Judge:
    return TypeSafeJudge(JevConfig(model=model), api_key=api_key)
