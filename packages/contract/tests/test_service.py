import pytest
from pydantic import ValidationError

from logos_contract import Capabilities
from logos_contract.paths import ENGINE_RUN_GATE


def capabilities(**kwargs):
    return Capabilities.model_validate(
        dict(
            engine_key="hypothesis",
            engine_version="test",
            contract_version="2.0",
            stage_keys=["hypothesis"],
            output_schemas=[{"schema": "hypothesis.hypotheses/v1", "primary": True}],
            steps=[{"step_key": "draft", "label": "Draft", "order": 1}],
            auto_revision=False,
            profiles=[{}],
        )
        | kwargs
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"profiles": [{"domain": "ml"}]},
        {"output_schemas": [{"schema": "hypothesis.hypotheses/v1"}]},
        {"activity_types": ["experiment_design.critic.objection"]},
        {"integrations": ["search"], "optional_integrations": ["search"]},
    ],
)
def test_capabilities_reject_invalid_declarations(kwargs):
    with pytest.raises(ValidationError):
        capabilities(**kwargs)


def test_capabilities_providers_and_profile_support():
    caps = capabilities(profiles=[{}, {"domain": "ml"}])
    assert caps.providers == ["openai_compatible"]
    from logos_contract import ResearchProfile

    assert caps.supports(ResearchProfile(domain="unknown"))
    assert not caps.exact_support(ResearchProfile(domain="unknown"))
    assert caps.exact_support(ResearchProfile(domain="ml"))


def test_paths_format():
    assert ENGINE_RUN_GATE.format(engine_run_id="e1", gate_id="g1") == "/runs/e1/gates/g1"
