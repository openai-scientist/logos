import re

import logos_contract
from logos_contract import CONTRACT_VERSION, EventEnvelope, RunCreateRequest, is_compatible
from logos_contract.base import ContractModel


def test_contract_version_is_a_full_semantic_version():
    assert re.fullmatch(r"\d+\.\d+\.\d+", CONTRACT_VERSION)


def test_version_is_compatible_with_itself():
    assert is_compatible(CONTRACT_VERSION)
    assert not is_compatible("0.0.1")


def test_every_exported_name_resolves():
    assert [n for n in logos_contract.__all__ if not hasattr(logos_contract, n)] == []


def test_wire_models_share_the_contract_base():
    assert issubclass(RunCreateRequest, ContractModel)
    assert issubclass(EventEnvelope, ContractModel)


def test_resume_request_reveals_keys_only_on_the_wire():
    from logos_contract import PauseReason, RunResumeRequest, RunState

    req = RunResumeRequest.model_validate(
        {
            "models": {
                "stage": {"provider": "openai_compatible", "model": "a", "api_key": "k1"},
                "review": {"provider": "openai_compatible", "model": "b", "api_key": "k2"},
            },
            "integrations": {"s2": "k3"},
        }
    )
    assert "k1" not in repr(req) and "k3" not in repr(req)
    wire = req.to_wire()
    assert wire["models"]["stage"]["api_key"] == "k1"
    assert wire["models"]["review"]["api_key"] == "k2"
    assert wire["integrations"] == {"s2": "k3"}
    assert RunResumeRequest().to_wire() == {}
    state = RunState(
        engine_run_id="e",
        stage_run_id="s",
        phase="paused",
        step_key=None,
        waiting_input=False,
        open_gate=None,
        pause_reason="budget",
    )
    assert state.pause_reason is PauseReason.budget


def test_older_minor_versions_are_compatible():
    major, minor, _ = (int(part) for part in CONTRACT_VERSION.split("."))
    assert is_compatible(f"{major}.0.0") and is_compatible(f"{major}.{minor + 5}")
    assert not is_compatible(f"{major + 1}.0.0") and not is_compatible(f"{major - 1}.5.0")


def test_settings_default_to_empty_and_ride_the_request():
    from logos_contract import Capabilities

    assert Capabilities.model_fields["settings_schema"].default_factory() == {}
    assert RunCreateRequest.model_fields["settings"].default_factory() == {}


def test_contract_version_4():
    # 4.0.0: the research case replaced the topic and the charter's question (spec §19);
    # it also carries 3.3.0's hypothesis content events.
    assert CONTRACT_VERSION == "4.0.0"
    assert is_compatible("4.0.0") and not is_compatible("3.3.0")


def test_run_request_has_token_budget_not_usd(request_data):
    import pytest
    from pydantic import ValidationError

    request = RunCreateRequest.model_validate(request_data)
    assert request.token_budget == 4_000_000
    assert "budget_usd" not in RunCreateRequest.model_fields
    with pytest.raises(ValidationError):
        RunCreateRequest.model_validate({**request_data, "token_budget": 0})
    with pytest.raises(ValidationError):
        RunCreateRequest.model_validate({**request_data, "budget_usd": "10"})


def test_resume_and_consultation_carry_tokens():
    from logos_contract import (
        BudgetView,
        ConsultationRequest,
        RunResumeRequest,
        RunState,
        RunUsage,
        TokenUsage,
    )

    assert RunResumeRequest().token_budget is None
    assert RunResumeRequest(token_budget=9).to_wire() == {"token_budget": 9}
    assert "cost_usd" not in RunState.model_fields
    assert ConsultationRequest.model_fields["token_budget"].is_required()
    assert set(BudgetView.model_fields) == {"limit_tokens", "spent_tokens"}
    usage = RunUsage(usage={"stage": TokenUsage(input_tokens=3, output_tokens=1)})
    assert usage.usage["stage"].cached_tokens == 0
