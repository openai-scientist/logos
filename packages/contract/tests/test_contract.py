from logos_contract import CONTRACT_VERSION, RunCreateRequest, is_compatible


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
