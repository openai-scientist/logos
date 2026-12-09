from unittest.mock import patch

from fastapi.testclient import TestClient

from app import _SafeClient, app


def test_insight_renders_chart_and_returns_model_result():
    request = {
        "chart": {"mark": "bar", "encoding": {"x": {"field": "x", "type": "nominal"}}},
        "rows": [{"x": "A"}],
        "gateway_base": "https://example.test",
        "lease": "secret",
        "model": "test",
    }
    with (
        patch("data_formulator.agents.client_utils.Client"),
        patch("data_formulator.agents.agent_chart_insight.ChartInsightAgent") as agent,
    ):
        agent.return_value.run.return_value = [
            {"status": "ok", "title": "Title", "takeaways": ["A"]}
        ]
        response = TestClient(app).post("/insight", json=request)
    assert response.status_code == 200
    assert response.json() == {"title": "Title", "takeaways": ["A"]}
    args = agent.return_value.run.call_args.args
    assert args[0].startswith("iVBOR")
    assert args[1:] == ("bar", ["x"])


def test_insight_does_not_expose_provider_error():
    request = {
        "chart": {"mark": "bar"},
        "rows": [],
        "gateway_base": "https://example.test",
        "lease": "secret",
        "model": "test",
    }
    with patch("data_formulator.agents.client_utils.Client", side_effect=ValueError("secret")):
        response = TestClient(app).post("/insight", json=request)
    assert response.status_code == 422
    assert response.json() == {"detail": {"code": "INSIGHT_UNAVAILABLE"}}


def test_provider_error_is_sanitized_before_agent_can_log_it():
    class Client:
        def get_completion(self, **kwargs):
            raise ValueError("secret")

    try:
        _SafeClient(Client()).get_completion()
    except RuntimeError as error:
        assert str(error) == "Model request failed"
    else:
        raise AssertionError("expected an error")
