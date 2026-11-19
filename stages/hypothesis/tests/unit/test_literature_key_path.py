"""The Semantic Scholar key reaches a request only through the run's integrations."""

from types import SimpleNamespace

import httpx
import pytest
from pydantic import SecretStr

from logos_hypothesis.kit import literature_from_integrations
from logos_hypothesis.settings import HypothesisSettings

URL = "https://api.semanticscholar.org/graph/v1/paper/search"


async def _header_sent(integrations: dict[str, SecretStr]) -> str | None:
    """The ``x-api-key`` header of a request made by the provider the run's kit builds."""
    ctx = SimpleNamespace(integrations=integrations)
    settings = HypothesisSettings(literature_sources=["semantic_scholar"])
    search = literature_from_integrations(ctx, settings)  # type: ignore[arg-type]
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"data": []})

    provider = search._providers[0]
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    await provider._get(URL, {"query": "sleep"})
    return seen[0].headers.get("x-api-key")


async def test_a_key_in_the_run_integrations_is_the_header_of_the_request() -> None:
    assert await _header_sent({"semantic_scholar": SecretStr("run-key")}) == "run-key"


async def test_without_an_integration_no_key_is_sent_even_if_the_environment_has_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("S2_API_KEY", "env-key")
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "env-key")
    assert await _header_sent({}) is None


async def test_a_key_of_another_provider_is_not_sent_to_semantic_scholar() -> None:
    assert await _header_sent({"openalex": SecretStr("other")}) is None
