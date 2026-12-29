"""Title conventions that do not require a running model."""

import pytest

from management.explore import service, titles


def test_data_titles():
    assert service.data_title([]) == "New analysis"
    assert service.data_title(["Bank"]) == "Bank"
    assert service.data_title(["Bank", "Jobs"]) == "Bank & Jobs"
    assert service.data_title(["Bank", "Jobs", "Other"]) == "Bank + 2 more"


@pytest.mark.parametrize(
    "question, expected",
    [
        ("show me subscription by job", "Subscription by job"),
    ],
)
def test_fallback(question, expected):
    assert titles.fallback(question) == expected
    assert len(titles.fallback(question * 20)) <= 60


async def test_model_failure_uses_fallback(monkeypatch):
    from types import SimpleNamespace

    class Factory:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *args):
            pass

    async def no_model(*_args):
        raise RuntimeError("no model")

    monkeypatch.setattr(titles.formulator, "model", no_model)
    state = SimpleNamespace(session_factory=Factory)
    result = await titles.generate(state, "show me jobs", [], None, None)
    assert result == "Jobs"


@pytest.mark.parametrize(
    "response, title",
    [
        ('"Subscription by Job."', "Subscription by Job"),
        ("Subscription " * 6, "Show jobs by subscription"),  # too long: the question stands
    ],
)
async def test_the_models_title_is_cleaned_and_a_long_one_is_dropped(monkeypatch, response, title):
    question = "Show jobs by subscription"
    from types import SimpleNamespace

    class Factory:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *args):
            pass

    async def model(*_args):
        return SimpleNamespace(base_url="http://model", api_key="secret", model="explore")

    class Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, **kwargs):
            assert question in kwargs["json"]["messages"][1]["content"]
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"choices": [{"message": {"content": response}}]},
            )

    monkeypatch.setattr(titles.formulator, "model", model)
    monkeypatch.setattr(titles.httpx, "AsyncClient", Client)
    state = SimpleNamespace(
        session_factory=Factory, settings=SimpleNamespace(explorer_timeout_seconds=1)
    )
    assert await titles.generate(state, question, ["Bank"], None, None) == title
