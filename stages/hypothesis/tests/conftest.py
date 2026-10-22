"""Shared fixtures: the Kit, the run settings and an engine harness around the spec."""

from __future__ import annotations

import copy
import functools
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from logos_engine.testing import EngineHarness

from logos_hypothesis.engine import build_spec
from logos_hypothesis.kit import Kit
from tests.fixtures import FixtureLiterature, FixtureLLM
from tests.fixtures.metered import MeteredLLM

TOPIC = "Effect of sleep duration on exam performance in university students"
STAGE_KEY = "hypothesis"


async def no_sleep(_: float) -> None:
    return None


@pytest.fixture(scope="session", autouse=True)
def _fast_disk() -> Iterator[None]:
    """Skip work that only costs time in a test: fsync of every engine file, and the repeated
    parse of the packaged prompt YAML (a pure-Python parse of the same files, once per prompt)."""
    from logos_hypothesis.prompts import loader

    patch = pytest.MonkeyPatch()
    patch.setattr("logos_engine.store.os.fsync", lambda _fd: None)
    parse = functools.cache(loader._read_package_yaml)
    patch.setattr(loader, "_read_package_yaml", lambda *p: copy.deepcopy(parse(*p)))
    yield
    patch.undo()


class _RefusingTypeSafe:
    """Answers like TypeSafe does for the harness' made-up key: refused, so the decision falls
    through to the LLM. Without it every decision sent a real request over the network."""

    def system_one(self, **_: Any) -> Any:
        raise PermissionError("TypeSafe refused the API key")


@pytest.fixture(autouse=True)
def _no_typesafe_network(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    # `logos_engine.decide` is also the function, so the module is imported by name
    monkeypatch.setattr(
        importlib.import_module("logos_engine.decide"),
        "_typesafe_client",
        lambda _key: _RefusingTypeSafe(),
    )


def make_kit(literature: FixtureLiterature | None = None) -> Kit:
    lit = literature or FixtureLiterature()
    return Kit(literature=lambda _ctx, _settings: lit, sleep=no_sleep)


def run_settings(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    """The ``settings`` the Platform sends with a run: fast retries, a private literature cache."""
    return {
        "literature_inter_query_delay_sec": 0,
        "stage_max_retries": 1,
        "stage_retry_delay_sec": 0,
        "concurrency": 3,
        "literature_cache_dir": str(tmp_path / "cache"),
        **overrides,
    }


def research_case(**overrides: Any) -> dict[str, Any]:
    """A settled research case as the Platform sends it in ``inputs.params.case``."""
    case: dict[str, Any] = {
        "status": "settled",
        "intent": {"kind": "explain", "text": "Understand what drives exam performance"},
        "problem": {"text": TOPIC},
        "domains": ["education", "psychology"],
    }
    return {**case, **overrides}


def params(
    *, topic: str | None = None, domains: list[str] | None = None, **overrides: Any
) -> dict[str, Any]:
    """The ``inputs.params`` of a create request. ``topic`` and ``domains`` set the problem and
    the domains of the case; other keys (``guidance``, ``case``, ...) go into the params."""
    case = research_case()
    if topic is not None:
        case["problem"] = {"text": topic}
    if domains is not None:
        case["domains"] = domains
    return {"case": case, **overrides}


class I2HHarness(EngineHarness):
    """The engine harness with the hypothesis stage key and a fixture model for both roles."""

    llm: FixtureLLM
    literature: FixtureLiterature

    def create_body(self, mode: str = "auto", stage_run_id: str = "sr-1", **overrides: Any):
        body = super().create_body(mode, stage_run_id, **overrides)
        body["stage_key"] = STAGE_KEY
        body.setdefault("inputs", {"params": params()})
        return body


async def start_harness(
    tmp_path: Path,
    *,
    llm: FixtureLLM | None = None,
    literature: FixtureLiterature | None = None,
    **settings: Any,
) -> I2HHarness:
    model = llm or FixtureLLM()
    lit = literature or FixtureLiterature()
    factory: Callable[..., Any] = lambda role, _config, usage, _settings: MeteredLLM(  # noqa: E731
        model, usage, role.value
    )
    harness = I2HHarness(
        build_spec(make_kit(lit)),
        tmp_path / "runs",
        client_factory=factory,
        settings=run_settings(tmp_path, **settings),
    )
    harness.llm, harness.literature = model, lit
    return await harness.start()


@pytest.fixture
async def make(tmp_path: Path):
    """Build a started harness around the engine; every harness is stopped after the test."""
    started: list[EngineHarness] = []

    async def build(**kwargs: Any) -> I2HHarness:
        harness = await start_harness(tmp_path, **kwargs)
        started.append(harness)
        return harness

    yield build
    for harness in started:
        await harness.stop()
