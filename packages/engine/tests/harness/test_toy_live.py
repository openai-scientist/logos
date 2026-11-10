"""The toy engine with real models. Opt in with ``LOGOS_STAGE_*`` and ``LOGOS_REVIEW_*`` (suffixes
BASE_URL, MODEL and API_KEY; PROVIDER is optional), the names ``deploy/.env`` uses. The run
request refuses a review model equal to the stage model. Keys go into the run request only."""

import os

import pytest
from logos_contract import ModelRole

from logos_engine import UsageMeter, model_client
from logos_engine.harness import to_engine_spec
from logos_engine.testing import EngineHarness

from .toy_engine import TOY, TOY_WITH_PINNED, published

_ROLES = ("STAGE", "REVIEW")
_VARIABLES = [f"LOGOS_{r}_{s}" for r in _ROLES for s in ("BASE_URL", "MODEL", "API_KEY")]

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        any(name not in os.environ for name in _VARIABLES),
        reason="the LOGOS_STAGE_* and LOGOS_REVIEW_* model variables are not set",
    ),
]


def _model(role: str) -> dict:
    return {
        "provider": os.environ.get(f"LOGOS_{role}_PROVIDER", "openai_compatible"),
        "base_url": os.environ[f"LOGOS_{role}_BASE_URL"],
        "model": os.environ[f"LOGOS_{role}_MODEL"],
        "api_key": os.environ[f"LOGOS_{role}_API_KEY"],
    }


def _models() -> dict:
    return {"stage": _model("STAGE"), "review": _model("REVIEW")}


def _real_client(role: ModelRole, config, usage: UsageMeter, settings=None):
    return model_client(role, config, usage)


async def test_toy_engine_publishes_with_green_contract(tmp_path):
    async with EngineHarness(to_engine_spec(TOY), tmp_path, client_factory=_real_client) as h:
        run = await h.create(mode="light", models=_models())
        await h.wait_phase(run, "published", timeout=180)
        await h.wait_delivered(run)
        assert published(h)[0] == [] and "toy.item" in h.platform.types()


async def test_auto_mode_queues_pinned_and_ends_with_ready_gap(tmp_path):
    spec = to_engine_spec(TOY_WITH_PINNED)
    async with EngineHarness(spec, tmp_path, client_factory=_real_client) as h:
        run = await h.create(mode="auto", models=_models())
        await h.wait_phase(run, "published", timeout=180)
        await h.wait_delivered(run)
        assert "ready_to_select_set" in published(h)[0] and h.platform.of_type("toy.inbox_item")
