"""The toy engine with a real model. Opt in with LOGOS_STAGE_BASE_URL, LOGOS_STAGE_MODEL and
LOGOS_STAGE_API_KEY (LOGOS_STAGE_PROVIDER is optional), the names ``deploy/.env`` uses. The key
goes into the run request only."""

import os

import pytest
from logos_contract import ModelRole

from logos_engine import UsageMeter, model_client
from logos_engine.harness import to_engine_spec
from logos_engine.testing import EngineHarness

from .toy_engine import TOY, TOY_WITH_PINNED, published

_VARIABLES = ("LOGOS_STAGE_BASE_URL", "LOGOS_STAGE_MODEL", "LOGOS_STAGE_API_KEY")

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        any(name not in os.environ for name in _VARIABLES),
        reason="the LOGOS_STAGE_* model variables are not set",
    ),
]


def _models() -> dict:
    config = {
        "provider": os.environ.get("LOGOS_STAGE_PROVIDER", "openai_compatible"),
        "base_url": os.environ["LOGOS_STAGE_BASE_URL"],
        "model": os.environ["LOGOS_STAGE_MODEL"],
        "api_key": os.environ["LOGOS_STAGE_API_KEY"],
    }
    return {"stage": config, "review": config}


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
