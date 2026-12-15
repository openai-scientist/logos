"""Opt-in, bounded configured-explorer probe using only the isolated management harness."""

import asyncio
import json
import os
import time
from urllib.parse import urlparse

import pytest

from management.configuration.agent_models import seed_profiles
from tests.data_eval.test_controlled import HERE, OUT
from tests.integration.workspace.helpers import study
from tests.integration.workspace.test_project_explore import _ask, _session, _upload

# Fixed probes and bounds; every invocation makes at most three Explorer requests.
PROBES = [
    ("mean", "What is the mean value_usd?", 25),
    ("profit", "What is the average profit?", None),
    ("vi_mean", "Trung bình value_usd là bao nhiêu?", 25),
]


@pytest.mark.skipif(os.environ.get("DATA_EVAL_OPT_IN") != "1", reason="explicit opt-in required")
async def test_configured_explorer_isolated(harness):
    endpoint = os.environ.get("DATA_EVAL_EXPLORER_URL", "")
    parsed = urlparse(endpoint)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
        or not parsed.port
        or parsed.path not in ("", "/")
        or parsed.username
        or parsed.query
        or parsed.fragment
    ):
        pytest.fail("Set DATA_EVAL_EXPLORER_URL to an explicit local HTTP host and port")
    if not all(
        os.environ.get(key)
        for key in ("LOGOS_AGENT_BASE_URL", "LOGOS_AGENT_API_KEY", "LOGOS_AGENT_MODEL")
    ):
        pytest.fail(
            "Configure LOGOS_AGENT_BASE_URL, LOGOS_AGENT_API_KEY and LOGOS_AGENT_MODEL explicitly"
        )
    # the environment of a first start fills the Platform's model profiles
    await seed_profiles(harness.factory, harness.app.state.secret_box)
    harness.app.state.settings.explorer_url = endpoint.rstrip("/")
    harness.app.state.settings.explorer_timeout_seconds = 60
    results = []
    async with harness.client() as client:
        s = await study(harness, client)
        object.__setattr__(
            harness.app.state.settings, "explore_data_project_ids", str(s.project["id"])
        )
        version = await _upload(
            client, s, "Sales A", (HERE / "fixtures" / "sales_a.csv").read_bytes()
        )
        for name, question, gold in PROBES:
            session = await _session(client, s, [version])
            started = time.monotonic()
            try:
                response = await asyncio.wait_for(_ask(client, s, session, question), timeout=65)
                item = response.json().get("data", {})
                results.append(
                    {
                        "id": name,
                        "gold": gold,
                        "http": response.status_code,
                        "status": item.get("status"),
                        "numeric_values": [
                            v
                            for row in (item.get("rows") or [])
                            for v in row.values()
                            if isinstance(v, (int, float)) and not isinstance(v, bool)
                        ],
                        "verification": item.get("verification"),
                        "seconds": round(time.monotonic() - started, 3),
                    }
                )
            except TimeoutError:
                results.append(
                    {
                        "id": name,
                        "gold": gold,
                        "status": "timeout",
                        "seconds": round(time.monotonic() - started, 3),
                    }
                )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "configured_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    assert len(results) == len(PROBES)
