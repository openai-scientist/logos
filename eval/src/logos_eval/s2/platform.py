"""The platform arms of S2, through its public API as S1 does.

``question_checks`` is the control arm: the same data intake, checks and question Workspace as
``logos``, with no agent turn. A simulated researcher types the workbook's row in, as a person who
read only the workbook would: the purpose, the question in the topic's words, the stops a person
answers. What ``logos`` scores above it is the agent's. No model is called: no prices are needed.

The researcher knows no column: the workbook names none, and the S1 key is not read, so nothing
of the answer key reaches a system.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from logos_eval.s1 import tables
from logos_eval.s1.api import COOKIE, Platform
from logos_eval.s1.key import CACHE as S1_CACHE
from logos_eval.s1.key import BenchError, dataset_paths
from logos_eval.s1.key import load_answers as s1_answers
from logos_eval.s1.meter import Meter

#: dataset -> the one table a project of it uses (the first file the S1 key lists that holds it)
TABLE = {
    "bcw": "wdbc.data",
    "wine": "wine.data",
    "bank": "bank-additional-full.csv",
    "concrete": "Concrete_Data.xls",
    "california": "cal_housing_py3.pkz",
    "imblearn": "x1data.npz",
}
#: what the simulated researcher says, word for word; hashed into each result
SCRIPT = {
    "purpose_a": "The compared method does better on {metrics}: use it in the study's pipeline.",
    "purpose_b": "It does no better than the baseline: keep the baseline.",
    "sensitive": "no",
    "domain": "{dataset} (named by the workbook)",
    "choose": "the workbook's topic",
}


def connection() -> dict[str, str]:
    url, token = os.environ.get("BENCH_PLATFORM_URL"), os.environ.get("BENCH_PLATFORM_TOKEN")
    if not url or not token:
        raise BenchError("set BENCH_PLATFORM_URL and BENCH_PLATFORM_TOKEN")
    return {"url": url.rstrip("/"), "token": token}


def table_path(dataset: str, raw: Path = S1_CACHE / "raw") -> tuple[str, Path]:
    spec = s1_answers()[0]["datasets"][dataset]
    for name, path in dataset_paths(spec, raw).items():
        if tables.basename(name) == TABLE[dataset]:
            return tables.basename(name), path
    raise BenchError(f"{dataset}: no file {TABLE[dataset]} in the S1 key")


async def _question_run(platform: Platform, case: dict[str, Any]) -> dict[str, Any]:
    await platform.sign_in()
    name = f"bench s2 {case['project']} {uuid.uuid4().hex[:8]}"
    project = (await platform.post("/projects", json={"name": name}))["id"]
    file, path = table_path(case["dataset"])
    version = await platform.intake(project, file, path)
    base = f"/projects/{project}/workspaces"
    data = await platform.post(base, json={"kind": "data", "name": file})
    data_ws = f"{base}/{data['id']}"
    await platform.post(f"{data_ws}/data/open", json={"version_id": version, "purpose": "explore"})
    await platform.checks(data_ws, version)
    made = await platform.post(base, json={"kind": "question", "name": "Câu hỏi"})
    q = f"{base}/{made['id']}/question"

    def decide(stop: str, choice: str, subject: str = "study") -> Any:
        body = {"stop": stop, "subject": subject, "choice": choice}
        return platform.post(f"{q}/decisions", json=body)

    await platform.post(f"{q}/purpose", json={
        "use": case["topic"],
        "if_a": SCRIPT["purpose_a"].format(metrics=case["metrics"]),
        "if_b": SCRIPT["purpose_b"],
    })  # fmt: skip
    await decide("sensitive", SCRIPT["sensitive"])
    await decide("domain", SCRIPT["domain"].format(dataset=case["dataset"]))
    question = await platform.post(f"{q}/questions", json={
        "text": case["topic"], "kind": "other", "family": "other",
        "why_it_matters": case["design"], "done_when": case["metrics"],
    })  # fmt: skip
    await platform.post(f"{q}/questions/{question['id']}/choose",
                        json={"reason": SCRIPT["choose"]})  # fmt: skip
    return (await platform.post(f"{q}/handoff"))["document"]


def question_checks(case: dict[str, Any]) -> dict[str, Any]:
    """The handoff of the platform with no agent, from the workbook's row typed in by a person."""
    found = connection()
    parts = urlsplit(found["url"])
    origin = os.environ.get("BENCH_PLATFORM_ORIGIN") or f"{parts.scheme}://{parts.netloc}"

    async def go() -> dict[str, Any]:
        async with httpx.AsyncClient(
            base_url=found["url"], cookies={COOKIE: found["token"]},
            headers={"Origin": origin}, timeout=600,
        ) as client:  # fmt: skip
            return await _question_run(Platform(client, Meter()), {**case})

    return asyncio.run(go())
