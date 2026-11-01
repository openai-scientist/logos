"""The experiment design engine with a real model on the Stack Overflow 2025 survey: the committed
hypothesis set and dataset snapshot (``eval/fixtures/so2025``), and the real runner answering every
table job over the local survey file. Opt in with ``LOGOS_STAGE_*`` (suffixes BASE_URL, MODEL and
API_KEY; PROVIDER is optional) and with ``LOGOS_SO2025_CSV``, the path of the 2025 file.
``LOGOS_REVIEW_*``, when set, is sent as the review model. Keys go into the run request only.
``LOGOS_LIVE_OUT``, when set, is a folder that receives the published files and the run's records
(aggregates only, no data row)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import time
from functools import cache
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest
from logos_contract import JobRequest, JobResult, ModelRole
from logos_contract import paths as wire
from logos_contract.handoff import (
    HANDOFF_SCHEMAS,
    AnalysisPlan,
    DatasetSnapshot,
    HypothesisSet,
    Lock,
)
from logos_engine import UsageMeter, model_client
from logos_engine.testing import EngineHarness
from logos_runner.datasets import DatasetList, LocalDataset
from logos_runner.worker import Worker

from logos_experiment_design.engine import build_spec
from logos_experiment_design.report.render import render_preregistration, render_sap

_MODEL_VARIABLES = [f"LOGOS_STAGE_{s}" for s in ("BASE_URL", "MODEL", "API_KEY")]
_needs_csv = pytest.mark.skipif(
    "LOGOS_SO2025_CSV" not in os.environ, reason="LOGOS_SO2025_CSV is not set"
)
_needs_model = pytest.mark.skipif(
    any(name not in os.environ for name in [*_MODEL_VARIABLES, "LOGOS_SO2025_CSV"]),
    reason="the LOGOS_STAGE_* model variables or the 2025 survey file are not set",
)

FIXTURES = Path(__file__).resolve().parents[4] / "eval" / "fixtures" / "so2025"
TIMEOUT = 5400
JOB = "11111111-2222-3333-4444-555555555555"
OUTCOMES = {"JobSat", "ConvertedCompYearly"}
# Rows sampled for the leak scan, and the shortest sampled line that counts as a row.
SAMPLED_ROWS = 3000
MIN_ROW_LENGTH = 40
# A text held by fewer rows than this and at least this long is a rare cell.
RARE_BELOW = 5
RARE_LENGTH = 12


def _model(role: str) -> dict:
    return {
        "provider": os.environ.get(f"LOGOS_{role}_PROVIDER", "openai_compatible"),
        "base_url": os.environ[f"LOGOS_{role}_BASE_URL"],
        "model": os.environ[f"LOGOS_{role}_MODEL"],
        "api_key": os.environ[f"LOGOS_{role}_API_KEY"],
    }


def _models() -> dict[str, dict]:
    models = {"stage": _model("STAGE")}
    if "LOGOS_REVIEW_MODEL" in os.environ:
        models["review"] = _model("REVIEW")
    return models


def _real_client(role: ModelRole, config, usage: UsageMeter, settings=None):
    return model_client(role, config, usage)


@cache
def _survey_rows(path: str) -> tuple[list[str], set[str]]:
    """Sampled whole lines of the file, and the rare texts of its cells. A text counts over the
    whole table, as a whole cell and as one part of a multiple-choice answer."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()[1:]
    sample = random.Random(1).sample(lines, min(SAMPLED_ROWS, len(lines)))
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    total: dict[str, int] = {}
    for column in frame.columns:
        for value, n in frame[column].value_counts().items():
            for text in {value, *value.split(";")}:
                total[text] = total.get(text, 0) + int(n)
    rare = {
        v for v, n in total.items() if n < RARE_BELOW and len(v) >= RARE_LENGTH and not v.isdigit()
    }
    return [line for line in sample if len(line) > MIN_ROW_LENGTH], rare


def _leaks(text: str, path: str) -> dict[str, int]:
    """How many sampled survey rows and how many rare cell texts appear in ``text``."""
    rows, rare = _survey_rows(path)
    return {
        "rows": sum(line in text for line in rows),
        "rare_texts": sum(value in text for value in rare),
    }


class RealRunner:
    """The runner on the researcher's machine: one Worker.run_once per job."""

    def __init__(self, path: Path, version: str, home: Path) -> None:
        self.datasets = DatasetList(home)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        self.datasets.add(version, LocalDataset(str(path), sha, "standard"))
        self.requests: list[dict] = []
        self.sent: list[str] = []
        self.seconds: list[float] = []

    def __call__(self, request: JobRequest) -> JobResult:
        box: dict[str, Any] = {}
        body = {"job_id": JOB, "request": request.model_dump(mode="json", by_alias=True)}
        self.requests.append(body["request"])

        def handle(http: httpx.Request) -> httpx.Response:
            if http.url.path == wire.RUNNER_CLAIM:
                if "claimed" in box:
                    return httpx.Response(204)
                box["claimed"] = True
                return httpx.Response(200, json=body)
            if http.url.path == wire.RUNNER_RESULT.format(job_id=JOB):
                box["result"] = http.content.decode()
                return httpx.Response(200, json={"job_id": JOB, "state": "finished"})
            return httpx.Response(404)

        client = httpx.Client(base_url="http://platform", transport=httpx.MockTransport(handle))
        started = time.monotonic()
        Worker(client, self.datasets).run_once()
        self.seconds.append(time.monotonic() - started)
        self.sent.append(box["result"])
        return JobResult.model_validate_json(box["result"])


async def _drive(h: EngineHarness, run_id: str) -> tuple[dict, list[dict]]:
    """Approve every question the engine asks until the run ends; the final state and the gates."""
    asked: list[dict] = []
    async with asyncio.timeout(TIMEOUT):
        while True:
            state = await h.state(run_id)
            if state["phase"] in ("published", "failed", "cancelled"):
                break
            if gate := state.get("open_gate"):
                asked.append(gate)
                answered = await h.answer(
                    run_id, gate["gate_id"], action="answer", option_id="approve"
                )
                assert answered.status_code == 200, answered.text
            await asyncio.sleep(2)
    if state["phase"] == "published":
        await h.wait_delivered(run_id)
    return state, asked


def _dump(path: Path, body: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(body, str):
        path.write_text(body, encoding="utf-8")
    else:
        path.write_text(json.dumps(body, indent=2, ensure_ascii=False, default=str), "utf-8")


async def _run(tmp_path: Path, presence: str) -> dict[str, Any]:
    snapshot = json.loads((FIXTURES / "dataset_snapshot.json").read_text(encoding="utf-8"))
    hypothesis_set = json.loads((FIXTURES / "hypothesis_set.json").read_text(encoding="utf-8"))
    DatasetSnapshot.model_validate(snapshot)
    HypothesisSet.model_validate(hypothesis_set)
    survey = os.environ["LOGOS_SO2025_CSV"]
    version = snapshot["sources"][0]["dataset_version_id"]
    runner = RealRunner(Path(survey), version, tmp_path / "home")
    out = Path(os.environ["LOGOS_LIVE_OUT"]) / presence if "LOGOS_LIVE_OUT" in os.environ else None
    started = time.monotonic()
    async with EngineHarness(build_spec(), tmp_path / "runs", client_factory=_real_client) as h:
        h.platform.job_handler = runner
        refs = [
            h.platform.add_input(
                HANDOFF_SCHEMAS[DatasetSnapshot], json.dumps(snapshot).encode(), "in-snapshot"
            ),
            h.platform.add_input(
                HANDOFF_SCHEMAS[HypothesisSet], json.dumps(hypothesis_set).encode(), "in-set"
            ),
        ]
        params = {
            "dataset": {
                "original_filename": "so2025.csv",
                "dataset_version_id": version,
                "storage": "local",
                "sha256": snapshot["sources"][0]["sha256"],
            }
        }
        run_id = await h.create(
            "light",
            models=_models(),
            inputs={"params": params, "artifacts": refs},
            permission_policy={
                "presets": {"experiment_design": "autopilot"},
                "presence": presence,
            },
        )
        state, asked = await _drive(h, run_id)
        files = {m.filename: (m, c) for m, c in h.platform.artifacts.values()}
        items: dict[str, Any] = {}
        for e in h.platform.of_type("experiment_design.item"):
            items[e.payload["key"]] = [e.payload["state"], e.payload.get("reason")]
        actions = [
            [e.payload.get("action"), e.payload.get("outcome"), e.payload.get("reason")]
            for e in h.platform.of_type("experiment_design.action")
        ]
        related = {
            v
            for r in runner.requests
            for c in (r.get("table") or {}).get("calls", [])
            for v in c["args"].get("related", [])
        }
        summary: dict[str, Any] = {
            "phase": state["phase"],
            "failure": state.get("failure"),
            "minutes": round((time.monotonic() - started) / 60, 1),
            "asked": [g.get("title") or g.get("question") or g.get("gate_id") for g in asked],
            "items": items,
            "actions": actions,
            "jobs": len(runner.requests),
            "job_seconds": [round(s, 1) for s in runner.seconds],
            "failed_jobs": [
                json.loads(r).get("error") for r in runner.sent if json.loads(r)["status"] != "done"
            ],
            "related_variables": sorted(related),
            "files": sorted(files),
        }
        published = {name: content.decode("utf-8") for name, (_, content) in files.items()}
        for name, (meta, _) in files.items():
            if meta.primary:
                summary["primary"] = {"name": name, "gaps": meta.metadata.get("gaps")}
        jobs = [[r, json.loads(s)] for r, s in zip(runner.requests, runner.sent, strict=True)]
        if "analysis_plan.json" in files:
            plan = AnalysisPlan.model_validate_json(files["analysis_plan.json"][1])
            again = AnalysisPlan.model_validate(json.loads(plan.model_dump_json()))
            sap = published["exp_plan.md"]
            summary["sap_rerender_identical"] = render_sap(plan) == sap == render_sap(again)
            if "preregistration.md" in published:
                summary["prereg_rerender_identical"] = (
                    render_preregistration(plan) == published["preregistration.md"]
                )
        if "lock.json" in files:
            lock = Lock.model_validate_json(files["lock.json"][1])
            summary["lock"] = lock.model_dump(exclude={"pinned"})
        # What left the machine or was published: the files and every runner request and result.
        left = "\n".join([*published.values(), json.dumps(jobs, ensure_ascii=False)])
        summary["leaks"] = _leaks(left, survey)
        if out:
            for name, text in published.items():
                _dump(out / name, json.loads(text) if name.endswith(".json") else text)
            _dump(out / "jobs.json", jobs)
            _dump(out / "summary.json", summary)
        return summary


@pytest.mark.live
@_needs_model
async def test_a_present_researcher_gets_a_locked_plan_without_a_survey_row_leaving(tmp_path):
    summary = await _run(tmp_path, "present")
    assert summary["phase"] == "published", summary
    assert not set(summary["related_variables"]) & OUTCOMES, summary["related_variables"]
    assert summary["failed_jobs"] == []
    assert summary["items"]["lock"][0] == "green", summary["items"]
    assert summary["leaks"]["rows"] == 0, summary["leaks"]
    if "LOGOS_LIVE_OUT" in os.environ:
        assert (Path(os.environ["LOGOS_LIVE_OUT"]) / "present" / "lock.json").exists()


@pytest.mark.live
@_needs_model
async def test_an_away_researcher_run_publishes_without_a_survey_row_leaving(tmp_path):
    summary = await _run(tmp_path, "away")
    assert summary["phase"] == "published", summary
    assert summary["leaks"]["rows"] == 0, summary["leaks"]


@pytest.mark.live
@_needs_csv
def test_the_row_scan_finds_a_survey_row_and_a_rare_text_where_they_are():
    path = os.environ["LOGOS_SO2025_CSV"]
    rows, rare = _survey_rows(path)
    assert rows, "the sample holds no line long enough to count as a row"
    assert _leaks("a published text without any row", path) == {"rows": 0, "rare_texts": 0}
    found = _leaks(f"before\n{rows[0]}\nafter", path)
    assert found["rows"] >= 1, found
    if rare:
        assert _leaks(f"a cell: {sorted(rare)[0]}", path)["rare_texts"] >= 1
