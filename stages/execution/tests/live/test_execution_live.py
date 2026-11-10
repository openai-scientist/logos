"""The execution engine with a real model on the Stack Overflow developer surveys: the committed
dataset snapshot, analysis plan and lock (``eval/fixtures/so2025``), the two survey files as
Platform files, a real model as the Engineer, and the researcher present and approving every
question. Opt in with ``LOGOS_STAGE_*`` (suffixes BASE_URL, MODEL and API_KEY; PROVIDER is
optional) and with ``LOGOS_SO2025_CSV`` and ``LOGOS_SO2026_CSV``, the paths of the two files.
``LOGOS_REVIEW_*``, when set, is sent as the review model. Keys go into the run request only.
``LOGOS_LIVE_OUT``, when set, is a folder that receives the published files and the run's records
(aggregates only, no data row)."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import random
import time
from functools import cache
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from logos_contract import ModelRole
from logos_contract.artifacts.evidence import EvidenceRecords
from logos_contract.handoff import EvidenceBundle
from logos_engine import UsageMeter, model_client
from logos_engine.testing import EngineHarness

from logos_execution import names
from logos_execution.engine import build_spec
from logos_execution.tools import exploration

_MODEL_VARIABLES = [f"LOGOS_STAGE_{s}" for s in ("BASE_URL", "MODEL", "API_KEY")]
_needs_csv = pytest.mark.skipif(
    "LOGOS_SO2025_CSV" not in os.environ, reason="LOGOS_SO2025_CSV is not set"
)
_needs_model = pytest.mark.skipif(
    any(
        name not in os.environ
        for name in [*_MODEL_VARIABLES, "LOGOS_SO2025_CSV", "LOGOS_SO2026_CSV"]
    ),
    reason="the LOGOS_STAGE_* model variables or the two survey files are not set",
)

FIXTURES = Path(__file__).resolve().parents[4] / "eval" / "fixtures" / "so2025"
TIMEOUT = 1500
# Rows sampled for the leak scan, and the shortest sampled line that counts as a row.
SAMPLED_ROWS = 3000
MIN_ROW_LENGTH = 40
# A text held by fewer rows than this and at least this long is a rare cell.
RARE_BELOW = 5
RARE_LENGTH = 12

#: The planted effect: job satisfaction two points higher (at most 10) for remote workers aged 25
#: to 34, seen only by the exploration tools. The confirmatory programs and the replicator read the
#: file as it is, so the lock, the rehearsal and the envelope are those of the real file.
PLANT = {"modifier": "Age", "level": "25-34 years old", "exposure": ("RemoteWork", "Remote")}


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


def _dump(path: Path, body: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(body, str):
        path.write_text(body, encoding="utf-8")
    else:
        path.write_text(json.dumps(body, indent=2, ensure_ascii=False, default=str), "utf-8")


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


def _timeline(h: EngineHarness, width: int) -> list[list[str]]:
    return [
        [e.occurred_at.isoformat(timespec="seconds"), e.type, (e.summary or "")[:width]]
        for e in h.platform.events
    ]


async def _run(tmp_path: Path, name: str = "present") -> dict[str, Any]:
    def load(file: str) -> bytes:
        return (FIXTURES / file).read_bytes()

    out = Path(os.environ["LOGOS_LIVE_OUT"]) / name if "LOGOS_LIVE_OUT" in os.environ else None
    started = time.monotonic()
    async with EngineHarness(build_spec(), tmp_path / "runs", client_factory=_real_client) as h:
        add = h.platform.add_input
        refs = [
            add(names.SNAPSHOT, load("dataset_snapshot.json"), "in-snapshot"),
            add(names.PLAN, load("analysis_plan.json"), "in-plan"),
            add(names.LOCK, load("lock.json"), "in-lock"),
            add(names.DATASET_FILE, Path(os.environ["LOGOS_SO2025_CSV"]).read_bytes(), "in-2025"),
            add(names.DATASET_FILE, Path(os.environ["LOGOS_SO2026_CSV"]).read_bytes(), "in-2026"),
        ]
        run_id = await h.create(
            "light",
            models=_models(),
            inputs={"params": {}, "artifacts": refs},
            permission_policy={"presets": {"execution": "autopilot"}, "presence": "present"},
        )
        try:
            state, asked = await _drive(h, run_id)
        except TimeoutError:
            if out:
                _dump(
                    out / "summary.json",
                    {
                        "phase": "timeout",
                        "minutes": round((time.monotonic() - started) / 60, 1),
                        "state": await h.state(run_id),
                        "timeline": _timeline(h, 160),
                    },
                )
            raise
        files = {m.filename: (m, c) for m, c in h.platform.artifacts.values()}
        items = {
            e.payload["key"]: [e.payload["state"], e.payload.get("reason")]
            for e in h.platform.of_type("execution.item")
        }
        actions = [
            [e.payload.get("action"), e.payload.get("outcome"), e.payload.get("reason")]
            for e in h.platform.of_type("execution.action")
        ]
        summary: dict[str, Any] = {
            "phase": state["phase"],
            "failure": state.get("failure"),
            "minutes": round((time.monotonic() - started) / 60, 1),
            "asked": [g.get("title") or g.get("question") or g.get("gate_id") for g in asked],
            "items": items,
            "actions": actions,
            "envelope": {
                k: {"kind": v.kind, "sha": v.result_sha256[:12]}
                for k, v in h.platform.envelope.items()
            },
            "receipts": dict(h.platform.receipts),
            "unseals": len(h.platform.unseal_log),
            "timeline": _timeline(h, 90),
            "files": sorted(files),
        }
        published = {fname: content.decode("utf-8") for fname, (_, content) in files.items()}
        for fname, (meta, _) in files.items():
            if meta.primary:
                summary["primary"] = {"name": fname, "gaps": meta.metadata.get("gaps")}
        if "evidence_bundle.json" in files:
            bundle = EvidenceBundle.model_validate_json(files["evidence_bundle.json"][1])
            summary["verdicts"] = [
                {k: v.get(k) for k in ("hypothesis_id", "experiment_id", "verdict", "gate")}
                for v in bundle.verdicts
            ]
            summary["grade"] = bundle.grade
            summary["ledger"] = [
                {k: e.get(k) for k in ("procedure", "arguments", "signal", "noise_bar", "surprise")}
                for e in bundle.tried_ledger
            ]
            summary["candidates"] = [
                [c.claim_key, c.confirmation_tier.value] for c in bundle.candidates
            ]
            summary["replicator_all_equal"] = bundle.replicator_report.get("all_equal")
            summary["next_step"] = bundle.next_step
        if "records.json" in files:
            records = EvidenceRecords.model_validate_json(files["records.json"][1])
            summary["records"] = len(records.records)
        # What was published or recorded: the files and the run's own summary.
        left = "\n".join([*published.values(), json.dumps(summary, default=str)])
        summary["leaks"] = _leaks(left, os.environ["LOGOS_SO2025_CSV"])
        if out:
            for fname, text in published.items():
                _dump(out / fname, json.loads(text) if fname.endswith(".json") else text)
            _dump(out / "summary.json", summary)
        return summary


def _planted(found):
    """The held table with the planted effect added to the outcome of the planted subgroup."""
    frame = found.primary.copy()
    exposure, arm = PLANT["exposure"]
    inside = (frame[exposure] == arm) & (frame[PLANT["modifier"]] == PLANT["level"])
    score = pd.to_numeric(frame["JobSat"], errors="coerce")
    raised = (score + 2).clip(upper=10)
    target = inside & score.notna()
    if pd.api.types.is_numeric_dtype(frame["JobSat"]):
        frame.loc[target, "JobSat"] = raised[target]
    else:
        frame.loc[target, "JobSat"] = raised[target].astype(int).astype(str)
    return dataclasses.replace(found, primary=frame)


@pytest.mark.live
@_needs_model
async def test_a_present_researcher_run_unseals_once_and_replicates_without_a_row_leaking(tmp_path):
    summary = await _run(tmp_path)
    assert summary["phase"] == "published", summary
    assert summary["unseals"] == 1, summary
    assert summary["replicator_all_equal"] is True, summary
    assert summary["leaks"]["rows"] == 0, summary["leaks"]


@pytest.mark.live
@_needs_model
async def test_a_run_over_a_planted_subgroup_effect_still_replicates(tmp_path, monkeypatch):
    real = exploration.held
    monkeypatch.setattr(exploration, "held", lambda ctx, ws: _planted(real(ctx, ws)))
    summary = await _run(tmp_path, "planted")
    ledger = summary.get("ledger") or []
    summary["planted"] = PLANT
    summary["planted_scanned"] = any(
        PLANT["modifier"] in (e.get("arguments") or {}).get("modifiers", []) for e in ledger
    )
    if "LOGOS_LIVE_OUT" in os.environ:
        _dump(Path(os.environ["LOGOS_LIVE_OUT"]) / "planted" / "summary.json", summary)
    assert summary["phase"] == "published", summary
    assert summary["replicator_all_equal"] is True, summary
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
