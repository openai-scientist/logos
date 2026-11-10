"""The paper engine end to end on the harness: the five hand-off objects in, a scripted Scribe and
scripted reviewers, the paper pack and its formats out."""

from __future__ import annotations

import asyncio
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from logos_contract.handoff import PaperPack
from logos_engine.agent import Reply, ToolCall, Usage
from logos_engine.testing import EngineHarness
from logos_engine.testing.harness import keys

from logos_paper import names, pack
from logos_paper.engine import build_spec
from logos_paper.items import PARTS
from tests.support.manuscript import TEXTS
from tests.support.study import FILES, resolve
from tests.support.study import load as load_study

POLICY = {"presets": {"paper": "autopilot"}, "presence": "present"}
#: What a reviewer says about the conclusion in the first round: a quote of its text.
OVERSTATED = {
    "category": "overclaim",
    "severity": "blocking",
    "anchor": "conclusion",
    "evidence": "Pay and AI tool use gave inconclusive or equivalent results.",
    "failure_scenario": "a reader cannot tell which of the two results was equivalent",
    "fix": "name the equivalent result",
}
REVISED = TEXTS["conclusion"].replace(
    "Pay and AI tool use gave inconclusive or equivalent results.",
    "{{claim:H2}}Pay gave an inconclusive result, and {{claim:H3}}AI tool use showed no "
    "difference larger than the margin.",
)


class Script:
    """Every model of the run. The Scribe writes each part of the careful manuscript in one
    turn; the first reviewer finds one blocking problem in its first round; the revise agent
    rewrites it."""

    max_tokens = 1

    def __init__(self, findings: list[dict[str, Any]] | None = None) -> None:
        self._ids = 0
        self.findings = [OVERSTATED] if findings is None else findings
        self.calls: Counter[str] = Counter()
        self.images = 0

    def _reply(self, *calls: tuple[str, dict[str, Any]]) -> Reply:
        built = []
        for name, args in calls:
            self._ids += 1
            built.append(ToolCall(f"call-{self._ids}", name, json.dumps(args)))
        return Reply(tool_calls=tuple(built), usage=Usage(10, 5))

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        system = messages[0]["content"]
        task = messages[1]["content"]
        turns = sum(1 for m in messages if m["role"] == "assistant")
        if isinstance(task, list):  # a figure with its image
            self.images += any(part.get("type") == "image_url" for part in task)
            self.calls["vision"] += 1
            return Reply(content='{"defects": []}', usage=Usage(10, 5))
        if "an independent reviewer of a scientific manuscript" in system:
            self.calls["review"] += 1
            skeptic = system.startswith("You are the Skeptic")
            self.calls["skeptic"] += skeptic
            found = self.findings if skeptic and self.calls["skeptic"] == 1 else []
            return Reply(content=json.dumps({"findings": found}), usage=Usage(10, 5))
        if task.startswith("Revise these sections"):
            self.calls["revise"] += 1
            if turns == 0:
                return self._reply(("write_section", {"section": "conclusion", "text": REVISED}))
            return self._reply(("finish", {"note": "revised"}))
        item = re.match(r"Repair contract item (\w+)\.", task)
        self.calls[f"repair:{item[1] if item else '?'}"] += 1
        part = PARTS.get(item[1]) if item else None
        if part and turns == 0:
            return self._reply(
                ("section_brief", {"section": part[0]}),
                *[("write_section", {"section": sid, "text": TEXTS[sid]}) for sid in part],
            )
        return self._reply(("finish", {"note": "done"}))


@pytest.fixture(autouse=True)
def _fake_pdf(monkeypatch):
    """A PDF compiler that always succeeds: tectonic is tested in the format tests."""
    monkeypatch.setattr(pack, "compile_pdf", lambda tex, files: (b"%PDF-1.5 paper", ""))
    monkeypatch.setattr(pack, "_cache", {})


def _inputs(h: EngineHarness, study_raw: dict[str, bytes]) -> dict[str, Any]:
    refs = [
        h.platform.add_input(schema, study_raw[key], f"in-{key}")
        for key, (_, _, schema) in FILES.items()
    ]
    return {"params": {}, "artifacts": refs}


async def _run(
    tmp_path: Path, script: Script, policy: dict[str, Any] = POLICY, **create: Any
) -> tuple[EngineHarness, dict]:
    study = load_study()
    raw = {key: study.raw(key) for key in FILES}
    h = EngineHarness(
        build_spec(resolve),
        tmp_path / "runs",
        client_factory=lambda role, _config, _usage, _settings: script,
    )
    await h.start()
    run = await h.create("light", inputs=_inputs(h, raw), permission_policy=policy, **create)
    for _ in range(1500):
        state = await h.state(run)
        if state["phase"] in ("published", "failed", "cancelled"):
            break
        await asyncio.sleep(0.02)
    else:
        pytest.fail("the run did not end")
    if state["phase"] == "published":
        await h.wait_delivered(run)
    return h, state


def _uploaded(h: EngineHarness) -> dict[str, tuple[Any, bytes]]:
    return {m.filename: (m, c) for m, c in h.platform.artifacts.values()}


async def test_a_run_writes_reviews_revises_and_publishes_the_paper_pack(tmp_path):
    script = Script()
    h, state = await _run(tmp_path, script)
    async with h:
        assert state["phase"] == "published", state
        files = _uploaded(h)
        assert set(files) == {
            names.PACK_FILE,
            names.MARKDOWN_FILE,
            names.PDF_FILE,
            names.SOURCES_FILE,
            names.FACTS_FILE,
            "review_findings.json",
            "reviewed.json",
        }
        meta, body = files[names.PACK_FILE]
        assert meta.primary and meta.schema_id == names.PACK
        # without a vision model the visual check is a gap, never a pass
        assert meta.metadata["gaps"] == [
            "figures_tables: the visual check of the figures did not run: no vision model was "
            "given with the run"
        ]
        paper = PaperPack.model_validate(json.loads(body))
        assert set(paper.pinned) == {
            "evidence-bundle",
            "analysis-plan",
            "analysis-lock",
            "dataset-snapshot",
            "literature-base",
        }
        assert paper.reporting_checklist["counts"].get("missing", 0) == 0

        markdown = files[names.MARKDOWN_FILE][1].decode()
        # the reviewer's blocking finding was repaired by the revise agent
        assert script.calls["revise"] == 2 and script.calls["review"] >= 4
        assert "AI tool use showed no difference larger than the margin" in markdown
        assert "inconclusive or equivalent results" not in markdown
        # every token is rendered; the numbers are the records'
        assert "{{" not in markdown and "[not written yet" not in markdown
        assert "0.268" in markdown and "49,191" in markdown
        assert markdown.count("data:image/png;base64,") >= 3

        facts = json.loads(files[names.FACTS_FILE][1])
        printed = {f["id"] for f in facts if f["printed"]}
        assert {"H1.estimate", "H1.interval", "data.rows"} <= printed
        archive = zipfile.ZipFile(io.BytesIO(files[names.SOURCES_FILE][1]))
        assert {"paper.tex", "refs.bib", "paper.md", "facts.json", "checklist.json"} <= set(
            archive.namelist()
        )
        assert files[names.PDF_FILE][1].startswith(b"%PDF")
        assert script.calls["vision"] == 0


async def test_with_a_vision_model_every_figure_is_looked_at_and_the_pack_has_no_gap(tmp_path):
    script = Script(findings=[])
    vision = {"provider": "openai_compatible", "model": "m-vision", "api_key": "k"}
    models = {**keys()["models"], "vision": vision}
    h, state = await _run(tmp_path, script, models=models)
    async with h:
        assert state["phase"] == "published", state
        meta, _ = _uploaded(h)[names.PACK_FILE]
        assert meta.metadata["gaps"] == []
        figures = len(json.loads(_uploaded(h)[names.PACK_FILE][1])["figures"])
        assert script.calls["vision"] == figures and script.images == figures


async def test_a_revision_goes_through_the_permission_policy_like_a_first_draft(tmp_path):
    script = Script()
    policy = {"presets": {"paper": "milestones"}, "presence": "present"}
    h, state = await _run(tmp_path, script, policy)
    async with h:
        assert state["phase"] == "published", state
        assert script.calls["revise"] == 2
        # the review step's record holds every action of the run, the revision included
        records = sorted(
            (tmp_path / "runs").rglob("decisions.json"),
            key=lambda p: len(json.loads(p.read_text(encoding="utf-8"))),
        )
        entries = json.loads(records[-1].read_text(encoding="utf-8"))
        writes = [e for e in entries if e["action"] == "paper.write_section"]
        # every section once by the Scribe, and the conclusion once more by the revise agent
        assert len(writes) == len(TEXTS) + 1
        assert {(e["level"], e["outcome"]) for e in writes} == {("do_then_review", "done")}
        inbox = json.loads((records[-1].parent / "inbox.json").read_text(encoding="utf-8"))
        batches = [i for i in inbox if i["kind"] == "review_batch"]
        assert len(batches) == len(writes)


async def test_inputs_that_are_not_one_study_fail_the_run_with_the_reason(tmp_path):
    study = load_study()
    raw = {key: study.raw(key) for key in FILES}
    plan = json.loads(raw["plan"])
    plan["robustness"] = {**plan["robustness"], "edited": True}
    raw["plan"] = json.dumps(plan).encode()
    script = Script()
    h = EngineHarness(
        build_spec(resolve),
        tmp_path / "runs",
        client_factory=lambda role, _config, _usage, _settings: script,
    )
    async with h:
        run = await h.create("light", inputs=_inputs(h, raw), permission_policy=POLICY)
        await h.wait_phase(run, "failed")
        state = await h.state(run)
        assert "another version of the plan" in json.dumps(state)
        assert sum(script.calls.values()) == 0  # no model was called
