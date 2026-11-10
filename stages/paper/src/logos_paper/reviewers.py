"""The independent review of the paper and the repair of what it finds.

Four reviewers read the finished manuscript: the Reporting Editor (STROBE and RECORD), the
Skeptic (claims stronger than their verdicts), Reviewer 2 (errors of fact, logic and citation)
and the Figure Reviewer (the drawn numbers by code, the look of each figure by a vision model).
Code verifies a finding: its anchor must exist and its evidence must quote the text there. A
confirmed blocking finding on a Scribe section is repaired by the Scribe through the same checks
as any text; one on a figure redraws it in a wider layout; one on a section code wrote is kept
for the paper team, because no model may change code-written text."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import re
from typing import Any, Literal

from logos_contract import ModelRole
from logos_contract.base import Severity
from logos_engine import Finish, run_agent, run_call
from logos_engine.agent import AgentLimits, json_object
from logos_engine.context import RunContext
from logos_engine.harness import (
    HarnessFinding,
    Reviewer,
    Verification,
    Workspace,
    current_tools,
    current_workspace,
)
from pydantic import BaseModel, Field

from logos_paper.document import Document, plain
from logos_paper.figures import draw_figures
from logos_paper.pack import refresh_formats
from logos_paper.prompt import SYSTEM_PROMPT
from logos_paper.sections import BY_ID
from logos_paper.workspace import document_of, inputs_of, limits_of, manuscript_of, put

_REVIEW_TOKENS = 60_000
_FIX_TURNS = 24
_FIGURE = "figures."
_SEVERITIES = "blocking (the paper would mislead or be rejected), major, minor"


class Found(BaseModel):
    category: str
    severity: Literal["blocking", "major", "minor"]
    anchor: str = Field(description="The section id the finding is about, such as 'abstract'.")
    evidence: str = Field(description="An exact quote of the text the finding is about.")
    failure_scenario: str = Field(description="What a reader would wrongly believe or do.")
    fix: str


class Findings(BaseModel):
    findings: list[Found] = Field(default_factory=list)


def body_text(document: Document) -> dict[str, str]:
    """The text of the main body by anchor, as a reader sees it (tokens rendered); the
    supplement and the declarations are left out."""
    found: dict[str, list[str]] = {}
    tables = {t.id: t for t in document.tables}
    for block in document.blocks:
        if block.anchor.startswith(("supplement", "declarations", "reproducibility")):
            continue
        if block.kind in ("paragraph", "heading"):
            found.setdefault(block.anchor, []).append(plain(document, block.text))
        elif block.kind == "list":
            found.setdefault(block.anchor, []).extend(
                "- " + plain(document, item) for item in block.items
            )
        elif block.kind == "table" and block.ref in tables:
            table = tables[block.ref]
            rows = [" | ".join(table.columns)]
            rows += [" | ".join(plain(document, c) for c in row) for row in table.rows]
            found.setdefault(block.anchor, []).append("\n".join(rows))
    return {anchor: "\n".join(parts) for anchor, parts in found.items()}


def _paper(document: Document) -> str:
    sections = body_text(document)
    return f"TITLE: {plain(document, document.title)}\n\n" + "\n\n".join(
        f"[{anchor}]\n{text}" for anchor, text in sections.items()
    )


def _normal(text: str) -> str:
    return " ".join(re.sub(r"[“”\"'`]", "", text).lower().split())


def verify(ws: Workspace, finding: HarnessFinding) -> Verification:
    """Confirmed when the anchor exists and the evidence quotes its text; plausible when only the
    anchor exists; rejected otherwise."""
    field = finding.anchor.partition(".")[2]
    if field.startswith(_FIGURE):
        slots = {f["slot_id"] for f in ws.get("figures") or []}
        return Verification.confirmed if field[len(_FIGURE) :] in slots else Verification.rejected
    document, _ = document_of(ws)
    sections = body_text(document)
    if field == "title":
        text = plain(document, document.title)
    elif field in sections:
        text = sections[field]
    else:
        return Verification.rejected
    quote = _normal(finding.evidence).strip(". ")
    if quote and quote in _normal(text):
        return Verification.confirmed
    return Verification.plausible


def _why(result: Any) -> str:
    """Why a model call gave no answer, in one line."""
    error = getattr(result, "error", None)
    return f"{type(error).__name__}: {str(error)[:200]}" if error else "no readable answer"


def _persona(name: str, taxonomy: set[str], duty: str) -> Reviewer:
    system = (
        f"You are {name}, an independent reviewer of a scientific manuscript about an "
        "observational analysis of survey data. Code computed every number, verdict, figure, "
        "table and the methods text from a locked analysis plan; you judge the manuscript as a "
        f"reader. {duty}\n"
        "Report a finding only when you can quote the exact words it is about. Anchor it at the "
        "section id in square brackets above the text (such as 'abstract' or "
        "'discussion.limitations'), or 'title'. Categories: "
        + ", ".join(sorted(taxonomy))
        + f". Severity: {_SEVERITIES}. Do not report style preferences. An empty list is a good "
        'answer for a sound paper. Reply with JSON: {"findings": [{"category", "severity", '
        '"anchor", "evidence", "failure_scenario", "fix"}]}.'
    )

    async def review(ctx: RunContext, _: Any) -> list[HarnessFinding]:
        ws = current_workspace()
        document, rows = document_of(ws)
        checklist = "\n".join(
            f"{r.id}: {r.status} {r.anchor or r.reason}" for r in rows if r.standard
        )
        task = f"{_paper(document)}\n\nREPORTING CHECKLIST\n{checklist}"
        result = await run_call(
            ctx,
            f"review-{name.lower().replace(' ', '-')}",
            role="review",
            system=system,
            task=task,
            finish=Finish(Findings, lambda *_: [], from_text=json_object),
            max_tokens=_REVIEW_TOKENS,
        )
        if result.output is None:
            # a reviewer that gave no answer did not review: recorded, never a clean review
            failed = dict(ws.get("reviewers_failed") or {})
            failed[name] = _why(result)
            put(ws, "reviewers_failed", failed)
            return []
        return [
            HarnessFinding(
                category=f.category,
                severity=Severity(f.severity),
                anchor=f"manuscript.{f.anchor.strip('[] ').removeprefix('manuscript.')}",
                evidence=f.evidence,
                failure_scenario=f.failure_scenario,
                fix=f.fix,
            )
            for f in result.output.findings
        ]

    async def check(ctx: RunContext, finding: HarnessFinding) -> Verification:
        return verify(current_workspace(), finding)

    return Reviewer(name, frozenset(taxonomy), review, check)


REPORTING_EDITOR = _persona(
    "the Reporting Editor",
    {"reporting"},
    "Check that the manuscript reports what STROBE (cross-sectional) and RECORD ask: a title "
    "and abstract that name the design and data source, objectives and hypotheses, a discussion "
    "of key results, limitations with their direction, interpretation and generalisability. The "
    "checklist below says where code found each item; judge whether the text there really "
    "reports it.",
)
SKEPTIC = _persona(
    "the Skeptic",
    {"overclaim", "causal_language", "generalisation"},
    "Look for claims stronger than the verdicts and grades in the results: an effect called "
    "real, important or confirmed when its verdict is trivial, inconclusive or exploratory; "
    "causal language on observational data; results generalised beyond a self-selected sample; "
    "a negative control association or a failed validation passed over.",
)
REVIEWER_2 = _persona(
    "Reviewer 2",
    {"inconsistency", "citation", "logic", "omission"},
    "Look for major errors: a statement that contradicts a table, a figure caption or another "
    "section; a comparison with earlier studies the cited work does not support; a conclusion "
    "that does not follow; an important result or limitation the discussion leaves out.",
)


class _Vision:
    """The vision client with the figure attached to the task: the log keeps the task text,
    which names the image by its hash, never the image."""

    def __init__(self, client: Any, png: bytes) -> None:
        self._client, self._png = client, png

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    def complete(self, messages: list[dict], tools: list[dict], **kwargs: Any) -> Any:
        image = "data:image/png;base64," + base64.b64encode(self._png).decode()
        sent = []
        for message in messages:
            if message.get("role") == "user" and isinstance(message.get("content"), str):
                message = {
                    **message,
                    "content": [
                        {"type": "text", "text": message["content"]},
                        {"type": "image_url", "image_url": {"url": image}},
                    ],
                }
            sent.append(message)
        if "record" in kwargs or _takes(self._client, "record"):
            kwargs["record"] = False
        return self._client.complete(sent, tools, **kwargs)


def _takes(client: Any, keyword: str) -> bool:
    try:
        return keyword in inspect.signature(client.complete).parameters
    except (TypeError, ValueError):
        return False


class Defect(BaseModel):
    problem: str
    severity: Literal["blocking", "major", "minor"]
    fix: str


class Defects(BaseModel):
    defects: list[Defect] = Field(default_factory=list)


_VISION_SYSTEM = (
    "You check the look of one figure of a scientific paper. Report only defects a reader can "
    "see: text that overlaps or is cut off, labels too small to read, a legend that hides data, "
    "an axis without a label, a scale that misleads. Do not judge the science or the numbers. "
    f"Severity: {_SEVERITIES}. Reply with JSON: "
    '{"defects": [{"problem", "severity", "fix"}]}; an empty list when the figure is clean.'
)


async def _review_figures(ctx: RunContext, _: Any) -> list[HarnessFinding]:
    ws = current_workspace()
    found = [
        HarnessFinding(
            category="figure_data",
            severity=Severity.blocking,
            anchor=f"manuscript.figures.{slot}",
            evidence=problem,
            failure_scenario="a figure shows a number its record does not hold",
            fix="redraw the figure from its records",
        )
        for slot, problems in sorted((ws.get("figure_problems") or {}).items())
        for problem in problems
    ]
    models = ctx.request.models
    if models.vision is None or not limits_of(ws).vision_review:
        reason = (
            "the visual review is off in the settings"
            if not limits_of(ws).vision_review
            else "no vision model was given with the run"
        )
        # an admin who turned the review off chose it: recorded, not a gap
        off = not limits_of(ws).vision_review
        put(ws, "figure_review", {"ran": False, "off": off, "reason": reason})
        return found
    inputs = inputs_of(ws)
    drawn = draw_figures(inputs.bundle, inputs.plan, dict(ws.get("figure_variants") or {}))
    client = ctx.llm(ModelRole.vision)
    checked = {}
    for figure in drawn.figures:
        png = drawn.files[figure.files.png]
        sha = hashlib.sha256(png).hexdigest()
        result = await run_call(
            ctx,
            f"review-figure-{figure.slot_id}",
            role=ModelRole.vision.value,
            system=_VISION_SYSTEM,
            task=f"Figure {figure.slot_id} (image sha256 {sha}). Caption: "
            + plain(document_of(ws)[0], figure.caption),
            finish=Finish(Defects, lambda *_: [], from_text=json_object),
            llm=_Vision(client, png),
            max_tokens=_REVIEW_TOKENS,
        )
        if result.output is None:
            put(
                ws,
                "figure_review",
                {"ran": False, "reason": f"the vision model gave no answer: {_why(result)}"},
            )
            return found
        defects = result.output.defects
        checked[figure.slot_id] = {"sha256": sha, "defects": [d.model_dump() for d in defects]}
        found += [
            HarnessFinding(
                category="figure_look",
                severity=Severity(d.severity),
                anchor=f"manuscript.figures.{figure.slot_id}",
                evidence=d.problem,
                failure_scenario="a reader cannot read the figure as drawn",
                fix=d.fix,
            )
            for d in defects
        ]
    put(ws, "figure_review", {"ran": True, "figures": checked})
    return found


async def _verify_figure(ctx: RunContext, finding: HarnessFinding) -> Verification:
    return verify(current_workspace(), finding)


FIGURE_REVIEWER = Reviewer(
    "the Figure Reviewer",
    frozenset({"figure_data", "figure_look"}),
    _review_figures,
    _verify_figure,
)
REVIEWERS = [REPORTING_EDITOR, SKEPTIC, REVIEWER_2, FIGURE_REVIEWER]


class Revised(BaseModel):
    note: str


def _keep_unfixable(ws: Workspace, found: list[dict[str, Any]]) -> None:
    """Add findings the fix could not change, once each: a rerun of the review after a stop
    finds them again."""
    kept = list(ws.get("unfixable") or [])
    seen = {(f["anchor"], f["evidence"]) for f in kept}
    new = [f for f in found if (f["anchor"], f["evidence"]) not in seen]
    if new:
        put(ws, "unfixable", [*kept, *new])


async def fix(ctx: RunContext, ws: Workspace, findings: list[HarnessFinding]) -> set[str]:
    """Repair the confirmed blocking findings; return the fields that changed."""
    changed: set[str] = set()
    by_section: dict[str, list[HarnessFinding]] = {}
    figures: list[str] = []
    unfixable: list[dict[str, Any]] = []
    for finding in findings:
        field = finding.anchor.partition(".")[2]
        if field.startswith(_FIGURE):
            figures.append(field[len(_FIGURE) :])
        elif field in BY_ID:
            by_section.setdefault(field, []).append(finding)
        else:
            unfixable.append(finding.model_dump(mode="json"))
    _keep_unfixable(ws, unfixable)
    if figures:
        variants = dict(ws.get("figure_variants") or {})
        for slot in dict.fromkeys(figures):
            variants[slot] = variants.get(slot, 0) + 1
        put(ws, "figure_variants", variants)
        inputs = inputs_of(ws)
        drawn = draw_figures(inputs.bundle, inputs.plan, variants)
        put(ws, "figures", [f.model_dump(mode="json") for f in drawn.figures])
        put(ws, "figure_problems", drawn.problems)
        changed.add("figures")
    if by_section:
        before = manuscript_of(ws)
        task = (
            "Revise these sections of the paper to resolve the review findings.\n\n"
            + "\n\n".join(
                f"SECTION {sid}\nCurrent text:\n{before.get(sid, '')}\nFindings:\n"
                + "\n".join(
                    f"- [{f.severity.value}] {f.evidence!r}: {f.failure_scenario}. Fix: {f.fix}"
                    for f in items
                )
                for sid, items in by_section.items()
            )
        )
        await run_agent(
            ctx,
            "revise",
            role="stage",
            system=SYSTEM_PROMPT,
            task=task + "\n\nCall section_brief first, then write_section with the whole new "
            "text of each section, then finish.",
            tools=current_tools(),
            finish=Finish(Revised, lambda *_: []),
            limits=AgentLimits(max_turns=_FIX_TURNS),
        )
        after = manuscript_of(ws)
        revised = {sid for sid in by_section if after.get(sid) != before.get(sid)}
        changed |= revised
        # the next round reviews only what changed, so a finding left as it was stays open here
        left = [
            f.model_dump(mode="json")
            for sid, items in by_section.items()
            if sid not in revised
            for f in items
        ]
        _keep_unfixable(ws, left)
    # rendering compiles the PDF: off the event loop, as a tool runs
    await asyncio.to_thread(refresh_formats, ws)
    return changed
