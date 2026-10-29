"""A generic independent reviewer of one stage object, and the fixes a stage can pair with it.

The object is flattened to ``[path] value`` lines. The model quotes the text it judges and names
its path; code confirms the finding when that path exists and the quote is in the text there. A
stage supplies the reviewer's name, taxonomy and duty, and a function that renders the object."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Literal

from logos_contract.base import Severity
from pydantic import BaseModel, Field

from ..agent import AgentLimits, Finish, json_object, run_agent, run_call
from ..context import RunContext
from .contract import Actor, Workspace
from .loop import current_tools, current_workspace
from .review import REVIEWERS_FAILED, HarnessFinding, Reviewer, Verification

#: The longest value shown in full; a longer one is cut and says so.
VALUE_CHARS = 800
_CUT = " [cut]"
#: The fewest words of a quote that can confirm a finding, unless it is a whole leaf.
MIN_QUOTE_WORDS = 3
_REVIEW_TOKENS = 60_000
_SEVERITIES = "blocking (the output would mislead a later stage or a reader), major, minor"

Render = Callable[[Workspace], Any]


def _leaf(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def flatten(value: Any) -> dict[str, str]:
    """The object as ``path -> text``: dotted paths with list indices (``hypotheses.0.statement``),
    each leaf as text, in the order of the object. An empty container is the leaf ``[]``/``{}``."""
    found: dict[str, str] = {}

    def walk(path: str, node: Any) -> None:
        if isinstance(node, BaseModel):
            node = node.model_dump(mode="json")
        if isinstance(node, Mapping) and node:
            for key, child in node.items():
                walk(f"{path}.{key}" if path else str(key), child)
        elif isinstance(node, list | tuple) and node:
            for i, child in enumerate(node):
                walk(f"{path}.{i}" if path else str(i), child)
        elif isinstance(node, Mapping):
            found[path or "value"] = "{}"
        elif isinstance(node, list | tuple):
            found[path or "value"] = "[]"
        else:
            found[path or "value"] = _leaf(node)

    walk("", value)
    return found


def _shown(lines: dict[str, str], max_chars: int) -> str:
    out: list[str] = []
    used = 0
    for n, (path, text) in enumerate(lines.items()):
        line = f"[{path}] " + (text if len(text) <= VALUE_CHARS else text[:VALUE_CHARS] + _CUT)
        if used + len(line) > max_chars:
            out.append(f"[the object continues: {len(lines) - n} more lines were cut]")
            break
        out.append(line)
        used += len(line) + 1
    return "\n".join(out)


def _normal(text: str) -> str:
    return " ".join(re.sub(r"[“”\"'`]", "", text).lower().split())


class Found(BaseModel):
    category: str
    severity: Literal["blocking", "major", "minor"]
    anchor: str = Field(description="The path in square brackets above the text it is about.")
    evidence: str = Field(description="An exact quote of the text at that path.")
    failure_scenario: str = Field(description="What a reader or a later stage would get wrong.")
    fix: str


class Findings(BaseModel):
    findings: list[Found] = Field(default_factory=list)


def _field(finding: HarnessFinding, object_name: str) -> str:
    return finding.anchor.removeprefix(object_name + ".")


def _why(result: Any) -> str:
    error = getattr(result, "error", None)
    return f"{type(error).__name__}: {str(error)[:200]}" if error else "no readable answer"


def _record_failure(ws: Workspace, name: str, why: str) -> None:
    failed = dict(ws.get(REVIEWERS_FAILED) or {})
    failed[name] = why
    ws.put(REVIEWERS_FAILED, failed, Actor.code)


def verify_in(lines: dict[str, str], path: str, evidence: str) -> Verification:
    """Confirmed when the path exists and the evidence is in the text at the path: a quote of at
    least ``MIN_QUOTE_WORDS`` words is found inside it, a shorter quote must equal the whole text
    of the leaf. A path that is not a shown leaf (a prefix) confirms only when the evidence is
    found in exactly one leaf under it. Any other quote, or one found in several leaves, is
    plausible; a path that is not shown is rejected."""
    if path in lines:
        texts = [lines[path]]
    else:
        texts = [t for p, t in lines.items() if p.startswith(path + ".")] if path else []
    if not texts:
        return Verification.rejected
    quote = _normal(evidence).strip(". ")
    if not quote:
        return Verification.plausible
    if len(quote.split()) < MIN_QUOTE_WORDS:
        found = sum(quote == _normal(t).strip(". ") for t in texts)
    else:
        found = sum(quote in _normal(t) for t in texts)
    return Verification.confirmed if found == 1 else Verification.plausible


def object_guard(
    name: str,
    taxonomy: set[str],
    duty: str,
    render: Render,
    *,
    object_name: str,
    max_chars: int,
) -> Reviewer:
    """A reviewer of the object ``render(ws)`` returns (``None``: nothing to review). Findings are
    anchored at ``<object_name>.<path>``."""
    system = (
        f"You are {name}, an independent reviewer of one output of an automated research "
        "platform. Code computed every number, count, verdict and flag in it; you judge its "
        f"content, not its arithmetic. {duty}\n"
        "The output is shown as lines '[path] value'; a long value is cut and ends with "
        f"'{_CUT.strip()}'. Report a finding only when you can quote the exact words it is about. "
        "Its anchor must be one of the paths shown, copied without the brackets, and its evidence "
        "must be an exact quote of the text at that path (not the cut marker) of at least "
        f"{MIN_QUOTE_WORDS} words, or the whole text of the line when that is shorter; any other "
        "shorter quote is never confirmed. Anchor at the full path of "
        "the one line that holds the quote: an anchor that is only the start of several paths "
        "is confirmed only when the quote is in exactly one line under it. Categories are "
        "exactly: "
        + ", ".join(sorted(taxonomy))
        + f". Severity: {_SEVERITIES}. Do not report style preferences. An empty list is a good "
        'answer for a sound output. Reply with JSON: {"findings": [{"category", "severity", '
        '"anchor", "evidence", "failure_scenario", "fix"}]}.'
    )

    async def review(ctx: RunContext, _: Any) -> list[HarnessFinding]:
        ws = current_workspace()
        obj = render(ws)
        if obj is None:
            _record_failure(ws, name, "nothing to review")
            return []
        result = await run_call(
            ctx,
            f"review-{name.lower().replace(' ', '-')}",
            role="review",
            system=system,
            task=f"OBJECT {object_name}\n" + _shown(flatten(obj), max_chars),
            finish=Finish(Findings, lambda *_: [], from_text=json_object),
            max_tokens=_REVIEW_TOKENS,
        )
        if result.output is None:
            # a reviewer that gave no answer did not review: recorded, never a clean review
            _record_failure(ws, name, _why(result))
            return []
        return [
            HarnessFinding(
                category=f.category,
                severity=Severity(f.severity),
                anchor=f"{object_name}.{f.anchor.strip('[] ').removeprefix(object_name + '.')}",
                evidence=f.evidence,
                failure_scenario=f.failure_scenario,
                fix=f.fix,
            )
            for f in result.output.findings
        ]

    async def check(ctx: RunContext, finding: HarnessFinding) -> Verification:
        obj = render(current_workspace())
        if obj is None:
            return Verification.rejected
        return verify_in(flatten(obj), _field(finding, object_name), finding.evidence)

    return Reviewer(name, frozenset(taxonomy), review, check)


class Revised(BaseModel):
    note: str


Fix = Callable[[RunContext, Workspace, list[HarnessFinding]], Awaitable[set[str]]]


def agent_fix(system_prompt: str, render: Render, *, turns: int) -> Fix:
    """A fix that gives the stage's repair agent the findings and its tools. It returns the
    top-level fields of the rendered object whose text changed."""

    async def fix(ctx: RunContext, ws: Workspace, findings: list[HarnessFinding]) -> set[str]:
        before = flatten(render(ws))
        # the same share of the stage budget a contract item may spend
        cap = max(1, int(ctx.settings.item_budget_share * ctx.budget.remaining))
        task = (
            "An independent review found these problems in the output. Repair what your tools "
            "can repair, then call finish. Leave what they cannot repair as it is.\n\n"
            + "\n\n".join(
                f"- [{f.severity.value}] {f.anchor}\n  quote: {f.evidence!r}\n"
                f"  problem: {f.failure_scenario}\n  fix: {f.fix}"
                for f in findings
            )
        )
        await run_agent(
            ctx,
            "revise",
            role="stage",
            system=system_prompt,
            task=task,
            tools=current_tools(),
            finish=Finish(Revised, lambda *_: []),
            limits=AgentLimits(max_turns=turns, max_tokens=cap),
        )
        after = flatten(render(ws))
        return {
            path.split(".")[0]
            for path in before.keys() | after.keys()
            if before.get(path) != after.get(path)
        }

    return fix


async def no_fix(ctx: RunContext, ws: Workspace, findings: list[HarnessFinding]) -> set[str]:
    """A fix that changes nothing, for an output that code computed and locked: its blocking
    findings become known risks."""
    return set()
