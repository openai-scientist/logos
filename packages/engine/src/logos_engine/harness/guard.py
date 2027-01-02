"""A generic independent reviewer of one stage object, and the fixes a stage can pair with it.

The object is flattened to ``[path] value`` lines. The model quotes the text it judges and names
its path; code confirms the finding when that path exists and the quote is in the text there. A
stage supplies the reviewer's name, taxonomy and duty, a function that renders the object, and
optionally the stored records the reviewer may read to check a claim of the object."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Literal

from logos_contract.base import Severity
from pydantic import BaseModel, Field

from ..agent import AgentLimits, Finish, Tool, json_object, run_agent, run_call
from ..context import RunContext
from ..framing import RULE as OUTSIDE_RULE
from ..framing import frame, nonce_for
from ..narrate import narrate
from ..provider import CallDeadline, ProviderUnavailable
from .contract import Actor, Workspace
from .loop import current_tools, current_workspace, revision_tools
from .requests import open_of, unanswered
from .review import REVIEWERS_FAILED, HarnessFinding, Reviewer, Revision, Verification

#: The longest value shown in full; a longer one is cut and says so.
VALUE_CHARS = 800
_CUT = " [cut]"
#: The fewest words of a quote that can confirm a finding, unless it is a whole leaf.
MIN_QUOTE_WORDS = 3
_REVIEW_TOKENS = 60_000
_SEVERITIES = "blocking (the output would mislead a later stage or a reader), major, minor"

#: The characters of a stored record one read returns; a longer record comes in parts.
READ_CHARS = 6_000
#: The most keys one read lists for a record that is a mapping.
_KEYS_LISTED = 60

Render = Callable[[Workspace], Any]
#: The stored records a reviewer may read to check a claim of the object: name to value. A value
#: that is a mapping can be read by key. A stage lists only what the reviewer may see; a name that
#: is not listed does not exist for it.
Records = Callable[[Workspace], Mapping[str, Any]]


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


class AddressedFound(Found):
    record: str | None = Field(
        default=None,
        description="The id of the decision record the finding bears on, from RECORDS; or, for "
        "a premise that is missing, its kind and subject as <kind>:<subject>.",
    )


class AddressedFindings(BaseModel):
    findings: list[AddressedFound] = Field(default_factory=list)


#: The stored decision records a reviewer is shown, so each finding names the one it bears on.
Addresses = Callable[[Workspace], Sequence[Any]]

_ADDRESS_RULE = (
    "Every finding bears on a decision: name it in record, as the id of one of the RECORDS "
    "listed after the output (the decision the problem is in, or the one it rests on), or, when "
    "the decision is missing, as <kind>:<subject> of the premise that is missing (adjustment_set "
    "with a hypothesis id, covariate_role with exposure->outcome:column, or column_time with a "
    "column). A finding about the analysis or the estimated quantity of a hypothesis names "
    "analysis:<hypothesis id> or estimand:<hypothesis id>, not its adjustment set. A finding "
    "that names no record is not confirmed."
)


def _field(finding: HarnessFinding, object_name: str) -> str:
    return finding.anchor.removeprefix(object_name + ".")


def _why(result: Any) -> str:
    error = getattr(result, "error", None)
    if error:
        return f"{type(error).__name__}: {str(error)[:200]}"
    if result.metrics.get("truncated_replies"):
        return "the model hit its output limit and did not return a complete review"
    return "no readable answer"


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


class _ReadArgs(BaseModel):
    name: str = Field(description="A record name from the list in the task.")
    key: str | None = Field(
        default=None, description="For a mapping: one entry to read, including its later parts."
    )
    offset: int = Field(default=0, ge=0, description="Where to start, for a long record.")
    keys: list[str] = Field(
        default_factory=list,
        description="Several entries of a mapping to read in one call, in place of key.",
    )


def read_tool(records: Mapping[str, Any]) -> Tool[Any]:
    """The only tool a reviewer has: it reads one of ``records`` and changes nothing. A record is
    JSON text, ``READ_CHARS`` characters per read."""

    def read_record(ctx: Any, args: _ReadArgs) -> dict[str, Any]:
        if args.name not in records:
            return {"error": f"no record named {args.name!r}", "records": sorted(records)}
        value = records[args.name]
        if args.keys:
            if not isinstance(value, Mapping):
                return {"error": f"record {args.name!r} is not a mapping, so it has no keys"}
            entries: dict[str, Any] = {}
            for key in dict.fromkeys(args.keys):
                if key not in value:
                    entries[key] = {
                        "error": f"no entry {key!r}",
                        "keys": list(value)[:_KEYS_LISTED],
                    }
                    continue
                text = json.dumps(value[key], ensure_ascii=False, default=str)
                entries[key] = {"value": text[:READ_CHARS]} | (
                    {"truncated": True, "next_offset": READ_CHARS, "total": len(text)}
                    if len(text) > READ_CHARS
                    else {}
                )
            return {"name": args.name, "entries": entries}
        if args.key is not None:
            if not isinstance(value, Mapping) or args.key not in value:
                keys = list(value)[:_KEYS_LISTED] if isinstance(value, Mapping) else []
                return {"error": f"record {args.name!r} has no entry {args.key!r}", "keys": keys}
            value = value[args.key]
        text = json.dumps(value, ensure_ascii=False, default=str)
        end = args.offset + READ_CHARS
        answer: dict[str, Any] = {"name": args.name, "value": text[args.offset : end]}
        if args.key is None and isinstance(value, Mapping):
            answer["keys"] = list(value)[:_KEYS_LISTED]
        if end < len(text):
            answer |= {"truncated": True, "next_offset": end, "total": len(text)}
        return answer

    return Tool(
        "read_record",
        "Read a stored record the output was built from, to check a claim of the output against "
        "it. Several entries of a mapping come in one call with keys. A long record comes in "
        "parts: when the answer says truncated, read again with next_offset as the offset.",
        _ReadArgs,
        read_record,
        memo=False,
        read_only=True,
    )


def _read_limits(ctx: RunContext) -> tuple[int | None, int]:
    """The turns of reading and the tokens of a review that reads, from the stage's settings."""
    from .spec import HarnessSettings  # spec imports this module

    settings = getattr(ctx, "settings", None)
    turns = getattr(settings, "review_read_turns", None)
    if turns is None:
        turns = HarnessSettings().review_read_turns
    return turns, max(1, ctx.budget.remaining)


def _records_note(records: Mapping[str, Any]) -> str:
    return "\n".join(
        f"- {name}"
        + (
            f" (a mapping of {len(value)} entries; keys: "
            + json.dumps(list(value)[:_KEYS_LISTED], ensure_ascii=False, default=str)
            + ("; more keys available by reading the record" if len(value) > _KEYS_LISTED else "")
            + ")"
            if isinstance(value, Mapping)
            else ""
        )
        for name, value in records.items()
    )


_REPLY_JSON = (
    'Reply with JSON: {"findings": [{"category", "severity", "anchor", "evidence", '
    '"failure_scenario", "fix"}]}.'
)
_READ_RULE = (
    "You may read the stored records listed after the output with read_record before you answer. "
    "Read only to check a claim of the output (a source that does not say what the output says, "
    "a number or a choice that the record contradicts); never read to look for style. Reuse any "
    "full records already shown in the output. Batch entries of the same record in one "
    "read_record call using keys from the "
    "inventory. For a truncated entry, continue with key and next_offset as offset. Once you "
    "have checked the claims, call finish immediately with structured findings, including an "
    "empty list when sound; do not write a separate report or repeat the review. Each finding "
    "needs only its exact quote and a concise failure scenario and fix. A finding still quotes "
    "the output, never a record."
)


def object_guard(
    name: str,
    taxonomy: set[str],
    duty: str,
    render: Render,
    *,
    object_name: str,
    max_chars: int,
    records: Records | None = None,
    addresses: Addresses | None = None,
    call_options: dict[str, Any] | None = None,
    outage_as_gap: bool = False,
    review_deadline_sec: float | None = None,
) -> Reviewer:
    """A reviewer of the object ``render(ws)`` returns (``None``: nothing to review). Findings are
    anchored at ``<object_name>.<path>``. With ``records``, one review is one agent run that may
    read those records with ``read_record`` (read-only; the setting ``review_read_turns``
    caps its turns when set, the run budget otherwise); with none, or when ``records`` returns
    nothing, it is one call as before. With ``addresses``, the reviewer is shown those decision
    records by id and each finding names the one it bears on (``record_id``); verification
    rejects a finding that names no known record or missing premise (``decisions.address``), as
    it rejects one whose path is not shown. A caller that sets ``outage_as_gap`` records an
    incomplete review when the provider is unavailable. ``call_options`` bound each model call,
    and ``review_deadline_sec`` also bounds the entire reviewer invocation."""
    from ..decisions import address, review_view  # the decisions module imports the harness

    reply_json = (
        _REPLY_JSON.replace('"fix"}', '"fix", "record"}') if addresses is not None else _REPLY_JSON
    )
    shape = AddressedFindings if addresses is not None else Findings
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
        f"answer for a sound output. {OUTSIDE_RULE}"
        + (f"\n{_ADDRESS_RULE}" if addresses is not None else "")
    )

    def held(ws: Workspace) -> list[Any]:
        return list(addresses(ws)) if addresses is not None else []

    async def judge(ctx: RunContext, options: dict[str, Any] | None) -> list[HarnessFinding]:
        ws = current_workspace()
        obj = render(ws)
        if obj is None:
            _record_failure(ws, name, "nothing to review")
            return []
        step = f"review-{name.lower().replace(' ', '-')}"
        shown = frame(_shown(flatten(obj), max_chars), nonce_for(ctx, f"{step}.object"))
        task = f"OBJECT {object_name}\n{shown}"
        readable = dict(records(ws)) if records is not None else {}
        turns, tokens = _read_limits(ctx)
        can_read = bool(readable) and (turns is None or turns > 0)
        if addresses is not None:
            decisions = review_view(held(ws))
            if can_read:
                readable["decisions"] = decisions
            listed = json.dumps(
                {
                    key: {k: v for k, v in value.items() if k not in {"value", "reason"}}
                    for key, value in decisions.items()
                }
                if can_read
                else decisions,
                ensure_ascii=False,
                default=str,
            )
            label = (
                "decision index by id; full records in decisions" if can_read else "decisions by id"
            )
            task += f"\n\nRECORDS ({label})\n" + frame(listed, nonce_for(ctx, f"{step}.records"))
        if can_read:
            result = await run_agent(
                ctx,
                step,
                role="review",
                system=f"{system}\n{_READ_RULE}",
                task=f"{task}\n\nRECORDS you may read\n"
                + frame(_records_note(readable), nonce_for(ctx, f"{step}.record-index")),
                tools=[read_tool(readable)],
                frame_results=True,
                finish=Finish(shape, lambda *_: []),
                # after the reads: a turn to answer, and one more when that answer came as plain
                # text and the reviewer was told to call finish
                limits=AgentLimits(
                    max_turns=None if turns is None else turns + 2,
                    max_tokens=tokens,
                    # Each entry already has structured pagination; cutting the batch as plain
                    # text would lose both later entries and their continuation offsets.
                    max_result_chars=None,
                ),
                call_options=options,
            )
        else:
            result = await run_call(
                ctx,
                step,
                role="review",
                system=f"{system} {reply_json}",
                task=task,
                finish=Finish(shape, lambda *_: [], from_text=json_object),
                max_tokens=_REVIEW_TOKENS,
                call_options=options,
            )
        if result.output is None:
            # a reviewer that gave no answer did not review: recorded, never a clean review
            if outage_as_gap and isinstance(result.error, CallDeadline):
                raise result.error
            reason = _why(result)
            if outage_as_gap and not result.error and not result.metrics.get("truncated_replies"):
                reason = narrate(ctx, "review.no_answer", "The review model gave no usable answer.")
            _record_failure(ws, name, reason)
            return []
        return [
            HarnessFinding(
                category=f.category,
                severity=Severity(f.severity),
                anchor=f"{object_name}.{f.anchor.strip('[] ').removeprefix(object_name + '.')}",
                evidence=f.evidence,
                failure_scenario=f.failure_scenario,
                fix=f.fix,
                record_id=getattr(f, "record", None),
            )
            for f in result.output.findings
        ]

    async def review(ctx: RunContext, _: Any) -> list[HarnessFinding]:
        options = call_options
        if review_deadline_sec is not None:
            options = {
                **(options or {}),
                "deadline_at": time.monotonic() + review_deadline_sec,
            }
        try:
            async with asyncio.timeout(review_deadline_sec) as deadline:
                return await judge(ctx, options)
        except (CallDeadline, ProviderUnavailable, TimeoutError) as error:
            if not outage_as_gap:
                raise
            if isinstance(error, TimeoutError) and not deadline.expired():
                raise
            reason = (
                narrate(ctx, "review.unavailable", "Provider unavailable.")
                if isinstance(error, ProviderUnavailable)
                else narrate(ctx, "review.timeout", "The review deadline expired.")
            )
            _record_failure(current_workspace(), name, reason)
            return []

    async def check(ctx: RunContext, finding: HarnessFinding) -> Verification:
        ws = current_workspace()
        obj = render(ws)
        if obj is None:
            return Verification.rejected
        if addresses is not None and address(held(ws), finding.record_id) is None:
            return Verification.rejected  # it names no decision record, so nobody can answer it
        return verify_in(flatten(obj), _field(finding, object_name), finding.evidence)

    return Reviewer(name, frozenset(taxonomy), review, check)


#: What a revision that answers the researcher's requests is told about closing them: the finish
#: is refused while one is open, so a revision that learns it only at its finish has no turn left.
CLOSE_REQUESTS = (
    "\n\nClose each request of the researcher with answer_request as soon as you have done or "
    "declined it (several in one call with `answers`); finish is refused while one is open."
)


class Revised(BaseModel):
    note: str


Fix = Callable[[RunContext, Workspace, list[HarnessFinding]], Awaitable[Revision]]


def agent_fix(
    system_prompt: str, render: Render, *, turns: int | None, close_requests: bool = False
) -> Fix:
    """A fix that gives the stage's repair agent the findings and its tools. It returns the
    top-level fields of the rendered object whose text changed, and the agent's finish note: the
    researcher reads it when the findings were their note. With ``close_requests`` the agent's
    finish is refused while a request of the researcher is open, and a revision that answers
    open requests is offered only the tools that record or edit."""

    async def fix(ctx: RunContext, ws: Workspace, findings: list[HarnessFinding]) -> Revision:
        before = flatten(render(ws))
        # the share of the stage budget a contract item may spend, and one share more for each
        # request of the researcher still open, up to the cap
        s = ctx.settings
        waiting = len(open_of(ws)) if close_requests else 0
        share = min(s.revise_budget_cap, s.item_budget_share + s.revise_request_share * waiting)
        cap = max(1, int(share * ctx.budget.remaining))
        task = (
            "An independent review or the researcher found these problems in the output. Repair "
            "what your tools can repair, then call finish. Leave what they cannot repair as it "
            "is. The researcher reads your finish note: when their note asks a question, answer "
            "it there from what the output holds, and say what you changed or why you could "
            "not.\n\n"
            + "\n\n".join(
                f"- [{f.severity.value}] {f.anchor}\n  quote: {f.evidence!r}\n"
                f"  problem: {f.failure_scenario}\n  fix: {f.fix}"
                for f in findings
            )
            + (CLOSE_REQUESTS if waiting else "")
        )
        result = await run_agent(
            ctx,
            "revise",
            role="stage",
            system=system_prompt,
            task=task,
            frame_results=True,
            # the reduced set only answers the researcher's note; a repair of review findings
            # with no request open keeps every tool
            tools=revision_tools() if waiting else current_tools(),
            finish=Finish(Revised, lambda *_: unanswered(ws) if close_requests else []),
            # two turns more for each open request, as the token share grows: each needs the
            # call that does it and the answer_request that closes it, and closing them must not
            # be cut by the cap the repair alone needs
            limits=AgentLimits(
                max_turns=None if turns is None else turns + 2 * waiting, max_tokens=cap
            ),
        )
        after = flatten(render(ws))
        changed = frozenset(
            path.split(".")[0]
            for path in before.keys() | after.keys()
            if before.get(path) != after.get(path)
        )
        said = result.output.note.strip() if result.output is not None else ""
        ran_out = close_requests and result.stopped in ("tokens", "turns") and bool(open_of(ws))
        return Revision(changed, said, ran_out)

    return fix


async def no_fix(ctx: RunContext, ws: Workspace, findings: list[HarnessFinding]) -> Revision:
    """A fix that changes nothing, for an output that code computed and locked: its blocking
    findings become known risks."""
    return Revision(frozenset())
