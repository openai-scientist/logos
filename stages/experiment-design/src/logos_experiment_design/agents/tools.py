"""Bounded workspace agents: read, search, source, calculate, check (reviewers), submit.

The model loop is ``logos_engine.run_agent``. This module supplies the tools, the submit
validator (evidence, revision and question rules) and the observer that keeps the journal.
"""

import asyncio
import hashlib
import json
import re
from dataclasses import asdict
from typing import Any

from logos_engine import (
    AgentLimits,
    Finish,
    LLMConfig,
    OpenAIClient,
    ProviderUnavailable,
    Reply,
    Tool,
    ToolCall,
    Trace,
    run_agent_blocking,
)
from logos_engine import loop_rules as rules
from logos_engine.agent import AgentObserver
from pydantic import ValidationError

from logos_experiment_design.agents.prompts import ASKING_ROLES, CALCULATING_ROLES, prompt
from logos_experiment_design.config import RunConfig
from logos_experiment_design.contracts import (
    AgentOutput,
    CalculationRequest,
    Finding,
    ReviewerError,
    RevisionDisposition,
    WorkflowError,
)
from logos_experiment_design.packs import Pack
from logos_experiment_design.persistence.store import RunStore
from logos_experiment_design.science.evidence import supports_number
from logos_experiment_design.science.registry import LEGACY_CALCULATORS, calculate
from logos_experiment_design.vocabulary import REVIEW_ROLES
from logos_experiment_design.workflow.convergence import enforce_evidence

_READ_LINES = 400
_READ_CAP = 1000
# Counted contract rejections before the task fails: two corrections after the first.
_CONTRACT_REJECTIONS = 3
# The read tool has its own line caps; the engine's result cap must not cut it.
_NO_RESULT_CAP = 10**9
_UNKNOWN_REFS = "Finding references evidence not accepted in this task: "
_INTERNAL_REF = re.compile(r"(?:source|document|calculation):[0-9a-f]{16,}")


def _exact_span(sources: dict[str, str], name: str | None, span: str | None) -> bool:
    """A usable span is exact supplied text with enough content to identify its place."""
    return bool(
        name in sources and span and span in sources[name] and len(re.sub(r"\s", "", span)) >= 12
    )


def _index(workspace: dict[str, str]) -> list[dict]:
    """Name, line count and first non-blank line of each document; never the content."""
    return [
        {
            "name": name,
            "lines": len(text.splitlines()),
            "first_line": next((line.strip() for line in text.splitlines() if line.strip()), "")[
                :120
            ],
        }
        for name, text in workspace.items()
    ]


def _ranges(numbers: list[int]) -> str:
    spans: list[list[int]] = []
    for number in numbers:
        if spans and number == spans[-1][1] + 1:
            spans[-1][1] = number
        else:
            spans.append([number, number])
    return ",".join(f"{a}-{b}" if a != b else str(a) for a, b in spans)


def _unread(workspace: dict[str, str], required: list[str], covered: dict[str, set[int]]) -> str:
    parts = []
    for name in required:
        total = len(workspace[name].splitlines())
        missing = [n for n in range(1, total + 1) if n not in covered.get(name, set())]
        if missing:
            parts.append(f"{name} (lines {_ranges(missing)})")
    return ", ".join(parts)


def _int_arg(args: dict, key: str, default: int) -> int:
    value = args.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{key} must be an integer")
    return value


def _known(tokens: object) -> bool:
    return isinstance(tokens, int) and not isinstance(tokens, bool) and tokens >= 0


def _usage_ceiling(llm: object, attempts: list[dict]) -> int | None:
    """Upper bound for a failed attempt whose identical retry succeeded: the retry's exact
    input count plus the full output allowance. Counts over, never under."""
    max_tokens = getattr(getattr(llm, "cfg", None), "max_tokens", None)
    final = attempts[-1]
    if not _known(max_tokens) or final.get("status") != "success":
        return None
    if not _known(final.get("tokens_in")):
        return None
    return final["tokens_in"] + max_tokens


def attempt_usage(
    store: RunStore,
    cfg: RunConfig,
    llm: object,
    attempt: dict,
    ceiling: int | None,
    *,
    charge: bool = True,
    role: str = "stage",
) -> tuple[int, str | None]:
    """Tokens of one attempt and how they are bounded (None when the provider reported them).

    Reported usage already reached ``ctx.usage`` through the client. Without a report the
    attempt is charged here: the retry ceiling, else the request's ``max_tokens``, over rather
    than under, and an activity tells the researcher. ``charge=False``: the caller has charged
    the call already (the agent loop charges a reply that reports no usage). ``role`` is the usage
    role the charge goes to.
    """
    if _known(attempt.get("tokens_in")) and _known(attempt.get("tokens_out")):
        return attempt["tokens_in"] + attempt["tokens_out"], None
    if ceiling is not None:
        usage, bound = ceiling, "ceiling"
    else:
        max_tokens = getattr(getattr(llm, "cfg", None), "max_tokens", None)
        usage = max_tokens if _known(max_tokens) else LLMConfig.model_fields["max_tokens"].default
        bound = "max_tokens"
    if charge:
        cfg.usage.add(role, usage, 0, to=cfg.budget)
    store.activity(
        "experiment_design.usage.assumed",
        actor="system",
        summary=f"The provider reported no usage; {usage} tokens were charged ({bound}).",
        payload={"tokens": usage, "bound": bound},
    )
    return usage, bound


def _reply_cap(llm: object) -> int:
    """The most a reply can add to the prompt: the client's ``max_tokens``."""
    cap = getattr(getattr(llm, "cfg", None), "max_tokens", None)
    return cap if _known(cap) else LLMConfig.model_fields["max_tokens"].default


def _attempts_of(llm: object, reply: Reply | None, failed: bool) -> list[dict]:
    """The attempts of the last call from the client; a client without them gets one built
    from the reply's usage."""
    attempts = getattr(llm, "last_attempts", None)
    if attempts:
        return attempts
    usage = reply.usage if reply else None
    return [
        {
            "status": "error" if failed else "success",
            "tokens_in": usage.input_tokens if usage else None,
            "tokens_out": usage.output_tokens if usage else None,
            "tokens_cached": usage.cached_tokens if usage else None,
            "response": asdict(reply) if reply else None,
        }
    ]


def journal_attempts(
    store: RunStore,
    cfg: RunConfig,
    llm: object,
    task: str,
    turn: int,
    attempts: list[dict],
    *,
    reply_charged: bool = False,
    role: str = "stage",
) -> int:
    """One ``provider.response`` event per attempt, charging what the provider did not report.

    ``reply_charged``: the last attempt is the reply the agent loop charged already. ``role``: the
    usage role of the call. Returns the
    tokens of all attempts (the resume reads them back from the journal).
    """
    ceiling = _usage_ceiling(llm, attempts)
    total = 0
    for index, attempt in enumerate(attempts):
        charged = reply_charged and index == len(attempts) - 1
        usage, bound = attempt_usage(
            store, cfg, llm, attempt, None if charged else ceiling, charge=not charged, role=role
        )
        total += usage
        store.event(
            "provider.response",
            {
                "task": task,
                "turn": turn,
                **attempt,
                "tokens": usage,
                **({"usage_bound": bound} if bound else {}),
            },
        )
    return total


def _incomplete(store: RunStore, task: str, role: str, budget: str) -> AgentOutput:
    """A review past its task allowance ends with one MAJOR needs_evidence finding.

    The review must not read as a clean pass, but the plan has no defect to revise; the workflow
    goes on.
    """
    issue = f"review incomplete: {role} exceeded its {budget} budget"
    store.event("agent.accepted", {"task": task, "incomplete": budget})
    return AgentOutput(
        markdown=f"{issue.capitalize()}. This review did not finish its inspection.",
        findings=[
            Finding(
                id="review-incomplete",
                severity="MAJOR",
                kind="needs_evidence",
                issue=issue,
                consequence="The plan was not fully inspected by this review.",
                suggestion="Treat this review as partial; repeat it if the plan is still in doubt.",
            )
        ],
    )


def _digest(read_result: dict) -> dict:
    """Journal a read by identity; the model alone receives the text."""
    text = read_result["text"]
    return {k: v for k, v in read_result.items() if k != "text"} | {
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()
    }


def _list_arg(args: dict, key: str) -> list:
    value = args[key]
    if not isinstance(value, list) or not value:
        raise ValueError(f"{key} must be a non-empty list")
    return value


def _quote(store: RunStore, workspace: dict[str, str], args: object, accepted: set[str]) -> dict:
    """Supplied sources are evidence; other workspace documents are quoted locations
    (plan text, actual replies) and never count as source values."""
    if not isinstance(args, dict):
        raise ValueError("Each quote must be an object with name and span")
    name, span = args.get("name"), args.get("span")
    if _exact_span(store.sources(), name, span):
        kind = "source"
    elif _exact_span(workspace, name, span):
        kind = "document"
    else:
        raise ValueError(
            f"Span is not an exact quote of at least 12 non-whitespace characters from {name!r}"
        )
    ref = f"{kind}:" + hashlib.sha256((name + span).encode()).hexdigest()
    accepted.add(ref)
    return {"evidence_ref": ref, "source": name, "kind": kind, "span": span}


def _quote_or_error(
    store: RunStore, workspace: dict[str, str], args: object, accepted: set[str]
) -> dict:
    try:
        return _quote(store, workspace, args, accepted)
    except ValueError as exc:
        return {"accepted": False, "error": str(exc)}


def _read(workspace: dict[str, str], covered: dict[str, set[int]], args: dict) -> dict:
    name = args.get("name")
    if name not in workspace:
        raise ValueError(f"Unknown document {name!r}")
    lines = workspace[name].splitlines()
    start = _int_arg(args, "start_line", 1)
    limit = _int_arg(args, "max_lines", _READ_LINES)
    if limit < 1:
        raise ValueError("max_lines must be at least 1")
    if start < 1 or start > max(len(lines), 1):
        raise ValueError(f"start_line out of range; {name} has {len(lines)} lines")
    chosen = range(start, min(start + min(limit, _READ_CAP), len(lines) + 1))
    covered.setdefault(name, set()).update(chosen)
    return {
        "name": name,
        "start_line": start,
        "end_line": chosen[-1] if chosen else start - 1,
        "total_lines": len(lines),
        "text": "\n".join(f"{n}: {lines[n - 1]}" for n in chosen),
    }


def _read_key(args: dict) -> str:
    """Identity of what a read returns: with names, the other arguments are ignored. Live: a
    reviewer sent names plus a different name each call, five whole copies in one turn."""
    return json.dumps(["names", args["names"]] if "names" in args else args, sort_keys=True)


def _calculate_schema(allowed: frozenset[str]) -> dict:
    """The request schema with the enabled calculators as an enum. Live: a designer guessed
    ``independent_means``, got "unavailable" and the plan had no computed MDE."""
    schema = CalculationRequest.model_json_schema()
    schema["properties"]["calculator_id"] = {"type": "string", "enum": sorted(allowed)}
    return schema


def _given(args: dict) -> set[str]:
    """The documents a read names (an empty set never counts as given)."""
    names = args.get("names") if "names" in args else [args.get("name")]
    names = names if isinstance(names, list) else [names]
    return {str(n) for n in names} or {""}


def _search(workspace: dict[str, str], args: dict) -> dict:
    terms = str(args.get("query", "")).lower().split()
    if not terms:
        raise ValueError("query must contain at least one term")
    limit = _int_arg(args, "max_hits", 20)
    if limit < 1:
        raise ValueError("max_hits must be at least 1")
    hits = []
    truncated = False
    for name, text in workspace.items():
        for number, line in enumerate(text.splitlines(), 1):
            if all(term in line.lower() for term in terms):
                if len(hits) == limit:
                    truncated = True
                    break
                hits.append({"name": name, "line": number, "text": line[:300]})
        if truncated:
            break
    return {"hits": hits, "truncated": truncated}


def _problems(
    args: object,
    workspace: dict[str, str],
    required: list[str],
    covered: dict[str, set[int]],
    accepted_refs: set[str],
) -> tuple[AgentOutput | None, list[str]]:
    """Every reason a submission would be rejected."""
    try:
        output = AgentOutput.model_validate(args)
    except ValidationError as exc:
        return None, [
            f"{'.'.join(map(str, e['loc'])) or 'output'}: {e['msg']}"
            for e in exc.errors(include_url=False, include_context=False, include_input=False)
        ]
    problems = []
    if _INTERNAL_REF.search(output.markdown):
        problems.append(
            "markdown contains internal evidence refs; put refs only in findings "
            "evidence_refs and name the document or quote it in the Markdown"
        )
    unknown = sorted(
        {ref for f in output.findings for ref in f.evidence_refs if ref not in accepted_refs}
    )
    if unknown:
        known = sorted(accepted_refs)
        problems.append(
            _UNKNOWN_REFS
            + ", ".join(unknown[:5])
            + ". Use only evidence_ref values returned by source or calculate, "
            "or leave evidence_refs empty. A document name or a read sha256 is not a ref; "
            "call source with the exact quote to get one. Refs accepted so far: "
            + (", ".join(known[:8]) if known else "none")
        )
    if output.needs_input and not output.question.strip():
        problems.append("needs_input requires a concrete question")
    unread = _unread(workspace, required, covered)
    if unread:
        problems.append(f"Required documents not fully read: {unread}")
    return output, problems


#: Default answers a run without a researcher gets before its agents may no longer ask: a default
#: answer settles nothing, and a designer asked one question 20 times (live light-se, 2026-10-16).
MAX_SYSTEM_ANSWERS = 3
_ASKING_CLOSED = (
    "No researcher can answer in this run, and earlier questions got only default answers: do "
    "not set needs_input. Decide yourself with the option that adds the fewest new "
    "requirements and list the open question under Limitations."
)


def asking_closed(store: RunStore) -> bool:
    answers = [
        e
        for e in store.events()
        if e["kind"] == "researcher.response"
        and e["data"].get("researcher") == "system"
        and e["data"].get("action") == "ANSWER"
    ]
    return len(answers) >= MAX_SYSTEM_ANSWERS


_READ_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "names": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "name": {"type": "string"},
        "start_line": {"type": "integer", "minimum": 1},
        "max_lines": {"type": "integer", "minimum": 1},
    },
    "required": [],
    "additionalProperties": False,
}
_SEARCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {"type": "string"},
        "max_hits": {"type": "integer", "minimum": 1},
    },
    "required": ["query"],
    "additionalProperties": False,
}
_SOURCE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "quotes": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "span": {"type": "string"}},
                "required": ["name", "span"],
            },
        },
        "name": {"type": "string"},
        "span": {
            "type": "string",
            "description": "Exact verbatim quote copied from the document, at least "
            "12 non-whitespace characters; never line numbers or a paraphrase",
        },
    },
    "required": [],
    "additionalProperties": False,
}


class _Specialist:
    """The tools and the submit rules of one specialist invocation, and what they remember."""

    def __init__(
        self,
        role: str,
        store: RunStore,
        workspace: dict[str, str],
        required: list[str],
        covered: dict[str, set[int]],
        pack: Pack | None,
        task: str,
    ):
        self.role = role
        self.reviewer = role in REVIEW_ROLES
        self.store = store
        self.workspace = workspace
        self.required = required
        self.covered = covered
        self.pack = pack
        self.task = task
        self.accepted_refs: set[str] = set()
        # Live: a rejoinder issued the same read nine times in one turn and its next prompt
        # passed the task token ceiling. A repeated identical read returns a pointer instead.
        self.reads_done: set[str] = set()
        self.ref_rejections = 0
        self.contract_rejections = 0
        self.contract_failure = False

    def tools(self) -> list[Tool[Any]]:
        tools: list[Tool[Any]] = [
            Tool(
                "read",
                "Read numbered lines. Pass names to read several whole documents in one call "
                "(preferred: turns are limited), or name with start_line/max_lines for a range",
                dict,
                self.read,
                parameters=_READ_SCHEMA,
            ),
            Tool(
                "search",
                "Case-insensitive search for all terms on one line across workspace documents",
                dict,
                self.search,
                parameters=_SEARCH_SCHEMA,
            ),
            Tool(
                "source",
                "Quote exact spans from workspace documents to cite them in findings: verbatim "
                "quotes (at least 12 non-whitespace characters), not line numbers. Pass quotes "
                "to obtain several refs in one call (preferred: turns are limited). Supplied "
                "sources give kind 'source' (evidence); other documents give kind 'document' (a "
                "quoted location, not evidence of a value)",
                dict,
                self.source,
                parameters=_SOURCE_SCHEMA,
            ),
        ]
        if self.reviewer:
            tools.append(
                Tool(
                    "check",
                    "Advisory: report every problem submit would reject, without submitting",
                    dict,
                    self.check,
                    parameters=AgentOutput.model_json_schema(),
                    memo=False,  # its problems depend on the documents read since
                )
            )
        if self.role in CALCULATING_ROLES:
            tools.append(
                Tool(
                    "calculate",
                    "Optional supported computation; explicit calculator_id required",
                    dict,
                    self.calculate,
                    parameters=_calculate_schema(
                        self.pack.calculators if self.pack else LEGACY_CALCULATORS
                    ),
                )
            )
        return tools

    # -- tools: an exception is the model's error result ---------------------------------------

    def read(self, ctx: object, args: dict) -> dict:
        key = _read_key(args)
        if key in self.reads_done:
            return {"repeated": "Same read as an earlier call; its result is above."}
        if not self.reviewer and _given(args) <= set(self.required):
            # Live: a designer read the 2600-line data card it already had up front.
            return {"given": "Full text is in required_documents; read it there."}
        self.reads_done.add(key)
        if "names" in args:
            return {
                "documents": [
                    _read(self.workspace, self.covered, {"name": name, "max_lines": _READ_CAP})
                    for name in _list_arg(args, "names")
                ]
            }
        return _read(self.workspace, self.covered, args)

    def search(self, ctx: object, args: dict) -> dict:
        return _search(self.workspace, args)

    def source(self, ctx: object, args: dict) -> dict:
        if "quotes" in args:
            return {
                "quotes": [
                    _quote_or_error(self.store, self.workspace, q, self.accepted_refs)
                    for q in _list_arg(args, "quotes")
                ]
            }
        return _quote(self.store, self.workspace, args, self.accepted_refs)

    def check(self, ctx: object, args: dict) -> dict:
        _, problems = self.problems(args)
        return {"ok": not problems, "problems": problems}

    def calculate(self, ctx: object, args: dict) -> dict:
        calculators = self.pack.calculators if self.pack else LEGACY_CALCULATORS
        request = CalculationRequest.model_validate(args)
        if not request.calculator_id:
            raise ValueError("Explicit calculator_id required")
        quantities = [
            request.margin,
            request.effect,
            request.sd,
            request.a12,
            request.cliffs_delta,
            request.p_discordant_10,
            request.p_discordant_01,
        ]
        if request.cluster:
            quantities += [request.cluster.size, request.cluster.icc]
        sources = self.store.sources()
        for quantity in quantities:
            if (
                quantity
                and quantity.provenance == "source"
                and not (
                    _exact_span(sources, quantity.source_ref, quantity.source_span)
                    and supports_number(quantity.value, quantity.source_span)
                )
            ):
                raise ValueError("Calculation value/span lacks supplied source support")
        computed = calculate(request, calculators)
        ref = (
            "calculation:"
            + hashlib.sha256(json.dumps(request.model_dump(), sort_keys=True).encode()).hexdigest()
        )
        result = computed.model_dump(mode="json")
        if result.get("status") == "computed":
            self.accepted_refs.add(ref)
        result["evidence_ref"] = ref
        self.store.event(
            "calculation",
            {"task": self.task, "request": request.model_dump(mode="json"), "result": result},
        )
        return result

    # -- submit --------------------------------------------------------------------------------

    def problems(self, args: dict) -> tuple[AgentOutput | None, list[str]]:
        return _problems(args, self.workspace, self.required, self.covered, self.accepted_refs)

    def validate(self, args: dict, trace: Trace) -> tuple[AgentOutput | None, list[str]]:
        """The submit rules: an output with no problems is accepted, else it is rejected."""
        role = self.role
        output, problems = self.problems(args)
        if output is not None and problems and all(p.startswith(_UNKNOWN_REFS) for p in problems):
            # Unknown refs alone get one correction; then the submission is accepted and
            # enforce_evidence keeps each finding, marked.
            self.ref_rejections += 1
            if self.ref_rejections > 1:
                problems = []
        expected = (
            [f["finding_id"] for f in json.loads(self.workspace["revision_findings"])]
            if role == "revision" and "revision_findings" in self.workspace
            else []
        )
        missing_responses = []
        if output is not None and expected:
            received = [r.finding_id for r in output.responses]
            extra = sorted(set(received) - set(expected))
            twice = sorted({f for f in received if received.count(f) > 1})
            if extra or twice:
                problems.append(
                    "revision responses must name each input finding once"
                    + (f"; unknown finding_id: {', '.join(extra)}" if extra else "")
                    + (f"; repeated finding_id: {', '.join(twice)}" if twice else "")
                )
            missing_responses = [f for f in expected if f not in received]
        contract_problem = (
            (
                output is None
                and (args.get("question") or args.get("needs_input") or role == "revision")
            )
            or missing_responses
            or any("revision responses" in p for p in problems)
            or (self.reviewer and any(not p.startswith(_UNKNOWN_REFS) for p in problems))
        )
        if contract_problem:
            self.contract_rejections += 1
            if (
                self.contract_rejections >= _CONTRACT_REJECTIONS
                and missing_responses
                and not problems
            ):
                output.responses.extend(
                    RevisionDisposition(
                        finding_id=f, outcome="not_fixed", note="no response from reviser"
                    )
                    for f in missing_responses
                )
            elif missing_responses:
                problems.append("Missing revision responses: " + ", ".join(missing_responses))
            if self.contract_rejections >= _CONTRACT_REJECTIONS and problems:
                self.contract_failure = True
        if problems or output is None:
            return None, problems
        checked = enforce_evidence(output, self.accepted_refs, require_ref=self.reviewer)
        if checked:
            self.store.event("evidence.checked", {"task": self.task, "findings": checked})
        return output, []


def _outcome(result: object) -> object:
    """A failed tool result as the model and the journal see it: ``accepted`` is false."""
    if not isinstance(result, dict):
        return result
    if result.get("accepted") is False and "problems" in result and "error" not in result:
        return {
            "accepted": False,
            "error": "; ".join(result["problems"]),
            "problems": result["problems"],
        }
    if "error" in result and "accepted" not in result:
        return {"accepted": False, **result}
    return result


class _Journal(AgentObserver):
    """The specialist's journal (``provider.attempt``, ``provider.response``, ``tool.result``),
    the run-level token budget, and the contract failure that ends the task."""

    def __init__(
        self, spec: _Specialist, cfg: RunConfig, llm: OpenAIClient, attempts_before: int
    ) -> None:
        self.spec, self.store, self.cfg, self.llm = spec, spec.store, cfg, llm
        # Attempts an interrupted earlier run of this task made: they count against its turns.
        self.attempts_before = attempts_before
        self.attempts_used = attempts_before
        self.turn = attempts_before
        self.usage_role = "review" if spec.reviewer else "stage"

    def before_call(self, turn: int, messages: list[dict]) -> None:
        cfg, llm = self.cfg, self.llm
        cfg.budget.ensure_open()
        self.turn = self.attempts_before + turn - 1
        if hasattr(llm, "max_attempts"):
            configured = (
                getattr(getattr(llm, "cfg", None), "max_retries", cfg.task_max_turns - 1) + 1
            )
            if self.spec.reviewer:
                configured = min(configured, 2)
            llm.max_attempts = max(1, min(configured, cfg.task_max_turns - self.attempts_used))
        canonical = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        self.store.event(
            "provider.attempt",
            {
                "task": self.spec.task,
                "turn": self.turn,
                "messages_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
                "message_count": len(messages),
            },
        )

    def after_reply(self, turn: int, reply: Reply, llm: Any) -> None:
        attempts = _attempts_of(llm, reply, False)
        self.attempts_used += len(attempts)
        # The agent loop charged the reply (its reported usage, or max_tokens when unreported).
        journal_attempts(
            self.store,
            self.cfg,
            llm,
            self.spec.task,
            self.turn,
            attempts,
            reply_charged=True,
            role=self.usage_role,
        )
        if self.cfg.budget.over:
            self.cfg.budget.ensure_open()

    def failed(self) -> None:
        """Journal the attempts of a call that failed (the loop does not call ``after_reply``)."""
        attempts = _attempts_of(self.llm, None, True)
        self.attempts_used += len(attempts)
        journal_attempts(
            self.store,
            self.cfg,
            self.llm,
            self.spec.task,
            self.turn,
            attempts,
            role=self.usage_role,
        )

    def after_tool(
        self, turn: int, call: ToolCall, args: dict[str, Any], result: Any, ok: bool
    ) -> None:
        logged = _outcome(result)
        if call.name == "read" and isinstance(logged, dict):
            if "text" in logged:
                logged = _digest(logged)
            elif "documents" in logged:
                logged = {"documents": [_digest(d) for d in logged["documents"]]}
        self.store.event(
            "tool.result",
            {"task": self.spec.task, "tool": call.name, "call_id": call.id, "result": logged},
        )
        if self.spec.contract_failure:
            if self.spec.reviewer:
                raise ReviewerError("Invalid reviewer submission after two retries")
            raise WorkflowError("Invalid question or revision response after two retries")

    def tool_result_text(self, call: ToolCall, result: Any) -> str | None:
        text = json.dumps(_outcome(result), default=str, ensure_ascii=False)
        # The read tool has its own line caps.
        return text if call.name == "read" else rules.cap_result(text)


class _Host:
    """The part of the run context ``run_agent`` uses, with the specialist's own client.

    Without a ``ctx`` (a unit test, a run outside an engine) activities are dropped."""

    engine_key = "experiment_design"

    def __init__(self, ctx: Any, llm: Any, usage: Any, budget: Any) -> None:
        self._ctx, self._llm, self.usage, self.budget = ctx, llm, usage, budget

    def llm_tools(self, role: str = "stage") -> Any:
        return self._llm

    def checkpoint(self) -> None:
        if self._ctx is not None:
            self._ctx.checkpoint()

    def emit(self, activity_type: str, payload: dict, summary: str | None = None) -> None:
        if self._ctx is not None:
            self._ctx.emit(activity_type, payload, summary=summary)

    async def ask_async(self, *args: Any) -> Any:
        if self._ctx is None:
            raise WorkflowError("A specialist cannot ask the researcher outside an engine run")
        return await self._ctx.ask_async(*args)

    def load_agent_state(self, agent: str) -> Any:
        return None if self._ctx is None else self._ctx.load_agent_state(agent)

    def save_agent_state(self, agent: str, state: dict) -> None:
        if self._ctx is not None:
            self._ctx.save_agent_state(agent, state)

    def clear_agent_state(self, agent: str) -> None:
        if self._ctx is not None:
            self._ctx.clear_agent_state(agent)

    def _blocking(self, call: Any) -> Any:
        return asyncio.run(call) if self._ctx is None else self._ctx._blocking(call)


def run_specialist(
    role: str,
    store: RunStore,
    llm: OpenAIClient,
    cfg: RunConfig,
    workspace: dict[str, str],
    required: list[str],
    *,
    pack: Pack | None = None,
    ctx: Any = None,
) -> AgentOutput:
    missing = [name for name in required if name not in workspace]
    if missing:
        raise WorkflowError(f"Required documents missing from workspace: {', '.join(missing)}")
    # Review roles read for themselves and check before submit: giving them the documents
    # up front and dropping check weakened the independent review in a blind comparison.
    reviewer = role in REVIEW_ROLES
    covered: dict[str, set[int]] = {}
    brief: dict[str, object] = {"required": required, "documents": _index(workspace)}
    if reviewer:
        brief["task"] = (
            f"Role: {role}. Inspect the document index, read every required document fully, "
            "then check and submit."
        )
    else:
        brief["task"] = (
            f"Role: {role}. The full text of every required document is in required_documents. "
            "Use the document index for the other documents, then submit."
        )
        brief["required_documents"] = {
            name: "\n".join(
                f"{n}: {line}" for n, line in enumerate(workspace[name].splitlines(), 1)
            )
            for name in required
        }
        covered = {name: set(range(1, len(workspace[name].splitlines()) + 1)) for name in required}
    closed = asking_closed(store)
    if closed:
        brief["asking"] = _ASKING_CLOSED
    scope = f"{role}:{store.state.attempt}:{store.state.stage}"
    # Each invocation has its own allowance; an interrupted one keeps its number until accepted.
    accepted = sum(
        1
        for e in store.events()
        if e["kind"] == "agent.accepted" and e["data"]["task"].rsplit(":", 1)[0] == scope
    )
    task = f"{scope}:{accepted}"
    prior = [
        e["data"]
        for e in store.events()
        if e["kind"] == "provider.response" and e["data"].get("task") == task
    ]
    used_tokens = sum(e["tokens"] or 0 for e in prior)

    cfg.budget.ensure_open()
    if used_tokens >= cfg.task_max_tokens:
        # A resumed task that spent its ceiling before the pause makes no new call.
        if reviewer:
            return _incomplete(store, task, role, "tokens")
        raise WorkflowError("LLM token budget exhausted")

    # The task's budget is a child of the stage's; a resumed task starts with its journal tokens
    # (the stage root already holds them).
    task_budget = cfg.budget.child(task, cfg.task_max_tokens, used=used_tokens)
    spec = _Specialist(role, store, workspace, required, covered, pack, task)
    journal = _Journal(spec, cfg, llm, len(prior))
    try:
        result = run_agent_blocking(
            _Host(ctx, llm, cfg.usage, cfg.budget),
            role,
            role=journal.usage_role,
            system=prompt(role, pack),
            task=brief,
            tools=spec.tools(),
            finish=Finish(AgentOutput, lambda output, trace: [], validate=spec.validate),
            limits=AgentLimits(
                max_turns=max(cfg.task_max_turns - len(prior), 0),
                max_tokens=cfg.task_max_tokens,
                max_result_chars=_NO_RESULT_CAP,
            ),
            finish_name="submit",
            budget=task_budget,
            observer=journal,
            ask_user=role in ASKING_ROLES,
        )
    except ProviderUnavailable:
        journal.failed()  # the runner pauses the run; the journal keeps the usage
        raise
    if result.stopped == "error":
        journal.failed()
        cause = RuntimeError("; ".join(result.problems))
        if reviewer:
            raise ReviewerError("Reviewer call failed after retry") from cause
        raise WorkflowError("Provider call failed") from cause
    submission = result.output
    if submission is None:
        if reviewer:
            return _incomplete(
                store, task, role, "tokens" if result.stopped == "tokens" else "turns"
            )
        if result.stopped == "turns":
            raise WorkflowError("Specialist turn allowance exhausted without accepted submission")
        raise WorkflowError("LLM token or turn budget exceeded")
    store.event("agent.accepted", {"task": task})
    if closed and submission.needs_input:
        store.event("question.suppressed", {"role": role, "question": submission.question})
        submission = submission.model_copy(
            update={"needs_input": False, "question": "", "options": []}
        )
    return submission
