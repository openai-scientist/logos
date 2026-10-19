"""Bounded workspace agents: read, search, source, calculate, check (reviewers), submit."""

import hashlib
import json
import re

from pydantic import ValidationError

from logos_experiment_design.agents.prompts import CALCULATING_ROLES, prompt
from logos_experiment_design.config import LLMConfig, RunConfig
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
from logos_experiment_design.runtime.llm import LLMClient
from logos_experiment_design.science.evidence import supports_number
from logos_experiment_design.science.registry import LEGACY_CALCULATORS, calculate
from logos_experiment_design.vocabulary import REVIEW_ROLES
from logos_experiment_design.workflow.convergence import enforce_evidence

_READ_LINES = 400
_READ_CAP = 1000
# Counted contract rejections before the task fails: two corrections after the first.
_CONTRACT_REJECTIONS = 3
_UNKNOWN_REFS = "Finding references evidence not accepted in this task: "
_INTERNAL_REF = re.compile(r"(?:source|document|calculation):[0-9a-f]{16,}")


def _tool(name: str, description: str, parameters: dict) -> dict:
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": parameters},
    }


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
    store: RunStore, cfg: RunConfig, llm: object, attempt: dict, ceiling: int | None
) -> tuple[int, str | None]:
    """Tokens of one attempt and how they are bounded (None when the provider reported them).

    Reported usage already reached ``ctx.usage`` through the client. Without a report the
    attempt is charged here: the retry ceiling, else the request's ``max_tokens``, over rather
    than under, and an activity tells the researcher.
    """
    if _known(attempt.get("tokens_in")) and _known(attempt.get("tokens_out")):
        return attempt["tokens_in"] + attempt["tokens_out"], None
    if ceiling is not None:
        usage, bound = ceiling, "ceiling"
    else:
        max_tokens = getattr(getattr(llm, "cfg", None), "max_tokens", None)
        usage = max_tokens if _known(max_tokens) else LLMConfig.model_fields["max_tokens"].default
        bound = "max_tokens"
    cfg.budget.charge(usage)
    store.activity(
        "experiment_design.usage.assumed",
        actor="system",
        summary=f"The provider reported no usage; {usage} tokens were charged ({bound}).",
        payload={"tokens": usage, "bound": bound},
    )
    return usage, bound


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


def run_specialist(
    role: str,
    store: RunStore,
    llm: LLMClient,
    cfg: RunConfig,
    workspace: dict[str, str],
    required: list[str],
    *,
    pack: Pack | None = None,
) -> AgentOutput:
    missing = [name for name in required if name not in workspace]
    if missing:
        raise WorkflowError(f"Required documents missing from workspace: {', '.join(missing)}")
    # Review roles read for themselves and check before submit: giving them the documents
    # up front and dropping check weakened the independent review in a blind comparison.
    reviewer = role in REVIEW_ROLES
    covered: dict[str, set[int]] = {}
    task: dict[str, object] = {"required": required, "documents": _index(workspace)}
    if reviewer:
        task["task"] = (
            f"Role: {role}. Inspect the document index, read every required document fully, "
            "then check and submit."
        )
    else:
        task["task"] = (
            f"Role: {role}. The full text of every required document is in required_documents. "
            "Use the document index for the other documents, then submit."
        )
        task["required_documents"] = {
            name: "\n".join(
                f"{n}: {line}" for n, line in enumerate(workspace[name].splitlines(), 1)
            )
            for name in required
        }
        covered = {name: set(range(1, len(workspace[name].splitlines()) + 1)) for name in required}
    closed = asking_closed(store)
    if closed:
        task["asking"] = _ASKING_CLOSED
    messages = [
        {"role": "system", "content": prompt(role, pack)},
        {"role": "user", "content": json.dumps(task, ensure_ascii=False)},
    ]
    tools = [
        _tool("submit", "Submit the final scientific output", AgentOutput.model_json_schema()),
        _tool(
            "read",
            "Read numbered lines. Pass names to read several whole documents in one call "
            "(preferred: turns are limited), or name with start_line/max_lines for a range",
            {
                "type": "object",
                "properties": {
                    "names": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    "name": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "max_lines": {"type": "integer", "minimum": 1},
                },
                "required": [],
                "additionalProperties": False,
            },
        ),
        _tool(
            "search",
            "Case-insensitive search for all terms on one line across workspace documents",
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_hits": {"type": "integer", "minimum": 1},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        ),
        _tool(
            "source",
            "Quote exact spans from workspace documents to cite them in findings: verbatim "
            "quotes (at least 12 non-whitespace characters), not line numbers. Pass quotes to "
            "obtain several refs in one call (preferred: turns are limited). Supplied sources "
            "give kind 'source' (evidence); other documents give kind 'document' (a quoted "
            "location, not evidence of a value)",
            {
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
            },
        ),
    ]
    if reviewer:
        tools.append(
            _tool(
                "check",
                "Advisory: report every problem submit would reject, without submitting",
                AgentOutput.model_json_schema(),
            )
        )
    if role in CALCULATING_ROLES:
        tools.append(
            _tool(
                "calculate",
                "Optional supported computation; explicit calculator_id required",
                CalculationRequest.model_json_schema(),
            )
        )
    accepted_refs: set[str] = set()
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
    task_tokens = sum(e["tokens"] or 0 for e in prior)
    attempts_used = len(prior)
    contract_rejections = 0
    ref_rejections = 0
    # Live: a rejoinder issued the same read nine times in one turn and its next prompt
    # passed the task token ceiling. A repeated identical read returns a pointer instead.
    reads_done: dict[str, str] = {}
    for turn in range(len(prior), cfg.task_max_turns):
        if cfg.budget.exhausted:
            raise WorkflowError("LLM token budget exhausted")
        if task_tokens >= cfg.task_max_tokens:
            if reviewer:
                return _incomplete(store, task, role, "tokens")
            raise WorkflowError("LLM token budget exhausted")
        if attempts_used >= cfg.task_max_turns:
            break
        if hasattr(llm, "max_attempts"):
            configured = (
                getattr(getattr(llm, "cfg", None), "max_retries", cfg.task_max_turns - 1) + 1
            )
            if role in REVIEW_ROLES:
                configured = min(configured, 2)
            llm.max_attempts = min(configured, cfg.task_max_turns - attempts_used)
        canonical = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        store.event(
            "provider.attempt",
            {
                "task": task,
                "turn": turn,
                "messages_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
                "message_count": len(messages),
            },
        )
        response = None
        failure = None
        try:
            response = llm.complete(messages, tools)
        except Exception as exc:
            failure = exc
        attempts = getattr(llm, "last_attempts", None)
        if not attempts:
            attempts = [
                {
                    "status": "error" if failure else "success",
                    "tokens_in": response.tokens_in if response else None,
                    "tokens_out": response.tokens_out if response else None,
                    "tokens_cached": response.tokens_cached if response else None,
                    "response": response.model_dump() if response else None,
                }
            ]
        attempts_used += len(attempts)
        ceiling = _usage_ceiling(llm, attempts) if response and not failure else None
        for attempt in attempts:
            usage, bound = attempt_usage(store, cfg, llm, attempt, ceiling)
            task_tokens += usage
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
        if failure:
            if role in REVIEW_ROLES:
                raise ReviewerError("Reviewer call failed after retry") from failure
            raise WorkflowError("Provider call failed") from failure
        if cfg.budget.over:
            raise WorkflowError("LLM token or turn budget exceeded")
        if task_tokens > cfg.task_max_tokens or attempts_used > cfg.task_max_turns:
            if reviewer:
                return _incomplete(
                    store, task, role, "tokens" if task_tokens > cfg.task_max_tokens else "turns"
                )
            raise WorkflowError("LLM token or turn budget exceeded")
        assistant: dict = {"role": "assistant", "content": response.content}
        if response.tool_calls:
            assistant["tool_calls"] = [
                {
                    "id": t.id,
                    "type": "function",
                    "function": {"name": t.name, "arguments": t.arguments},
                }
                for t in response.tool_calls
            ]
        messages.append(assistant)
        if not response.tool_calls:
            messages.append(
                {
                    "role": "user",
                    "content": "Plain-text replies are discarded. Put your document in submit "
                    "(markdown and the other fields), or continue with read, search, source"
                    + (", calculate" if role in CALCULATING_ROLES else "")
                    + (" or check." if reviewer else "."),
                }
            )
        submission = None
        contract_failure = False
        for call in response.tool_calls:
            try:
                args = json.loads(call.arguments)
                if not isinstance(args, dict):
                    raise ValueError("Tool arguments must be a JSON object")
                if call.name == "check" and reviewer:
                    _, problems = _problems(args, workspace, required, covered, accepted_refs)
                    result = {"ok": not problems, "problems": problems}
                elif call.name == "submit":
                    output, problems = _problems(args, workspace, required, covered, accepted_refs)
                    if (
                        output is not None
                        and problems
                        and all(p.startswith(_UNKNOWN_REFS) for p in problems)
                    ):
                        # Unknown refs alone get one correction; then the submission is
                        # accepted and enforce_evidence keeps each finding, marked.
                        ref_rejections += 1
                        if ref_rejections > 1:
                            problems = []
                    expected = (
                        [f["finding_id"] for f in json.loads(workspace["revision_findings"])]
                        if role == "revision" and "revision_findings" in workspace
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
                            and (
                                args.get("question")
                                or args.get("needs_input")
                                or role == "revision"
                            )
                        )
                        or missing_responses
                        or any("revision responses" in p for p in problems)
                        or (
                            role in REVIEW_ROLES
                            and any(not p.startswith(_UNKNOWN_REFS) for p in problems)
                        )
                    )
                    if contract_problem:
                        contract_rejections += 1
                        if (
                            contract_rejections >= _CONTRACT_REJECTIONS
                            and missing_responses
                            and not problems
                        ):
                            output.responses.extend(
                                RevisionDisposition(
                                    finding_id=f,
                                    outcome="not_fixed",
                                    note="no response from reviser",
                                )
                                for f in missing_responses
                            )
                        elif missing_responses:
                            problems.append(
                                "Missing revision responses: " + ", ".join(missing_responses)
                            )
                        if contract_rejections >= _CONTRACT_REJECTIONS and problems:
                            contract_failure = True
                    if submission is not None:
                        problems.append("Only one submit per response is allowed")
                    if problems:
                        result = {
                            "accepted": False,
                            "error": "; ".join(problems),
                            "problems": problems,
                        }
                    else:
                        if output is not None:
                            checked = enforce_evidence(output, accepted_refs, require_ref=reviewer)
                            if checked:
                                store.event("evidence.checked", {"task": task, "findings": checked})
                        submission = output
                        result = {"accepted": True}
                elif call.name == "read" and (earlier := reads_done.get(_read_key(args))):
                    result = {"repeated": f"Same read as call {earlier}; its result is above."}
                elif call.name == "read":
                    reads_done[_read_key(args)] = call.id
                    if "names" in args:
                        result = {
                            "documents": [
                                _read(workspace, covered, {"name": name, "max_lines": _READ_CAP})
                                for name in _list_arg(args, "names")
                            ]
                        }
                    else:
                        result = _read(workspace, covered, args)
                elif call.name == "search":
                    result = _search(workspace, args)
                elif call.name == "source":
                    if "quotes" in args:
                        result = {
                            "quotes": [
                                _quote_or_error(store, workspace, q, accepted_refs)
                                for q in _list_arg(args, "quotes")
                            ]
                        }
                    else:
                        result = _quote(store, workspace, args, accepted_refs)
                elif call.name == "calculate" and role in CALCULATING_ROLES:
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
                    sources = store.sources()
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
                    computed = calculate(request, pack.calculators if pack else LEGACY_CALCULATORS)
                    ref = (
                        "calculation:"
                        + hashlib.sha256(
                            json.dumps(request.model_dump(), sort_keys=True).encode()
                        ).hexdigest()
                    )
                    result = computed.model_dump(mode="json")
                    if result.get("status") == "computed":
                        accepted_refs.add(ref)
                    result["evidence_ref"] = ref
                    store.event(
                        "calculation",
                        {
                            "task": task,
                            "request": request.model_dump(mode="json"),
                            "result": result,
                        },
                    )
                else:
                    raise ValueError("Unknown tool")
            except (ValueError, TypeError, KeyError, ValidationError) as exc:
                result = {"accepted": False, "error": str(exc)}
            logged = result
            if call.name == "read" and "text" in result:
                logged = _digest(result)
            elif call.name == "read" and "documents" in result:
                logged = {"documents": [_digest(d) for d in result["documents"]]}
            store.event(
                "tool.result",
                {"task": task, "tool": call.name, "call_id": call.id, "result": logged},
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )
        if contract_failure:
            if role in REVIEW_ROLES:
                raise ReviewerError("Invalid reviewer submission after two retries")
            raise WorkflowError("Invalid question or revision response after two retries")
        if submission is not None:
            store.event("agent.accepted", {"task": task})
            if closed and submission.needs_input:
                store.event("question.suppressed", {"role": role, "question": submission.question})
                submission = submission.model_copy(
                    update={"needs_input": False, "question": "", "options": []}
                )
            return submission
    if reviewer:
        return _incomplete(store, task, role, "turns")
    raise WorkflowError("Specialist turn allowance exhausted without accepted submission")
