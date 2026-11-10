"""Code checks on a PI decision. Prompts ask for good decisions; these make bad ones impossible."""

import contextlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

from logos_contract import (
    Claim,
    ConsideredOption,
    ConsultationRequest,
    DirectiveApplied,
    Escalation,
    EvidencePoint,
    IntentKind,
    NoteDraft,
    PIDecision,
)
from logos_contract.case import ITEM_MAX, MAX_OPEN_QUESTIONS
from logos_engine.quotes import MIN_QUOTE_WORDS, normalise_quote
from pydantic import ValidationError

from logos_oversight.request_rules import allowed_for
from logos_oversight.workspace import (
    ArtifactError,
    Workspace,
    is_fix,
)

CHARTER_LISTS = (
    "objectives",
    "scope_in",
    "scope_out",
    "success_criteria",
    "kill_criteria",
    "assumptions",
)
#: The Platform passes at most five hand-off lines to the next stage.
MAX_HANDOFF = 5
MAX_LINE = 480
#: Notes one consultation may add to the lab notebook, written by `write_note` or in `decide`.
MAX_NOTES = 4
MAX_NOTE_CHARS = 600
NOTE_KINDS = ["lesson", "risk", "observation", "question"]
#: A selection holds this many items, or all of them when the stage offers fewer.
MIN_SELECTED = 2
CONFIRMATORY_INTENTS = (IntentKind.test, IntentKind.compare)


class GuardError(ValueError):
    """The model's decision breaks a rule; the message tells the model what to fix."""


@dataclass
class Draft:
    """A checked decision with everything the result reports about it."""

    decision: PIDecision
    rationale: str
    confidence: float | None
    options_considered: list[ConsideredOption] = field(default_factory=list)
    evidence: list[EvidencePoint] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    would_change_my_mind: list[str] = field(default_factory=list)
    escalate: Escalation | None = None
    handoff: list[str] = field(default_factory=list)
    notebook: list[NoteDraft] = field(default_factory=list)
    directives_applied: list[DirectiveApplied] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    brief: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


def _strings(value: Any, limit: int) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(v).strip()[:MAX_LINE] for v in value if str(v).strip()][:limit]


def _models(value: Any, model, limit: int) -> list:
    out = []
    for item in value if isinstance(value, list) else []:
        try:
            out.append(model.model_validate(item))
        except ValidationError:
            continue
    return out[:limit]


def note_problem(kind: Any, text: str) -> str | None:
    """Why a note cannot be stored, as a message that tells the agent what to fix."""
    if kind not in NOTE_KINDS:
        return f"a note's kind must be one of {NOTE_KINDS}"
    if not text.strip():
        return "a note's text must not be empty"
    if len(text) > MAX_NOTE_CHARS:
        return f"a note is at most {MAX_NOTE_CHARS} characters; shorten it ({len(text)} given)"
    return None


def note_limit_message() -> str:
    return f"at most {MAX_NOTES} notes per consultation; keep only what helps later"


def _check_notebook(raw: Any, already: int) -> list[NoteDraft]:
    """Notes guard: every note is stored whole and the consultation's total stays in the limit."""
    if raw in (None, ""):
        return []
    if not isinstance(raw, list):
        raise GuardError("`notebook` must be a list of {kind, text} notes")
    notes: list[NoteDraft] = []
    for item in raw:
        kind = item.get("kind") if isinstance(item, dict) else None
        text = str(item.get("text") or "") if isinstance(item, dict) else ""
        if problem := note_problem(kind, text):
            raise GuardError(f"notebook: {problem}")
        notes.append(NoteDraft(kind=kind, text=text.strip()))
    if already + len(notes) > MAX_NOTES:
        raise GuardError(
            f"notebook: {note_limit_message()} ({already} already written with write_note, "
            f"{len(notes)} in `notebook`)"
        )
    return notes


async def check(
    raw: dict[str, Any], req: ConsultationRequest, ws: Workspace, *, noted: int = 0
) -> Draft:
    decision_raw = raw.get("decision")
    if not isinstance(decision_raw, dict):
        raise GuardError("`decision` must be an object")
    action = decision_raw.get("action")
    allowed = allowed_for(req, action) if isinstance(action, str) else None
    if allowed is None:
        names = ", ".join(a.action for a in req.allowed)
        raise GuardError(f"action {action!r} is not allowed; choose one of: {names}")

    data: dict[str, Any] = {"action": action, "note": decision_raw.get("note")}
    if action == "accept":
        selection = decision_raw.get("selection") or {}
        if allowed.selection_key:
            if not isinstance(selection, dict):
                raise GuardError("selection must be an object")
            chosen = selection.get(allowed.selection_key)
            if not isinstance(chosen, list) or not chosen:
                raise GuardError(f"accept needs a nonempty selection[{allowed.selection_key!r}]")
            chosen = list(dict.fromkeys(str(c) for c in chosen))
            known = set(await ws.current_ids(req.situation.stage_key))
            if len(chosen) < min(MIN_SELECTED, len(known)):
                raise GuardError(
                    f"select at least {MIN_SELECTED} items of {sorted(known)}; the next stage "
                    "works only on the items you choose"
                )
            unknown = [c for c in chosen if known and c not in known]
            if unknown:
                raise GuardError(f"unknown ids {unknown}; choose from {sorted(known)}")
            data["selection"] = {allowed.selection_key: chosen}
        else:
            chosen = []
        blocked = await ws.blocking(req.situation.stage_key)
        if blocked is not None:
            whole, ids = blocked
            risks = _strings(raw.get("handoff"), MAX_HANDOFF)
            if whole and allowed_for(req, "send_back"):
                raise GuardError(
                    "the latest review has a blocking finding on the whole artifact; "
                    "send it back instead of accepting"
                )
            if whole and not risks:
                raise GuardError(
                    "the latest review has a blocking finding on the whole artifact and no "
                    "send-back is allowed, so accept it as a known risk: name each open "
                    "blocking finding id in `handoff`, with how the next stage must control it"
                )
            if refused := [c for c in chosen if c in ids and not _named(c, ids[c], risks)]:
                named = "; ".join(f"{c}: {', '.join(sorted(ids[c]))}" for c in refused)
                raise GuardError(
                    f"{refused} still have blocking review findings ({named}). Select only "
                    "ids without one; or accept one as a known risk with a handoff line "
                    "that names the id and its finding id and says how the next stage "
                    "controls it; or send the stage back when that is allowed"
                )
    elif action == "send_back":
        target = decision_raw.get("target_stage_key")
        if target not in allowed.targets:
            raise GuardError(f"target_stage_key must be one of {allowed.targets}")
        data["target_stage_key"] = target
        if not (data["note"] or "").strip():
            raise GuardError("send_back needs a note that says what must change")
    elif action == "charter":
        charter_raw = decision_raw.get("charter")
        if isinstance(charter_raw, str):  # models sometimes pass the nested object as JSON text
            with contextlib.suppress(ValueError):
                charter_raw = json.loads(charter_raw)
        if not isinstance(charter_raw, dict):
            raise GuardError("`charter` must be an object with the charter's fields")
        data["charter"] = charter_raw
        posture = charter_raw.get("risk_posture")
        if posture == "confirmatory" and req.case.intent.kind not in CONFIRMATORY_INTENTS:
            raise GuardError(
                "risk_posture confirmatory needs the intent `test` or `compare`; this case's "
                f"intent is `{req.case.intent.kind}`, so use exploratory"
            )
        _check_open_questions(req, charter_raw.get("open_questions"))
    elif action == "report" and not (data["note"] or "").strip():
        raise GuardError("report needs the report text in note")

    try:
        decision = PIDecision.model_validate(data)
    except ValidationError as exc:
        error = exc.errors()[0]
        where = ".".join(str(p) for p in error["loc"])
        raise GuardError(f"decision is invalid at {where}: {error['msg']}") from None

    confidence = raw.get("confidence")
    confidence = (
        min(max(float(confidence), 0.0), 1.0) if isinstance(confidence, int | float) else None
    )
    escalate = None
    if isinstance(raw.get("escalate"), dict):
        try:
            escalate = Escalation.model_validate(raw["escalate"])
        except ValidationError:
            raise GuardError("escalate needs a valid reason_code and a message") from None

    rationale = str(raw.get("rationale") or "").strip()
    if not rationale:
        raise GuardError(
            "`rationale` is required: an argument of decide next to `decision`. "
            f"You passed: {', '.join(sorted(raw))}"
        )
    handoff = (
        _strings(raw.get("handoff"), MAX_HANDOFF)
        if action in ("accept", "send_back", "charter")
        else []
    )
    notebook = _check_notebook(raw.get("notebook"), noted)
    options = _models(raw.get("options_considered"), ConsideredOption, 6)
    directives_applied = _models(raw.get("directives_applied"), DirectiveApplied, 60)

    if escalate is None and not await _check_evidence(req, ws, data):
        await _check_actionable(req, ws, action)
    if escalate is None:
        _check_directives(req, directives_applied)
    await _check_subset(req, ws, action, options)
    claims: list[Claim] = []
    if req.kind == "close":
        _check_close(req, data["note"] or "")
        claims = await _check_claims(decision_raw.get("claims"), ws, req.situation.stage_key)

    return Draft(
        decision=decision,
        rationale=rationale,
        confidence=confidence,
        options_considered=options,
        evidence=_models(raw.get("evidence"), EvidencePoint, 20),
        assumptions=_strings(raw.get("assumptions"), 8),
        would_change_my_mind=_strings(raw.get("would_change_my_mind"), 8),
        escalate=escalate,
        handoff=handoff,
        notebook=notebook,
        directives_applied=directives_applied,
        claims=claims,
        brief=str(raw.get("brief") or "").strip()[:1500],
        raw=raw,
    )


def _normalized(text: str) -> str:
    return " ".join(re.sub(r"[\W_]+", " ", text.lower()).split())


def _check_open_questions(req: ConsultationRequest, raw: Any) -> None:
    """Ask guard: only light mode asks, at most MAX_OPEN_QUESTIONS, never one already answered."""
    if not raw:
        return
    if not isinstance(raw, list):
        raise GuardError("`open_questions` must be a list of strings")
    if req.interaction_mode != "light":
        raise GuardError(
            "open_questions is empty in auto mode: nobody answers. Write each inference as a line "
            "in `assumptions` instead"
        )
    if len(raw) > MAX_OPEN_QUESTIONS:
        raise GuardError(
            f"at most {MAX_OPEN_QUESTIONS} open_questions; "
            "keep the ones only the researcher can answer"
        )
    if long := [str(q)[:60] for q in raw if len(str(q)) > ITEM_MAX]:
        raise GuardError(
            f"each open question is at most {ITEM_MAX} characters, so the researcher can answer "
            f"it; shorten {long}"
        )
    answered = {_normalized(c.question) for c in req.case.clarifications}
    if repeated := [q for q in raw if _normalized(str(q)) in answered]:
        raise GuardError(
            f"open_questions {repeated} were already answered in the case's clarifications; use "
            "the answers and do not ask again"
        )


def _token(value: str):
    return re.compile(rf"(?<![\w-]){re.escape(value)}(?![\w-])")


async def _check_actionable(req: ConsultationRequest, ws: Workspace, action: str) -> None:
    """Actionable guard: send_back, rerun or stop need a problem that revising can fix."""
    if req.kind != "stage_outcome" or action not in ("send_back", "rerun", "stop"):
        return
    try:
        findings = await ws.review_findings(req.situation.stage_key)
    except ArtifactError:
        return  # nothing can be verified; the agent already saw the read error
    if any(f.get("severity") == "blocking" and is_fix(f) for f in findings):
        return
    raise GuardError(
        "the open problems cannot be fixed by revising this stage; accept (a subset if needed) "
        "and carry them in `handoff` as known risks, or set `escalate` for the researcher"
    )


def _target(action: Any, target: Any) -> Any:
    """The target of a move: only a send-back has one."""
    return target if action == "send_back" else None


async def _check_evidence(req: ConsultationRequest, ws: Workspace, data: dict[str, Any]) -> bool:
    """Evidence guard: after an evidence stage, a loop-back cites a record and a departure from
    the suggested next step is argued. True when a cited loop-back follows the suggested step:
    the evidence is then the problem it acts on, so it needs no fixable review finding."""
    if req.kind != "stage_outcome":
        return False
    try:
        doc = await ws.evidence_records(req.situation.stage_key)
    except ArtifactError:
        return False  # nothing can be verified; the agent already saw the read error
    ids = [
        str(r["record_id"])
        for r in (doc or {}).get("records") or []
        if isinstance(r, dict) and r.get("record_id")
    ]
    if not ids:
        return False  # no records to cite (for example an unsealed run): the usual guards apply
    action, note = data["action"], (data["note"] or "").strip()
    target = data.get("target_stage_key")
    # A send-back to the stage itself is how a stage outcome runs the stage again.
    if action == "send_back" and target == req.situation.stage_key:
        action, target = "rerun", None
    if action in ("send_back", "rerun") and not any(_token(i).search(note) for i in ids):
        raise GuardError(
            "send_back and rerun after an evidence stage must cite a record_id from the records"
        )
    step = doc.get("next_step")
    if not isinstance(step, dict):
        return action in ("send_back", "rerun")
    if (action, _target(action, target)) != (
        step.get("action"),
        _target(step.get("action"), step.get("target_stage_key")),
    ):
        if not note:
            raise GuardError(
                f"the decision departs from the suggested next step ({step.get('suggestion')}); "
                "say why in note"
            )
        return False  # a departing loop-back also needs a fixable review finding
    return action in ("send_back", "rerun")


RESEARCHER_NOTE = "Researcher's note:"
# Management writes "...: sent the stage back to <stage_key>." on a send-back override.
_SENT_BACK = re.compile(r"sent the stage back to ([\w-]+)")


def _note_target(entry) -> str | None:
    match = _SENT_BACK.search(entry.text)
    return match.group(1) if match else entry.stage_key


def directive_entries(req: ConsultationRequest) -> list:
    """Researcher directives (the whole run), and overrides that carry the researcher's note.

    A send-back note instructs the stage it sent back to, so it applies only to consultations
    on that stage (live risk: a hypothesis note was checked against the experiment plan).
    """
    return [
        e
        for e in req.notebook
        if e.actor == "user"
        and e.entry_id
        and (
            e.kind == "directive"
            or (
                e.kind == "override"
                and RESEARCHER_NOTE in e.text
                and _note_target(e) == req.situation.stage_key
            )
        )
    ]


def _directives(req: ConsultationRequest) -> list[str]:
    return [e.entry_id for e in directive_entries(req)]


def _check_directives(req: ConsultationRequest, given: list[DirectiveApplied]) -> None:
    """Directive guard: every researcher directive is cited with how the decision follows it."""
    if req.kind not in ("charter", "stage_outcome"):
        return
    cited = {d.entry_id for d in given if d.how.strip()}
    if missing := [i for i in _directives(req) if i not in cited]:
        raise GuardError(
            f"researcher directives {missing} are not in `directives_applied`; add "
            "{entry_id, how} for each (how this decision follows it), or set `escalate` if "
            "following it would break integrity"
        )


async def _check_subset(
    req: ConsultationRequest, ws: Workspace, action: str, options: list[ConsideredOption]
) -> None:
    """Subset guard: when part of the stage is sound, rejecting all of it must be argued."""
    accept = allowed_for(req, "accept")
    if req.kind != "stage_outcome" or action == "accept" or not (accept and accept.selection_key):
        return
    try:
        free = await selectable(ws, req.situation.stage_key)
    except ArtifactError:
        return  # nothing can be verified; the agent already saw the read error
    if not free:
        return
    if not any(o.action == "accept" and (o.why_not or "").strip() for o in options):
        raise GuardError(
            "some items are not blocked by the review: `options_considered` must include an "
            "`accept` option (a subset) with `why_not` before you choose another action"
        )


def _check_close(req: ConsultationRequest, note: str) -> None:
    """Close guard: the report names every obligation that is not controlled and every amendment."""
    if missing := [
        o.obligation_id
        for o in req.obligations
        if o.status != "controlled" and not _token(o.obligation_id).search(note)
    ]:
        raise GuardError(
            f"the report must name every open or unresolved obligation by id; missing {missing}. "
            "Add a Limitations section that lists each with what it means for the conclusions. "
            "Name each id separately (R1, R2, R3), not as a range such as R1-R3"
        )
    if missing := [
        a.version
        for a in req.case.amendments
        if not re.search(rf"\b(?:version\s+|v){a.version}\b", note, re.IGNORECASE)
    ]:
        raise GuardError(
            f"the report must list every amendment to the case by version with its reason; "
            f"missing versions {missing}. Write each as `version N: <what changed and why>`"
        )


async def latest_records(ws: Workspace, stage_key: str | None) -> dict:
    """The records of the closing stage's latest attempt; empty when it has none or they cannot
    be read."""
    try:
        return await ws.evidence_records(stage_key) or {}
    except ArtifactError:
        return {}


async def _check_claims(raw: Any, ws: Workspace, stage_key: str | None) -> list[Claim]:
    """Claims guard: every source of a claim names a stored record or card, a quote is the
    abstract's own words, and every primary result of the latest records is claimed.
    Grade and status are set by code later, so the model's values are ignored."""
    if isinstance(raw, str):  # models sometimes pass the nested list as JSON text
        with contextlib.suppress(ValueError):
            raw = json.loads(raw)
    if raw in (None, ""):
        raw = []
    if not isinstance(raw, list):
        raise GuardError("`claims` must be a list of claim objects")
    docs, _ = await ws.all_evidence_records()
    known = {
        str(r["record_id"])
        for doc in docs
        for r in doc.get("records") or []
        if isinstance(r, dict) and r.get("record_id")
    }
    cards = await ws.cards() if any(isinstance(c, dict) and c.get("sources") for c in raw) else {}
    claims: list[Claim] = []
    for item in raw:
        if not isinstance(item, dict):
            raise GuardError("each claim must be an object with claim_id, text, kind and sources")
        try:
            claim = Claim.model_validate({**item, "grade": None, "status": "unsourced"})
        except ValidationError as exc:
            error = exc.errors()[0]
            where = ".".join(str(p) for p in error["loc"])
            raise GuardError(
                f"claim {item.get('claim_id')!r} is invalid at {where}: {error['msg']}"
            ) from None
        if claim.claim_id in {c.claim_id for c in claims}:
            raise GuardError(f"claim ids must be unique; {claim.claim_id} is used twice")
        for source in claim.sources:
            if source.quote is not None and source.kind != "ref":
                raise GuardError(f"claim {claim.claim_id}: only a ref source carries a quote")
            if source.kind == "result" and source.id not in known:
                raise GuardError(f"claim {claim.claim_id} cites an unknown record {source.id}")
            if source.kind == "ref":
                card = cards.get(source.id)
                if card is None:
                    raise GuardError(f"claim {claim.claim_id} cites an unknown card {source.id}")
                quote = normalise_quote(source.quote or "")
                if len(quote.split()) < MIN_QUOTE_WORDS:
                    raise GuardError(
                        f"claim {claim.claim_id}: a quote needs at least {MIN_QUOTE_WORDS} words"
                    )
                if quote not in normalise_quote(str(card.get("abstract") or "")):
                    raise GuardError(
                        f"claim {claim.claim_id}: the quote is not in the abstract of {source.id}"
                    )
        kinds = {s.kind for s in claim.sources}
        if claim.kind == "empirical" and "result" not in kinds:
            raise GuardError(f"empirical claim {claim.claim_id} must cite a result:<record_id>")
        if claim.kind == "literature" and "ref" not in kinds:
            raise GuardError(f"literature claim {claim.claim_id} must cite a ref:<card_id>")
        claims.append(claim)
    cited = {s.id for c in claims for s in c.sources if s.kind == "result"}
    primary = [
        str(r["record_id"])
        for r in (await latest_records(ws, stage_key)).get("records") or []
        if isinstance(r, dict) and r.get("role") == "primary" and r.get("record_id")
    ]
    if missing := [i for i in primary if i not in cited]:
        raise GuardError(
            f"the report must make a claim about every primary result; missing {missing}"
        )
    return claims


async def selectable(ws: Workspace, stage_key: str | None) -> list[str]:
    """Current items of the stage that the latest review does not block."""
    known = await ws.current_ids(stage_key)
    blocked = await ws.blocked(stage_key)
    if blocked is None:
        return known
    whole, ids = blocked
    return [] if whole else [i for i in known if i not in ids]


def _named(hypothesis: str, finding_ids: set[str], lines: list[str]) -> bool:
    """B19: a handoff line names the hypothesis and one of its blocking findings."""

    names, findings = _token(hypothesis), [_token(f) for f in finding_ids]
    return any(names.search(line) and any(f.search(line) for f in findings) for line in lines)
