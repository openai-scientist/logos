"""interpret: the competing explanations of each main result, after the unseal.

One model call, not an agent, reads each main result with its verdict, grade, flags, limits and the
exploration cards, and for each result names the six explanations that could produce it (mechanism,
confounding, measurement error, chance, reverse causation, selection) with the test that tells each
from the others. It also sets each reason the researcher gave at the lock for an opposite result
against the results: matched by a result, not matched, or not testable.

Code checks the answer: every reference is the id of a record of the same hypothesis, no digit
stands outside a mark of a fact of that hypothesis, and a word that may state a cause in a claim
that is not causal is pointed out. A failed check goes back to the model once; what still fails is
kept as a finding and the answer is not stored. A word that may state a cause is a judgment, not a
check: it goes back once with the rest, and a final answer that keeps it is stored with the word as
a finding to review, since "we cannot tell, because the sample chose itself" states a limit. Code
calls the tool when the exploration is done. No verdict, grade, next step or tier reads the object
``interpretation``."""

from __future__ import annotations

import json
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any, Literal, get_args

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.artifacts.story import MARK
from logos_engine import Finish, Tool
from logos_engine.context import RunContext
from logos_engine.framing import frame, nonce_for
from logos_engine.harness import (
    Actor,
    CallSpec,
    CheckResult,
    HarnessRule,
    HarnessTool,
    Workspace,
    current_workspace,
)
from logos_engine.harness.calls import call, system_of
from logos_engine.harness.rules import violations
from pydantic import BaseModel, Field, ValidationError

from logos_execution import programs, rivals
from logos_execution.report.claims import held_claim_of
from logos_execution.report.dominance import CAUSAL_WORDS
from logos_execution.report.rivals import finding, name_of
from logos_execution.story import build_story
from logos_execution.workspace import listing, mapping, plan_of, put

INTERPRET = ActionType(name="execution.interpret", group=ActionGroup.read_compute)
TOOL = "interpret"
KEY = "interpretation"
Kind = Literal[
    "mechanism", "confounding", "measurement_error", "chance", "reverse_causation", "selection"
]
KINDS: tuple[str, ...] = get_args(Kind)
Status = Literal["matched", "not_matched", "not_testable"]
RESULT, FORK, FLAG, LIMIT, CARD, RIVAL = "result", "fork", "flag", "limit", "card", "rival"
#: The most characters of the statement or the test of one explanation.
MAX_CHARS = 400
CAUSAL = "causal"
#: The most records of one hypothesis the task lists, so that the task stays small.
MAX_RECORDS = 60

PROSE = """\
You read the main results of a locked study after they were opened. For each hypothesis of the
task you name the competing explanations of its result and the test that tells each from the
others. The task gives, for each hypothesis, its statement, its claim type (the claim the locked
plan lets the text state: the researcher's claim, or a lower one when the plan's ceiling holds it
down), the verdict and the grade that code decided, the facts you may quote, and the records you
may cite. A record of the kind rival is a rival explanation the plan named, with the test code ran
against it after the unseal: when an explanation is that rival, cite the record and say what the
test shows or why the rows cannot test it. The researcher may also have named reasons for a result
opposite to the prediction: the task lists them as items. Answer by calling finish with readings
(one for each hypothesis of the task) and premortem (one entry for each item of the task, or an
empty list when the task has no items)."""

#: The kinds of rule an answer can break: each problem of the check names the rule it breaks, so
#: the rules the model reads and the check code runs are one list (``RULES``).
READINGS, EXPLANATIONS, TEXT, NUMBER, WORDS, REFS, ITEMS = (
    "readings",
    "explanations",
    "text",
    "number",
    "words",
    "refs",
    "items",
)
Found = tuple[str, str]  # (the kind of rule an answer breaks, what is wrong)


@dataclass(frozen=True)
class Reading:
    """What the rules check: the answer with the task it answers."""

    answer: _Answer
    hypotheses: list[dict[str, Any]]
    records: dict[str, dict[str, dict[str, str]]]
    facts: dict[str, dict[str, Any]]
    items: list[dict[str, Any]]


def _kind_check(kind: str):
    def check(subject: Reading) -> str | None:
        found = [text for rule, text in _found(subject) if rule == kind]
        return "; ".join(found) or None

    check.__qualname__ = f"_kind_check.{kind}"
    return check


RULES = (
    HarnessRule(
        "Give one reading for each hypothesis of the task, with the hypothesis_id as the task "
        "gives it.",
        _kind_check(READINGS),
        "give one reading for each hypothesis of the task",
    ),
    HarnessRule(
        f"A reading has exactly six explanations, one for each of these kinds: {', '.join(KINDS)}.",
        _kind_check(EXPLANATIONS),
        "give exactly one explanation of each kind",
    ),
    HarnessRule(
        "An explanation has a statement (how this explanation alone could produce the result) "
        "and a test (an analysis or a check of the data that would tell this explanation from "
        f"the other five). Each is plain text of at most {MAX_CHARS} characters and is not empty.",
        _kind_check(TEXT),
        "write a short plain statement and a short test",
    ),
    HarnessRule(
        "An explanation has refs: one or more ids of the records of its own hypothesis in the "
        "task (a result, a fork, a flag, a limit, a rival or a card), written exactly as given. "
        "Cite no "
        "other id.",
        _kind_check(REFS),
        "cite only ids of the records of that hypothesis",
    ),
    HarnessRule(
        "Write no number. A digit may stand only inside a mark {{key}} whose key is one of the "
        "facts of that hypothesis in the task, or inside an id from the task. Never type a value "
        "yourself.",
        _kind_check(NUMBER),
        "quote a fact with its mark and type no digit",
    ),
    HarnessRule(
        "When the claim type of a hypothesis is not causal, state no cause: say what goes along "
        "with what. Code points out words such as cause, drive, determine, produce, trigger, "
        "influence, affect, impact, increase, decrease, reduce, raise, improve, because, due to, "
        "responsible for, lead to and result in. Rewrite such a word where it states a cause, and "
        'keep it where it states a limit or a change that was measured, as in "we cannot tell, '
        'because the sample chose itself".',
        _kind_check(WORDS),
        "rewrite the word if it states a cause; keep it if it states a limit",
    ),
    HarnessRule(
        "A premortem entry has item_id (an id of the task), status and refs. The status is "
        "matched when a result of the run bears out the reason (cite that result in refs), "
        "not_matched when the results do not bear it out, and not_testable when the data cannot "
        "test it. Give each item once. Add no other item.",
        _kind_check(ITEMS),
        "give each item once; cite a result of the run for a matched item",
    ),
)
#: The call that writes the interpretation. A call that gives no answer that passes leaves the
#: object with no reading and a finding that says why; a provider outage reaches the runner.
CALL = CallSpec(
    "interpretation",
    RULES,
    "the object holds no reading and a finding says why",
    optional=False,
)
SYSTEM_PROMPT = system_of(CALL, PROSE)


class _Explanation(BaseModel):
    kind: Kind
    statement: str
    test: str
    refs: list[str]


class _Reading(BaseModel):
    hypothesis_id: str
    explanations: list[_Explanation]


class _Mark(BaseModel):
    item_id: str
    status: Status
    refs: list[str] = Field(default_factory=list)


class _Answer(BaseModel):
    readings: list[_Reading]
    premortem: list[_Mark] = Field(default_factory=list)


class NoArgs(BaseModel):
    pass


# -- what the task shows -------------------------------------------------------------------------


def mains(ws: Workspace) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Each hypothesis of the plan that has a verdict, with the verdict, in plan order."""
    verdicts = {v["experiment_id"]: v for v in listing(ws, "verdicts")}
    return [
        (h, verdicts[h["program"]["experiment_id"]])
        for h in plan_of(ws).hypotheses
        if h["program"]["experiment_id"] in verdicts
    ]


def records_of(ws: Workspace) -> dict[str, dict[str, dict[str, str]]]:
    """The records a hypothesis may cite: its id to ``{kind, text}``. The results and forks are
    the programs of the plan that have a result; the flags are those code raised; the limits are
    the reasons of the grade; the rivals are the tests code ran against each rival explanation of
    the plan; the cards are the exploration candidates of the hypothesis."""
    plan, results = plan_of(ws), mapping(ws, "results")
    grades, flags = mapping(ws, "grades"), mapping(ws, "flags")
    found: dict[str, dict[str, dict[str, str]]] = {}
    for hypothesis, verdict in mains(ws):
        hid = hypothesis["id"]
        own = found.setdefault(hid, {})
        for slot in programs.slots(plan, sensitivity=True):
            if slot.hypothesis_id == hid and slot.entry_id in results:
                kind = FORK if slot.kind == programs.FORK else RESULT
                own[slot.entry_id] = {"kind": kind, "text": f"the {slot.kind} program"}
        for name in flags.get(hid) or []:
            own[f"{hid}.{name}"] = {"kind": FLAG, "text": f"code raised the flag {name}"}
        for i, reason in enumerate((grades.get(verdict["experiment_id"]) or {}).get("reasons", [])):
            own[f"{hid}.limit{i}"] = {"kind": LIMIT, "text": str(reason)}
    for entry in listing(ws, rivals.KEY):
        if entry["hypothesis_id"] in found:
            found[entry["hypothesis_id"]][entry["id"]] = {
                "kind": RIVAL,
                "text": f"the rival {name_of(entry['rival'])}; its test: {finding(entry)}",
            }
    for card in mapping(ws, "candidates").get("cards", []):
        if card.get("hypothesis_id") in found:
            found[card["hypothesis_id"]][card["id"]] = {
                "kind": CARD,
                "text": f"a subgroup lead in {card['modifier']}, {card['direction']}: "
                f"{card['statement']}",
            }
    return found


def facts_of(ws: Workspace) -> dict[str, dict[str, Any]]:
    """The facts of the story that a text may quote with a mark, for each hypothesis."""
    found: dict[str, dict[str, Any]] = {}
    for fact in build_story(ws).facts:
        parts = fact.key.split(".")
        if parts[0] == "v" and len(parts) == 3 and parts[2] != "id":
            found.setdefault(parts[1], {})[fact.key] = fact.value
    return found


def held_mains(ws: Workspace) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """``mains`` with each hypothesis carrying the claim the locked plan lets its text state (its
    claim type, or the plan's ceiling when that is lower), so the task and the check agree."""
    plan = plan_of(ws)
    return [({**h, "claim_type": held_claim_of(plan, h)}, v) for h, v in mains(ws)]


def task_of(ws: Workspace, nonce: str) -> dict[str, Any]:
    """What the model reads. Text that came from a model or from the data is framed."""
    records, facts = records_of(ws), facts_of(ws)
    hypotheses = []
    for hypothesis, verdict in held_mains(ws):
        hid = hypothesis["id"]
        own = [
            {"id": rid, "kind": r["kind"], "text": frame(r["text"], nonce)}
            for rid, r in list(records[hid].items())[:MAX_RECORDS]
        ]
        hypotheses.append(
            {
                "hypothesis_id": hid,
                "statement": frame(str(hypothesis["statement"]), nonce),
                "claim_type": hypothesis["claim_type"],
                "verdict": verdict["verdict"],
                "facts": facts.get(hid, {}),
                "records": own,
            }
        )
    return {
        "hypotheses": hypotheses,
        "premortem": [
            {"id": item["id"], "text": frame(item["text"], nonce)} for item in plan_of(ws).premortem
        ],
    }


# -- the check -----------------------------------------------------------------------------------


def _text_found(
    where: str, text: str, ids: Collection[str], keys: Collection[str], causal: bool
) -> list[Found]:
    found: list[Found] = []
    if not text.strip():
        found.append((TEXT, f"{where} is empty"))
    if len(text) > MAX_CHARS:
        found.append((TEXT, f"{where} has more than {MAX_CHARS} characters"))
    if unknown := sorted({k for k in MARK.findall(text) if k not in keys}):
        found.append(
            (NUMBER, f"{where} quotes facts that are not in the task: {', '.join(unknown)}")
        )
    bare = MARK.sub(" ", text)
    for known in sorted(ids, key=len, reverse=True):
        bare = bare.replace(known, " ")
    if any(c.isdigit() for c in bare):
        found.append(
            (NUMBER, f"{where} holds a number outside a mark; numbers come from the facts")
        )
    if not causal and (word := CAUSAL_WORDS.search(text)):
        found.append(
            (
                WORDS,
                f"{where} uses '{word.group(0)}', which may state a cause; the claim is not causal",
            )
        )
    return found


def _found(subject: Reading) -> list[Found]:
    """What is wrong with an answer, each problem with the kind of rule it breaks, in the words
    the model reads when it is sent back."""
    answer, hypotheses, records = subject.answer, subject.hypotheses, subject.records
    found: list[Found] = []
    wanted = [h["id"] for h in hypotheses]
    given = [r.hypothesis_id for r in answer.readings]
    if sorted(given) != sorted(wanted):
        found.append(
            (READINGS, f"give one reading for each of {', '.join(wanted)}; you gave {given}")
        )
    claim = {h["id"]: h["claim_type"] for h in hypotheses}
    every = {i for own in records.values() for i in own}
    every |= set(wanted) | {item["id"] for item in subject.items}
    for reading in answer.readings:
        hid = reading.hypothesis_id
        if hid not in claim:
            continue
        kinds = [e.kind for e in reading.explanations]
        if sorted(kinds) != sorted(KINDS):
            found.append(
                (
                    EXPLANATIONS,
                    f"{hid}: give exactly one explanation of each kind: {', '.join(KINDS)}",
                )
            )
        for e in reading.explanations:
            where = f"{hid} {e.kind}"
            for part, text in (("statement", e.statement), ("test", e.test)):
                found += _text_found(
                    f"{where} {part}", text, every, subject.facts.get(hid, {}), claim[hid] == CAUSAL
                )
            if not e.refs:
                found.append((REFS, f"{where} cites no record"))
            if stray := sorted(set(e.refs) - set(records.get(hid, {}))):
                found.append(
                    (REFS, f"{where} cites ids that are not records of {hid}: {', '.join(stray)}")
                )
    wanted_items = [item["id"] for item in subject.items]
    if sorted(m.item_id for m in answer.premortem) != sorted(wanted_items):
        found.append((ITEMS, f"give one premortem entry for each of {wanted_items}"))
    results = {i for own in records.values() for i, r in own.items() if r["kind"] in (RESULT, FORK)}
    for mark in answer.premortem:
        if stray := sorted(set(mark.refs) - results):
            found.append(
                (
                    ITEMS,
                    f"{mark.item_id} cites ids that are not results of the run: {', '.join(stray)}",
                )
            )
        if mark.status == "matched" and not mark.refs:
            found.append((ITEMS, f"{mark.item_id} is matched but cites no result"))
    return found


def answer_problems(
    answer: _Answer,
    hypotheses: list[dict[str, Any]],
    records: dict[str, dict[str, dict[str, str]]],
    facts: dict[str, dict[str, Any]],
    items: list[dict[str, Any]],
) -> list[str]:
    """What is wrong with ``answer``, in the words the model reads when it is sent back."""
    return [text for _, text in _found(Reading(answer, hypotheses, records, facts, items))]


def _reading_of(ws: Workspace, answer: _Answer) -> Reading:
    return Reading(
        answer,
        [h for h, _ in held_mains(ws)],
        records_of(ws),
        facts_of(ws),
        list(plan_of(ws).premortem),
    )


def _problems(ws: Workspace, answer: _Answer) -> tuple[list[str], list[str]]:
    """The problems that keep the answer out, and the words to review that do not."""
    found = _found(_reading_of(ws, answer))
    return (
        [text for kind, text in found if kind != WORDS],
        [f"wording to review: {text}" for kind, text in found if kind == WORDS],
    )


# -- the call ------------------------------------------------------------------------------------


def _stored(
    ws: Workspace, answer: _Answer | None, findings: list[str], review: Collection[str] = ()
) -> dict[str, Any]:
    """The object: the answer when it passed every check, else no reading and the findings. The
    words to review are findings that keep the answer."""
    text = {item["id"]: item["text"] for item in plan_of(ws).premortem}
    ok = answer is not None and not findings
    if answer is not None and findings:
        findings = [
            "No reading is published: the model's answer still broke code's checks after one "
            "repair, so none of it is kept. What broke: " + "; ".join(findings) + ".",
        ]
    return {
        "readings": [r.model_dump(mode="json") for r in answer.readings] if ok and answer else [],
        "premortem": [
            {
                "item_id": m.item_id,
                "text": text[m.item_id],
                **m.model_dump(mode="json", exclude={"item_id"}),
            }
            for m in answer.premortem
        ]
        if ok and answer
        else [],
        "findings": [*findings, *review],
    }


async def interpret(ctx: RunContext, ws: Workspace) -> dict[str, Any]:
    """Write the object ``interpretation`` once. A failed check is retried once; what still fails
    is a finding, and so is a call that gave no answer."""
    if not mains(ws):
        blocking = ["no main result has a verdict to interpret"]
        stored = _stored(ws, None, blocking)
    else:

        def validate(args: dict[str, Any], trace: Any) -> tuple[_Answer | None, list[str]]:
            """The rules check each try but the last: the last try is kept and its problems become
            the findings."""
            try:
                answer = _Answer.model_validate(args)
            except ValidationError as exc:
                return None, [
                    f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}"
                    for e in exc.errors(
                        include_url=False, include_context=False, include_input=False
                    )
                ]
            if trace.final:
                return answer, []
            broken = violations(RULES, _reading_of(ws, answer))
            return (
                (None, [f"{text} ({rule.fix})" for rule, text in broken])
                if broken
                else (answer, [])
            )

        result = await call(
            ctx,
            CALL,
            system=PROSE,
            whole=True,
            role="stage",
            task=json.dumps(task_of(ws, nonce_for(ctx, "interpretation")), ensure_ascii=False),
            finish=Finish(_Answer, lambda answer, trace: [], validate=validate),
            repairs=1,
        )
        if result is None or result.output is None:
            why = result.reason if result is not None else "the call ran out of time"
            blocking = [f"the model gave no interpretation: {why}"]
            stored = _stored(ws, None, blocking)
        else:
            blocking, review = _problems(ws, result.output)
            stored = _stored(ws, result.output, blocking, review)
    put(ws, KEY, stored, Actor.agent)
    return {"ok": not blocking, "findings": stored["findings"]}


async def _interpret(ctx: RunContext, args: NoArgs) -> dict[str, Any]:
    ws = current_workspace()
    if ws.get("unseal") is None:
        return {"error": "the results are sealed until request_unseal succeeds"}
    if ws.get(KEY) is not None:
        return {"error": "the interpretation is written already"}
    return await interpret(ctx, ws)


# -- the contract item ---------------------------------------------------------------------------


def check_interpretation(ws: Workspace) -> CheckResult:
    if ws.get("unseal") is None:
        return CheckResult(False, "the results are sealed")
    if ws.get(KEY) is None:
        return CheckResult(False, "the interpretation is not written; call interpret")
    return CheckResult(True)


def interpretation_call(ws: Workspace) -> tuple[str, BaseModel] | None:
    """The call that writes the interpretation, once the results are open and it is not written."""
    return None if check_interpretation(ws).ok or ws.get("unseal") is None else (TOOL, NoArgs())


def interpret_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                TOOL,
                "Write the competing explanations of each main result, with the test that tells "
                "each from the others, in one model call checked by code. Code calls it when the "
                "exploration is done; you do not need to. It changes no verdict, grade or tier.",
                NoArgs,
                _interpret,
                mutates=True,
            ),
            INTERPRET.name,
        )
    ]
