"""interpret: a scientific reading of each main result, after the unseal.

One model call, not an agent, reads each main result with its verdict, grade, flags, limits, every
other specification of the hypothesis, the decisions behind the adjustment, the exploration cards
and the evidence cards of the literature on the same pair. For each result it writes what the
answer rests on (the one or two assumptions that would change it, read both ways, with who made
each and what would settle it), the explanations that are live, strongest first, and those the
records rule out, how big the effect is against the margin the researcher set, how it stands
against what was known, and what would change the conclusion with the next study. A part with
nothing to say is left out with its reason in a word. It also sets each reason the researcher gave
at the lock for an opposite result against the results.

Code checks each part on its own: every reference is the id of a record of the same hypothesis,
every number stands inside a mark of a fact of that hypothesis, and a word that may state a cause
in a claim that is not causal is pointed out. A failed check goes back to the model with the exact
sentence, digit or reference, up to ``REPAIRS`` times. What still fails after the last try is
dropped alone, with a line that says it is not published and why; the parts that pass are
published. A word that may state a cause is a judgment, not a check: it is kept with the word as a
finding to review, since "we cannot tell, because the sample chose itself" states a limit. Code
calls the tool when the exploration is done. No verdict, grade, claim assessment, next step or tier
reads the object ``interpretation``."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from typing import Any, Literal, get_args

from logos_contract.artifacts.story import MARK
from logos_contract.handoff_decisions import ADJUSTMENT_SET, in_force
from logos_contract.handoff_finding import CLAIM_WORDS
from logos_engine import Finish, Tool
from logos_engine.context import RunContext
from logos_engine.decisions import of_workspace
from logos_engine.framing import frame, nonce_for
from logos_engine.harness import (
    VISUALS_HELP,
    Actor,
    CallSpec,
    HarnessRule,
    VisualChoice,
    Workspace,
    keep_visuals,
)
from logos_engine.harness.calls import call, system_of
from logos_engine.harness.rules import violations
from pydantic import BaseModel, Field, ValidationError

from logos_execution import names, programs, rivals
from logos_execution.report.claims import held_claim_of
from logos_execution.report.rivals import finding, name_of
from logos_execution.story import build_story
from logos_execution.tools.acceptance import accepted_ids, open_hypotheses
from logos_execution.workspace import listing, mapping, plan_of, put, snapshot_of, upstream_of

#: The words that state a cause. A reading of a claim that is not causal uses none of them.
CAUSAL_WORDS = re.compile(
    r"\b(caus\w*|driv\w*|drov\w*|determin\w*|produc\w*|trigger\w*|influenc\w*|affect\w*|"
    r"impact\w*|increas\w*|decreas\w*|reduc\w*|rais\w*|improv\w*|because|due to|"
    r"responsible for|lead(?:s|ing)? to|led to|result(?:s|ed|ing)? in)\b",
    re.IGNORECASE,
)
#: The words that state more than a claim that is not supported: the claim word "supported" (not
#: "not supported" or "unsupported") and "confirmed" (not "not confirmed"). Only a claim whose
#: assessment is ``SUPPORTED`` may use them.
SUPPORTED = "supported"
STRONG_WORDS = re.compile(
    rf"(?<!not )(?<!un)\b({re.escape(CLAIM_WORDS[SUPPORTED].lower())}|confirm(?:s|ed|ing)?)\b",
    re.IGNORECASE,
)
#: The same two words in Vietnamese, which the agent writes on a ``vi`` run (the language rule of
#: the agent loop): "ủng hộ" and "xác nhận". No catalog holds the claim words in Vietnamese, so
#: this is the one list. A negated use ("không được ủng hộ", "chưa xác nhận") is not strong.
STRONG_WORDS_VI = re.compile(r"\b(ủng hộ|xác nhận)\b", re.IGNORECASE)
NEGATED_VI = re.compile(r"\b(không|chưa)\s+(được\s+)?(ủng hộ|xác nhận)\b", re.IGNORECASE)


#: A claim of proof says more than any assessment, a supported one included: no reading uses it
#: ("not proven", "no proof" and "chưa chứng minh" negate it).
PROOF_WORDS = re.compile(
    r"(?<!not )(?<!no )(?<!cannot )\b(prov(?:e|es|ed|en|ing)|proof)\b", re.IGNORECASE
)
PROOF_WORDS_VI = re.compile(r"\bchứng minh\b", re.IGNORECASE)
NEGATED_PROOF_VI = re.compile(r"\b(không|chưa)\s+(được\s+)?chứng minh\b", re.IGNORECASE)


def strong_word(text: str, allowed: bool = False) -> str | None:
    """The word of ``text`` that states more than the claim allows, in English or Vietnamese:
    proof, never allowed; supported or confirmed, unless ``allowed``. None when it has none or
    only negates it."""
    text = unicodedata.normalize("NFC", text)
    found = PROOF_WORDS.search(text) or PROOF_WORDS_VI.search(NEGATED_PROOF_VI.sub(" ", text))
    if not found and not allowed:
        found = STRONG_WORDS.search(text) or STRONG_WORDS_VI.search(NEGATED_VI.sub(" ", text))
    return found.group(0) if found else None


#: What a statement of the reading rests on: ``evidence`` is read from the records it cites;
#: ``speculation`` goes beyond them.
Tag = Literal["evidence", "speculation"]
TOOL = "interpret"
KEY = "interpretation"
Kind = Literal[
    "mechanism", "confounding", "measurement_error", "chance", "reverse_causation", "selection"
]
KINDS: tuple[str, ...] = get_args(Kind)
MadeBy = Literal["researcher", "code", "agent", "no_one"]
RESULT, FORK, FLAG, LIMIT, CARD, RIVAL, DECISION, STUDY = (
    "result",
    "fork",
    "flag",
    "limit",
    "card",
    "rival",
    "decision",
    "study",
)
#: The parts of a reading. Each is written or left out with its reason.
ANSWER, RESTS_ON, EXPLANATIONS, SIZE, AGAINST_KNOWN, WOULD_CHANGE = (
    "answer",
    "rests_on",
    "explanations",
    "size",
    "against_known",
    "would_change",
)
PARTS = (ANSWER, RESTS_ON, EXPLANATIONS, SIZE, AGAINST_KNOWN, WOULD_CHANGE)
RULED_OUT = "ruled_out"
#: The most characters of one text of a part.
MAX_CHARS = 500
#: The most characters of the reason a part is left out: a word or a short phrase.
MAX_REASON = 80
#: The most assumptions a reading names: the one or two the conclusion rests on.
MAX_ASSUMPTIONS = 2
CAUSAL = "causal"
#: The most records of one hypothesis the task lists, so that the task stays small.
MAX_RECORDS = 80
#: The tries after the first: a part that still fails after them is dropped alone.
REPAIRS = 2

PROSE = """\
You are the scientist who reads the main results of a locked study after they were opened. Code
computed every number and decided each verdict and grade; you judge what the result means, and code
checks that what you write rests on the records of the run. For each hypothesis of the task you
write a reading. Reason about the result, do not fill boxes: a part with nothing to say is left
out, with the reason in a word in left_out.

The parts of a reading:
- answer: what you would tell the person who asked, who may be new to research, in two or three
  plain sentences: what the data show about their question (with the size and its interval as
  marks), how far that holds, and the one thing that most limits it (for example an adjustment the
  result depends on). A result that cannot settle the question says so and says why. Use no term
  the sentence does not explain.
- rests_on: the one or two assumptions that would change the conclusion if they were wrong (for
  example whether an adjusted column comes before the exposure and the outcome, or is shaped by
  them). For each: who made it (made_by: the researcher, code, the agent, or no_one when nobody
  stated it; the records of the kind decision say who decided the adjustment; code sets it from
  the actor of the records you cite, so cite the record that states the assumption); at least two
  alternatives, each the case and what the result means in that case, citing the specification
  that shows it (the main result, a fork, a test after the unseal); and settles: the observation or
  the researcher's answer that would decide it.
- explanations: the explanations that are live for this result, strongest first, each with what in
  this run speaks for it (support) and against it (against), and the test that would tell it from
  the others. Each carries a tag: evidence when the records it cites show it, speculation when it
  goes beyond them (a mechanism, an implication). The kinds mechanism, confounding,
  measurement_error, chance, reverse_causation and selection are a vocabulary, not a quota.
  ruled_out names, in a line each, a kind the records of
  the run rule out, with the record that does.
- size: how big the effect is in practice, in the practical-scale fact when the task holds one,
  against the margin the researcher set (the fact v.<id>.margin). A fact's unit is its scale: a
  log-odds or other model coefficient is not a change in the outcome column, so name its scale,
  and for a change in the outcome use the average marginal effect fact when the task holds one.
- against_known: the records of the kind study are the evidence cards on the same pair. Say where
  the direction agrees or differs and, where the scale is the same, how the size compares; give a
  candidate reason for a difference. Where the cards cannot be compared, say so.
- would_change: what concrete observation would change the conclusion, and next_study: the next
  study, with the columns or data it needs.

Investigate before you explain. When the records hold a deviating signal (a second computation
that differs, an exploratory lead whose sign the confirmatory result does not share, a fork that
moves the answer, a rival test that leaves an estimate, a limit of the table), name it, say what
in the records speaks for each way it could have come about and what would settle it, and do not
smooth it over. A rival the researcher put forward (put forward by the researcher) is discussed
under its own name, whether or not the result favours it. In would_change, consider which assumption
would most likely have failed if the next study contradicted this reading. A fork
sealed as reported_only or rival_test never bears on the claim (a rival_test is read beside the
rival it answers, with what each explanation predicted); one sealed as adjustment_comparison or
robustness_check does, as its record says.

The task gives, for each hypothesis, its statement, its claim type (the claim the locked plan lets
the text state), the verdict that code decided, the facts you may quote, each with its mark ready to
paste, and the records you may cite. The claim_assessment is what code let the claim state: your
text claims no more. Unless it is supported, never write that the result is supported or
confirmed. Never write "prove", "proof" or "chứng minh": a statistical result is never a proof.
Use previous_findings, when present, to fix the previous answer's blocking checks. Submit a full
reading again. Use left_out only for answer, rests_on, explanations, size, against_known and
would_change.
Answer by calling finish with readings (one for each hypothesis of the task)."""

#: The kinds of rule an answer can break: each problem of the check names the rule it breaks, so
#: the rules the model reads and the check code runs are one list (``RULES``).
READINGS, SHAPE, TEXT, NUMBER, WORDS, REFS, STRENGTH = (
    "readings",
    "shape",
    "text",
    "number",
    "words",
    "refs",
    "strength",
)


@dataclass(frozen=True)
class Found:
    """One problem: the rule it breaks, the unit of the answer it sinks ("" for the whole answer,
    a reading's ``left_out`` for a part neither written nor left out) and the words the model
    reads."""

    rule: str
    unit: str
    text: str


@dataclass(frozen=True)
class Reading:
    """What the rules check: the answer with the task it answers."""

    answer: _Answer
    hypotheses: list[dict[str, Any]]
    records: dict[str, dict[str, dict[str, str]]]
    facts: dict[str, dict[str, Any]]
    #: the names of the table's columns: a digit inside one ("1st sem") is part of a name, not a
    #: number the reading states
    columns: frozenset[str] = frozenset()


def _kind_check(kind: str):
    def check(subject: Reading) -> str | None:
        found = [f.text for f in _found(subject) if f.rule == kind]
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
        "Each part of a reading (answer, rests_on, explanations, size, against_known, "
        "would_change) is either written or named in left_out with its reason in a word or a "
        f"short phrase of at most {MAX_REASON} characters. rests_on names at most "
        f"{MAX_ASSUMPTIONS} assumptions, each "
        "with at least two alternatives. A kind is live once at most, and is not both live and "
        "ruled out.",
        _kind_check(SHAPE),
        "write the part or leave it out with a short reason",
    ),
    HarnessRule(
        f"Each text is plain, not empty and at most {MAX_CHARS} characters.",
        _kind_check(TEXT),
        "write a short plain text",
    ),
    HarnessRule(
        "Each entry cites in refs one or more ids of the records of its own hypothesis in the "
        "task, written exactly as given; an alternative cites the specification that shows it, "
        "and against_known cites the study records it compares. Cite no other id.",
        _kind_check(REFS),
        "cite only ids of the records of that hypothesis",
    ),
    HarnessRule(
        "Write every number as a mark: copy the mark of a fact of that hypothesis from the task, "
        "such as {{v.H1.value}}. Never type a digit yourself, not to round a fact, restate it or "
        "count; a digit may stand only inside a mark or inside an id or a column name from the "
        "task.",
        _kind_check(NUMBER),
        "replace the typed number with the mark of its fact, or drop it",
    ),
    HarnessRule(
        "When the claim type of a hypothesis is not causal, state no cause: say what goes along "
        "with what. Code points out words such as cause, drive, determine, produce, trigger, "
        "influence, affect, impact, increase, decrease, reduce, raise, improve, because, due to, "
        "responsible for, lead to and result in. Rewrite such a word where it states a cause, and "
        'keep it where it states a limit, an assumption or a change that was measured, as in "we '
        'cannot tell, because the sample chose itself".',
        _kind_check(WORDS),
        "rewrite the word if it states a cause; keep it if it states a limit",
    ),
    HarnessRule(
        "State no more than the claim assessment of the hypothesis: unless it is supported, write "
        "neither supported nor confirmed (not supported and not confirmed are fine).",
        _kind_check(STRENGTH),
        "say exploratory, inconclusive or not confirmed, as the assessment does",
    ),
)
#: The call that writes the interpretation. Parts that fail after the repairs are dropped alone;
#: a call that gives no answer leaves the object with no reading and a finding that says why; a
#: provider outage reaches the runner.
CALL = CallSpec(
    "interpretation",
    RULES,
    "the parts that fail are not published and a finding says why",
    optional=False,
)
SYSTEM_PROMPT = system_of(CALL, PROSE)


class _Explanation(BaseModel):
    kind: Kind
    tag: Tag
    statement: str
    support: str
    against: str
    test: str
    refs: list[str]


class _RuledOut(BaseModel):
    kind: Kind
    why: str
    refs: list[str]


class _Alternative(BaseModel):
    case: str
    reading: str
    refs: list[str]


class _Assumption(BaseModel):
    assumption: str
    made_by: MadeBy
    alternatives: list[_Alternative]
    settles: str
    refs: list[str]


class _Part(BaseModel):
    text: str
    refs: list[str]


class _Change(_Part):
    next_study: str


class _Reading(BaseModel):
    hypothesis_id: str
    answer: _Part | None = None
    rests_on: list[_Assumption] = Field(default_factory=list)
    explanations: list[_Explanation] = Field(default_factory=list)
    ruled_out: list[_RuledOut] = Field(default_factory=list)
    size: _Part | None = None
    against_known: _Part | None = None
    would_change: _Change | None = None
    left_out: dict[str, str] = Field(default_factory=dict)


class _Answer(BaseModel):
    readings: list[_Reading]


class NoArgs(BaseModel):
    pass


class InterpretArgs(BaseModel):
    visuals: list[VisualChoice] = Field(
        default_factory=list,
        max_length=12,
        description=f"{VISUALS_HELP} Ids: finding_cards, estimates, effect, verdicts, "
        "diagnostics, robustness_plot, robustness, second_computation, research_tree, "
        "table_one; a second figure of a kind ends in .2.",
    )


# -- what the task shows -------------------------------------------------------------------------


def mains(ws: Workspace) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Each hypothesis of the plan that has a verdict, with the verdict, in plan order."""
    verdicts = {v["experiment_id"]: v for v in listing(ws, "verdicts")}
    return [
        (h, verdicts[h["program"]["experiment_id"]])
        for h in plan_of(ws).hypotheses
        if h["program"]["experiment_id"] in verdicts
    ]


def studies_of(ws: Workspace, base: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """The evidence cards on the pair of each main hypothesis: the cards of the evidence map's
    cell of its claim's exposure and outcome, and the cards that name the hypothesis, each with
    its appraisal and only the effects on that pair."""
    cards = {c.get("card_id"): c for c in base.get("evidence_cards") or [] if isinstance(c, dict)}
    appraisals = {a.get("card_id"): a for a in base.get("appraisals") or [] if isinstance(a, dict)}
    cells = (base.get("evidence_map") or {}).get("cells") or []
    found: dict[str, list[dict[str, Any]]] = {}
    for hypothesis, _ in mains(ws):
        exposure, outcome, *_ = [*str(hypothesis.get("claim_key") or "").split("|"), "", ""]
        ids = {
            cid
            for cell in cells
            if (cell.get("exposure"), cell.get("outcome")) == (exposure, outcome)
            for cid in cell.get("card_ids") or []
        }
        ids |= {
            cid for cid, c in cards.items() if hypothesis["id"] in (c.get("hypothesis_ids") or [])
        }
        own = []
        for cid in sorted(i for i in ids if i in cards):
            card = cards[cid]
            effects = [
                e
                for e in card.get("effects") or []
                if isinstance(e, dict)
                and (e.get("exposure"), e.get("outcome")) == (exposure, outcome)
            ]
            own.append({**card, "effects": effects, "appraisal": appraisals.get(cid) or {}})
        found[hypothesis["id"]] = own
    return found


def _study_facts(card: dict[str, Any]) -> list[tuple[str, Any, str]]:
    """The numbers of a card's effects as facts: key, value, unit."""
    found = []
    for i, effect in enumerate(card["effects"]):
        for field in ("value", "ci_low", "ci_high"):
            if isinstance(effect.get(field), int | float) and not isinstance(effect[field], bool):
                key = f"lit.{card['card_id']}.e{i}.{field}"
                found.append((key, effect[field], str(effect.get("measure") or "")))
    return found


def _study_text(card: dict[str, Any]) -> str:
    appraisal = card["appraisal"]
    design = card.get("design")
    design = design.get("value") if isinstance(design, dict) else design
    parts = [
        f"a study: {card.get('title') or 'untitled'}",
        f"design {design or 'not stated'}",
        f"risk of bias {appraisal.get('risk_of_bias') or 'not appraised'}",
        "population matches"
        if appraisal.get("population_match")
        else "population does not match or is not known to",
    ]
    for i, effect in enumerate(card["effects"]):
        marks = {
            f: f"{{{{lit.{card['card_id']}.e{i}.{f}}}}}"
            for f in ("value", "ci_low", "ci_high")
            if isinstance(effect.get(f), int | float)
        }
        parts.append(
            f"effect e{i}: {effect.get('direction') or 'no'} direction, "
            f"{effect.get('kind') or 'kind not stated'}, measure {effect.get('measure') or 'none'}"
            + (f", value {marks['value']}" if "value" in marks else "")
            + (f" ({marks['ci_low']} to {marks['ci_high']})" if len(marks) == 3 else "")
        )
    if not card["effects"]:
        parts.append("no effect on this pair is extracted")
    return "; ".join(parts)


#: The parts of a program that make it another analysis, other than its covariates.
_PROGRAM_PARTS = (
    "family",
    "outcome",
    "exposure",
    "rows",
    "population",
    "drop_rows",
    "transforms",
    "reference_level",
    "event_level",
    "missing_codes",
    "alpha",
)


def difference_from(main: dict[str, Any] | None, program: dict[str, Any] | None) -> str:
    """What ``program`` changes against the main program, read from the two programs: the
    covariates it keeps, drops and adds, and each other part that differs. A covariate left out is
    one the main program adjusts for, so a result without it says nothing about the covariates it
    keeps."""
    if not main or not program:
        return ""
    base, own = list(main.get("covariates") or []), list(program.get("covariates") or [])
    parts = []
    if set(base) != set(own):
        dropped, added = [c for c in base if c not in own], [c for c in own if c not in base]
        kept = [c for c in own if c in base]
        parts.append(
            f"covariates kept from the main program: {', '.join(kept) or 'none'}; "
            f"dropped: {', '.join(dropped) or 'none'}; added: {', '.join(added) or 'none'}"
        )
    for key in _PROGRAM_PARTS:
        if main.get(key) != program.get(key):
            parts.append(
                f"{key} is {json.dumps(program.get(key))} where the main has "
                f"{json.dumps(main.get(key))}"
            )
    return "; ".join(parts) or "the same covariates and parts as the main program"


def _leave_one_out(hid: str, result: dict[str, Any], main_id: str) -> str | None:
    """The main program refit without each covariate in turn, the others kept, with the facts
    that carry the numbers; None when the result holds no such fit."""
    fits = ((result.get("unmeasured_confounding") or {}).get("without") or {}).get("fits") or []
    lines = []
    for i, fit in enumerate(fits):
        if not isinstance(fit, dict):
            continue
        left = fit.get("left_out") or fit.get("covariate")
        kept = ", ".join(fit.get("kept") or []) or "none"
        if "gap" in fit:
            lines.append(f"without {left} (kept: {kept}): not computed, {fit['gap']}")
            continue
        key = f"v.{hid}.r.{main_id}.without.w{i}"
        lines.append(
            f"without {left} (kept: {kept}): facts {key}.value, {key}.ci_low, {key}.ci_high"
        )
    if not lines:
        return None
    head = "the main program refit with one covariate left out, the others kept: "
    return head + "; ".join(lines)


def records_of(
    ws: Workspace, studies: dict[str, list[dict[str, Any]]] | None = None
) -> dict[str, dict[str, dict[str, str]]]:
    """The records a hypothesis may cite: its id to ``{kind, text}``. The results and forks are
    the programs of the plan that have a result, with their adjustment and verdict; the decisions
    are who chose the adjustment and why; the flags are those code raised; the limits are the
    reasons and notes of the grade; the rivals are the tests code ran against each rival
    explanation of the plan; the studies are the evidence cards on the pair; the cards are the
    exploration candidates of the hypothesis."""
    plan, results = plan_of(ws), mapping(ws, "results")
    grades, flags = mapping(ws, "grades"), mapping(ws, "flags")
    verdicts = {v["experiment_id"]: v.get("verdict") for v in listing(ws, "verdicts")}
    robustness = plan.robustness if isinstance(plan.robustness, dict) else {}
    changes = {
        (fork.get("program") or {}).get("experiment_id"): fork.get("change") or fork.get("name")
        for own in robustness.values()
        if isinstance(own, dict)
        for fork in own.get("forks") or []
        if isinstance(fork, dict)
    }
    # why the design stage made each fork, in its own words
    reasons = {
        (fork.get("program") or {}).get("experiment_id"): fork["reason"]
        for own in robustness.values()
        if isinstance(own, dict)
        for fork in own.get("forks") or []
        if isinstance(fork, dict) and fork.get("reason")
    }
    # what each fork is for, as sealed with the plan and said by whom
    purposes = {
        (fork.get("program") or {}).get("experiment_id"): (
            fork.get("purpose"),
            fork.get("purpose_by"),
        )
        for own in robustness.values()
        if isinstance(own, dict)
        for fork in own.get("forks") or []
        if isinstance(fork, dict) and fork.get("purpose")
    }
    snapshot = snapshot_of(ws)
    found: dict[str, dict[str, dict[str, str]]] = {}
    for hypothesis, verdict in mains(ws):
        hid = hypothesis["id"]
        own = found.setdefault(hid, {})
        for slot in programs.slots(plan, sensitivity=True):
            if slot.hypothesis_id == hid and slot.entry_id in results:
                kind = FORK if slot.kind == programs.FORK else RESULT
                covariates = ", ".join((slot.program or {}).get("covariates") or []) or "none"
                text = f"the {slot.kind} program; adjusted for: {covariates}"
                if kind == FORK and (
                    diff := difference_from(hypothesis.get("program"), slot.program)
                ):
                    text += f"; against the main program: {diff}"
                if change := changes.get(slot.entry_id):
                    text += f"; the plan's words for the change: {change}"
                if purpose := purposes.get(slot.entry_id):
                    text += f"; sealed purpose: {purpose[0]} (stated by {purpose[1] or 'the plan'})"
                if reason := reasons.get(slot.entry_id):
                    text += f"; the design stage's reason: {reason}"
                if said := verdicts.get(slot.entry_id):
                    text += f"; code's verdict: {said}"
                own[slot.entry_id] = {"kind": kind, "text": text}
        main_id = hypothesis["program"]["experiment_id"]
        main_result = results.get(main_id) or {}
        if loo := _leave_one_out(hid, main_result, main_id):
            own[f"{hid}.leave_one_out"] = {"kind": RESULT, "text": loo}
        if second := (main_result.get("second_path") or {}).get("status"):
            own[f"{hid}.second_path"] = {
                "kind": RESULT,
                "text": f"the second independent computation of the main result: {second}",
            }
        for i, line in enumerate(snapshot.table_limits):
            own[f"{hid}.data_limit{i}"] = {"kind": LIMIT, "text": f"a limit of the table: {line}"}
        named = _columns(hypothesis)
        for lead in snapshot.leads:
            if lead.column in named or lead.target in named:
                own[f"{hid}.lead.{lead.id}"] = {
                    "kind": CARD,
                    "text": f"an exploratory lead: {lead.column} relates to {lead.target} on the "
                    f"exploration rows; {lead.why or 'no reason recorded'}",
                    "by": "agent",
                }
        for i, note in enumerate(hypothesis.get("covariate_notes") or []):
            own[f"{hid}.decision{i}"] = {"kind": DECISION, "text": str(note), "by": "code"}
        # the adjustment set in force, with the actor its own record names
        adjusted = in_force(of_workspace(ws, plan.decisions), ADJUSTMENT_SET, hid)
        if adjusted is not None:
            own[f"{hid}.adjustment_set"] = {
                "kind": DECISION,
                "text": f"the adjustment set of the main program, set by the {adjusted.by}: "
                f"{', '.join(adjusted.value or []) or 'no column'}. {adjusted.reason}".strip(),
                "by": adjusted.by,
            }
        decided = (robustness.get(hid) or {}).get("code_decided") or []
        for i, entry in enumerate(d for d in decided if isinstance(d, dict)):
            own[f"{hid}.code{i}"] = {
                "by": "code",
                "kind": DECISION,
                "text": f"code decided: {entry.get('decision')} Why: {entry.get('reason')} "
                f"{entry.get('reopen') or ''}".strip(),
            }
        for name in flags.get(hid) or []:
            own[f"{hid}.{name}"] = {
                "kind": FLAG,
                "text": f"code raised the flag {name}",
                "by": "code",
            }
        grade = grades.get(verdict["experiment_id"]) or {}
        for i, reason in enumerate(grade.get("reasons", [])):
            own[f"{hid}.limit{i}"] = {
                "kind": LIMIT,
                "text": f"a limit that bears on the claim: {reason}",
                "by": "code",
            }
        for i, note in enumerate(grade.get("notes") or []):
            own[f"{hid}.note{i}"] = {
                "kind": LIMIT,
                "text": f"a limit that leaves the claim: {note}",
                "by": "code",
            }
    for entry in listing(ws, rivals.KEY):
        if entry["hypothesis_id"] in found:
            # the author is the record's own ``by``; a rival the record gives no author was named
            # by the agent of the hypothesis stage, and the researcher did not put it forward
            by = entry["rival"].get("by")
            author = f"the {by}" if by else "the agent of the hypothesis stage, not the researcher"
            found[entry["hypothesis_id"]][entry["id"]] = {
                "kind": RIVAL,
                "text": f"the rival {name_of(entry['rival'])}, put forward by {author}; "
                f"its test: {finding(entry)}",
                "by": str(by or "agent"),
            }
    for hid, cards in (studies or {}).items():
        if hid in found:
            for card in cards:
                found[hid][card["card_id"]] = {"kind": STUDY, "text": _study_text(card)}
    for card in mapping(ws, "candidates").get("cards", []):
        if card.get("hypothesis_id") in found:
            found[card["hypothesis_id"]][card["id"]] = {
                "kind": CARD,
                "text": f"a subgroup lead in {card['modifier']}, {card['direction']}: "
                f"{card['statement']}",
            }
    return found


def fact_rows(
    ws: Workspace, studies: dict[str, list[dict[str, Any]]] | None = None
) -> dict[str, dict[str, dict[str, Any]]]:
    """The facts a text of each hypothesis may quote: key to ``{value, unit, source}``. They are
    the facts of the story under ``v.<hid>.`` (the result, every other specification, the margin,
    the E-value) and the effects of the evidence cards on the pair."""
    found: dict[str, dict[str, dict[str, Any]]] = {}
    hids = [h["id"] for h, _ in mains(ws)]
    for fact in build_story(ws).facts:
        parts = fact.key.split(".")
        quotable = parts[0] == "v" and len(parts) >= 3 and parts[-1] != "id"
        if quotable and parts[1] in hids and fact.value is not None:
            found.setdefault(parts[1], {})[fact.key] = {
                "value": fact.value,
                "unit": fact.unit,
                "source": fact.source,
            }
    for hid, cards in (studies or {}).items():
        for card in cards:
            for key, value, unit in _study_facts(card):
                found.setdefault(hid, {})[key] = {
                    "value": value,
                    "unit": unit,
                    "source": f"card:{card['card_id']}",
                }
    return found


def facts_of(
    ws: Workspace, studies: dict[str, list[dict[str, Any]]] | None = None
) -> dict[str, dict[str, Any]]:
    """The value of each fact a text of each hypothesis may quote with a mark."""
    return {
        hid: {key: row["value"] for key, row in rows.items()}
        for hid, rows in fact_rows(ws, studies).items()
    }


def held_mains(ws: Workspace) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """``mains`` with each hypothesis carrying the claim the locked plan lets its text state (its
    claim type, or the plan's ceiling when that is lower), so the task and the check agree."""
    plan = plan_of(ws)
    from logos_execution.handoff import layered_verdicts  # late: handoff reads the finished run

    assessed = {
        v["experiment_id"]: (v.get("assessment") or {}).get("value") for v in layered_verdicts(ws)
    }
    return [
        (
            {
                **h,
                "claim_type": held_claim_of(plan, h),
                "assessment": assessed.get(h["program"]["experiment_id"]),
            },
            v,
        )
        for h, v in mains(ws)
    ]


@dataclass(frozen=True)
class Task:
    """Everything the call reads and the check holds it to, built once."""

    hypotheses: list[tuple[dict[str, Any], dict[str, Any]]]
    records: dict[str, dict[str, dict[str, str]]]
    facts: dict[str, dict[str, dict[str, Any]]]
    columns: frozenset[str] = frozenset()

    def reading(self, answer: _Answer) -> Reading:
        return Reading(
            answer,
            [h for h, _ in self.hypotheses],
            self.records,
            {hid: {k: r["value"] for k, r in rows.items()} for hid, rows in self.facts.items()},
            self.columns,
        )


def task_for(ctx: Any, ws: Workspace) -> Task:
    studies = studies_of(ws, upstream_of(ctx, names.LITERATURE) or {})
    return Task(
        held_mains(ws),
        records_of(ws, studies),
        fact_rows(ws, studies),
        frozenset(
            str(r["column"]) for r in snapshot_of(ws).dictionary if r.get("column") is not None
        ),
    )


def task_of(task: Task, nonce: str) -> dict[str, Any]:
    """What the model reads. Text that came from a model, the data or the literature is framed.
    Each fact comes with its mark ready to paste."""
    hypotheses = []
    for hypothesis, verdict in task.hypotheses:
        hid = hypothesis["id"]
        own = [
            {
                "id": rid,
                "kind": r["kind"],
                "text": frame(r["text"], nonce),
                **({"by": r["by"]} if r.get("by") else {}),
            }
            for rid, r in list(task.records.get(hid, {}).items())[:MAX_RECORDS]
        ]
        hypotheses.append(
            {
                "hypothesis_id": hid,
                "statement": frame(str(hypothesis["statement"]), nonce),
                "claim_type": hypothesis["claim_type"],
                "claim_assessment": hypothesis.get("assessment"),
                "verdict": verdict["verdict"],
                "facts": [
                    {"mark": f"{{{{{key}}}}}", "value": row["value"], "unit": row["unit"]}
                    for key, row in task.facts.get(hid, {}).items()
                ],
                "records": own,
                **({} if any(r["kind"] == STUDY for r in own) else {"studies": "none reached"}),
            }
        )
    return {"hypotheses": hypotheses}


# -- the check -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Unit:
    """One entry of a reading that is checked, published or dropped on its own."""

    name: str  # how the model and the reader find it, such as "H1 explanations[0]"
    part: str
    texts: list[tuple[str, str]]
    refs: list[str]


def _name(hid: str, part: str, i: int | None = None, kind: str = "") -> str:
    """The name of a unit, such as ``H1 explanations[0] (chance)``."""
    return f"{hid} {part}" + (f"[{i}]" if i is not None else "") + (f" ({kind})" if kind else "")


def _units(reading: _Reading) -> list[_Unit]:
    hid = reading.hypothesis_id
    found: list[_Unit] = []
    for i, a in enumerate(reading.rests_on):
        texts = [("assumption", a.assumption), ("settles", a.settles)]
        refs = list(a.refs)
        for j, alt in enumerate(a.alternatives):
            texts += [
                (f"alternative {j} case", alt.case),
                (f"alternative {j} reading", alt.reading),
            ]
            refs += alt.refs
        found.append(_Unit(_name(hid, RESTS_ON, i), RESTS_ON, texts, refs))
    for i, e in enumerate(reading.explanations):
        texts = [
            ("statement", e.statement),
            ("support", e.support),
            ("against", e.against),
            ("test", e.test),
        ]
        found.append(_Unit(_name(hid, EXPLANATIONS, i, e.kind), EXPLANATIONS, texts, e.refs))
    for i, r in enumerate(reading.ruled_out):
        found.append(_Unit(_name(hid, RULED_OUT, i, r.kind), RULED_OUT, [("why", r.why)], r.refs))
    for part in (ANSWER, SIZE, AGAINST_KNOWN):
        if (given := getattr(reading, part)) is not None:
            found.append(_Unit(_name(hid, part), part, [("text", given.text)], given.refs))
    if (change := reading.would_change) is not None:
        texts = [("text", change.text), ("next_study", change.next_study)]
        found.append(_Unit(_name(hid, WOULD_CHANGE), WOULD_CHANGE, texts, change.refs))
    for part, why in reading.left_out.items():
        found.append(_Unit(f"{hid} left_out.{part}", "left_out", [("reason", why)], []))
    return found


_SENTENCE = re.compile(r"(?<=[.!?;])\s+")
_NUMERAL = re.compile(r"\d+(?:[.,]\d+)*")


def _suggest(numeral: str, facts: dict[str, Any]) -> list[str]:
    """The marks of the facts a typed numeral may stand for: same size at the places it shows."""
    try:
        typed = float(numeral.replace(",", ""))
    except ValueError:
        return []
    places = len(numeral.split(".")[1]) if "." in numeral else 0
    return [
        f"{{{{{key}}}}}"
        for key, value in facts.items()
        if isinstance(value, int | float)
        and not isinstance(value, bool)
        and round(abs(value), places) == typed
    ][:3]


def _text_found(
    where: str,
    text: str,
    tokens: Collection[str],
    facts: dict[str, Any],
    causal: bool,
    limit: int = MAX_CHARS,
    strong: bool = False,
) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    if not text.strip():
        found.append((TEXT, f"{where} is empty"))
    if len(text) > limit:
        found.append((TEXT, f"{where} has more than {limit} characters"))
    if unknown := sorted({k for k in MARK.findall(text) if k not in facts}):
        found.append(
            (NUMBER, f"{where} quotes facts that are not in the task: {', '.join(unknown)}")
        )
    for sentence in _SENTENCE.split(text):
        bare = MARK.sub(" ", sentence)
        for known in sorted(tokens, key=len, reverse=True):
            bare = bare.replace(known, " ")
        for numeral in _NUMERAL.findall(bare):
            hint = _suggest(numeral, facts)
            found.append(
                (
                    NUMBER,
                    f'{where}: the sentence "{sentence.strip()[:200]}" holds a number outside a '
                    f"mark ({numeral}); write the mark of its fact"
                    + (f" (perhaps {' or '.join(hint)})" if hint else "")
                    + " or drop the number",
                )
            )
    if word := strong_word(text, strong):
        found.append(
            (
                STRENGTH,
                f"{where} says '{word}', which claims more than the claim assessment "
                "of the hypothesis allows",
            )
        )
    if not causal and (word := CAUSAL_WORDS.search(text)):
        found.append(
            (
                WORDS,
                f"{where} uses '{word.group(0)}', which may state a cause; the claim is not causal",
            )
        )
    return found


def _columns(hypothesis: dict[str, Any]) -> set[str]:
    program = hypothesis.get("program") or {}
    found = {
        str(c) for key in ("exposure", "outcome", "covariates") for c in program.get(key) or []
    }
    for rival in hypothesis.get("rivals") or []:
        found |= {str(c) for c in (rival.get("columns") or []) if isinstance(rival, dict)}
    return found


def _reading_found(
    reading: _Reading,
    hypothesis: dict[str, Any],
    own: dict[str, dict[str, str]],
    facts: dict[str, Any],
    tokens: set[str],
) -> list[Found]:
    hid = reading.hypothesis_id
    causal = hypothesis["claim_type"] == CAUSAL
    strong = hypothesis.get("assessment") == SUPPORTED
    found: list[Found] = []
    shape = f"{hid} left_out"
    for part in PARTS:
        written = bool(getattr(reading, part))
        if not written and part not in reading.left_out:
            found.append(Found(SHAPE, shape, f"{hid}: write {part} or name it in left_out"))
        if written and part in reading.left_out:
            found.append(Found(SHAPE, shape, f"{hid}: {part} is both written and left out"))
    for extra in sorted(set(reading.left_out) - set(PARTS)):
        found.append(Found(SHAPE, shape, f"{hid}: left_out names {extra}, which is not a part"))
    studies = {rid for rid, r in own.items() if r["kind"] == STUDY}
    live: set[str] = set()
    units = _units(reading)
    for unit in units:
        sink = unit.name
        for label, text in unit.texts:
            limit = MAX_REASON if unit.part == "left_out" else MAX_CHARS
            for rule, problem in _text_found(
                f"{unit.name} {label}", text, tokens, facts, causal, limit, strong
            ):
                found.append(Found(rule, sink, problem))
        if unit.part != "left_out":
            if not unit.refs:
                found.append(Found(REFS, sink, f"{unit.name} cites no record"))
            if stray := sorted(set(unit.refs) - set(own)):
                found.append(
                    Found(
                        REFS,
                        sink,
                        f"{unit.name} cites ids that are not records of {hid}: {', '.join(stray)}",
                    )
                )
    for i, a in enumerate(reading.rests_on):
        name = f"{hid} {RESTS_ON}[{i}]"
        if i >= MAX_ASSUMPTIONS:
            found.append(
                Found(SHAPE, name, f"{name}: name only the {MAX_ASSUMPTIONS} that matter most")
            )
        if len(a.alternatives) < 2:
            found.append(Found(SHAPE, name, f"{name}: give at least two alternatives"))
        for j, alt in enumerate(a.alternatives):
            if not alt.refs:
                found.append(Found(REFS, name, f"{name} alternative {j} cites no specification"))
    for i, e in enumerate(reading.explanations):
        if e.kind in live:
            name = f"{hid} {EXPLANATIONS}[{i}] ({e.kind})"
            found.append(Found(SHAPE, name, f"{name}: {e.kind} is live once already"))
        live.add(e.kind)
    for i, r in enumerate(reading.ruled_out):
        if r.kind in live:
            name = f"{hid} {RULED_OUT}[{i}] ({r.kind})"
            found.append(Found(SHAPE, name, f"{name}: {r.kind} is also named live"))
    if (
        reading.against_known is not None
        and studies
        and not set(reading.against_known.refs) & studies
    ):
        name = f"{hid} {AGAINST_KNOWN}"
        found.append(Found(REFS, name, f"{name} cites no study record of {hid}"))
    if reading.against_known is not None and not studies:
        name = f"{hid} {AGAINST_KNOWN}"
        found.append(
            Found(
                REFS,
                name,
                f"{name}: no evidence card on this pair reached the stage; leave the part out "
                "with that reason",
            )
        )
    return found


def _found(subject: Reading) -> list[Found]:
    """What is wrong with an answer, each problem with the rule it breaks and the unit it sinks,
    in the words the model reads when it is sent back."""
    answer, hypotheses, records = subject.answer, subject.hypotheses, subject.records
    found: list[Found] = []
    wanted = [h["id"] for h in hypotheses]
    given = [r.hypothesis_id for r in answer.readings]
    if sorted(given) != sorted(wanted):
        found.append(
            Found(
                READINGS, "", f"give one reading for each of {', '.join(wanted)}; you gave {given}"
            )
        )
    by_id = {h["id"]: h for h in hypotheses}
    every = {i for own in records.values() for i in own}
    every |= set(wanted)
    for reading in answer.readings:
        hypothesis = by_id.get(reading.hypothesis_id)
        if hypothesis is None:
            continue
        tokens = every | _columns(hypothesis) | set(subject.columns)
        found += _reading_found(
            reading,
            hypothesis,
            records.get(reading.hypothesis_id, {}),
            subject.facts.get(reading.hypothesis_id, {}),
            tokens,
        )
    return found


def answer_problems(
    answer: _Answer,
    hypotheses: list[dict[str, Any]],
    records: dict[str, dict[str, dict[str, str]]],
    facts: dict[str, dict[str, Any]],
) -> list[str]:
    """What is wrong with ``answer``, in the words the model reads when it is sent back."""
    return [f.text for f in _found(Reading(answer, hypotheses, records, facts))]


# -- what is published ---------------------------------------------------------------------------


def _quoted(texts: Iterator[str], facts: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    keys = sorted({k for text in texts for k in MARK.findall(text)})
    return [{"key": k, **facts[k]} for k in keys if k in facts]


def _made_by(a: _Assumption, records: dict[str, dict[str, str]]) -> MadeBy:
    """Who made an assumption, from the actor of the records it cites, not from the model's word:
    the assumption's own refs only, not those of its alternatives. The researcher only when every
    cited record that names an actor is theirs; a mix of actors is the agent's composite reading;
    only code's records make it code's. A record with no actor (a result, a study) says nothing.
    When no cited record names an actor the model's word cannot be checked: ``agent`` and
    ``no_one`` stand, and ``researcher`` or ``code`` becomes ``no_one``. The model's own
    ``no_one`` always stands, since it says nobody stated the assumption."""
    if a.made_by == "no_one":
        return "no_one"
    actors = {
        str(by) for ref in set(a.refs) if (by := (records.get(ref) or {}).get("by")) is not None
    }
    if actors == {"researcher"}:
        return "researcher"
    if actors == {"code"}:
        return "code"
    if actors:
        return "agent"
    return "agent" if a.made_by == "agent" else "no_one"


def published(task: Task, answer: _Answer) -> dict[str, Any]:
    """The object: each unit that passed every blocking check, each that did not named in its
    reading's ``not_published`` and in the findings, and each word to review as a finding."""
    found = _found(task.reading(answer))
    sunk: dict[str, list[str]] = {}
    findings: list[str] = []
    review = [f"wording to review: {f.text}" for f in found if f.rule == WORDS]
    for f in found:
        if f.rule != WORDS:
            if f.unit:
                sunk.setdefault(f.unit, []).append(f.text)
            else:
                findings.append(f.text)
    hypotheses = {h["id"] for h, _ in task.hypotheses}
    readings = []
    texts: list[str] = []
    for reading in answer.readings:
        hid = reading.hypothesis_id
        if hid not in hypotheses:
            continue
        shape = sunk.pop(f"{hid} left_out", [])
        # each problem already opens with the hypothesis it names
        findings += [f"{hid} reading: {problem.removeprefix(f'{hid}: ')}" for problem in shape]
        dropped = []
        kept_units = {}
        for unit in _units(reading):
            if problems := sunk.pop(unit.name, []):
                # a reason is published as plain words: a mark it names for the model is no fact
                # of the package, so it is written without its braces
                reason = MARK.sub(lambda m: m.group(1), "; ".join(problems))
                dropped.append({"part": unit.name, "reason": reason})
                findings.append(
                    f"{unit.name} is not published: it still broke code's checks after "
                    f"{REPAIRS} repairs: {reason}"
                )
            else:
                kept_units[unit.name] = unit
                texts += [text for _, text in unit.texts]

        ok = {name.removeprefix(f"{hid} ") for name in kept_units}

        def kept(part: str, i: int | None = None, kind: str = "", ok=frozenset(ok)) -> bool:
            return _name("", part, i, kind).lstrip() in ok

        out: dict[str, Any] = {
            "hypothesis_id": hid,
            "rests_on": [
                {**a.model_dump(mode="json"), "made_by": _made_by(a, task.records.get(hid, {}))}
                for i, a in enumerate(reading.rests_on)
                if kept(RESTS_ON, i)
            ],
            "explanations": [
                e.model_dump(mode="json")
                for i, e in enumerate(reading.explanations)
                if kept(EXPLANATIONS, i, e.kind)
            ],
            "ruled_out": [
                r.model_dump(mode="json")
                for i, r in enumerate(reading.ruled_out)
                if kept(RULED_OUT, i, r.kind)
            ],
            "left_out": {
                part: why
                for part, why in reading.left_out.items()
                if f"{hid} left_out.{part}" in kept_units
            },
            "not_published": dropped,
        }
        for part in (ANSWER, SIZE, AGAINST_KNOWN, WOULD_CHANGE):
            if getattr(reading, part) is not None and kept(part):
                out[part] = getattr(reading, part).model_dump(mode="json")
        readings.append(out)
    findings += [f"{unit}: {'; '.join(problems)}" for unit, problems in sunk.items()]
    every_fact = {k: r for rows in task.facts.values() for k, r in rows.items()}
    return {
        "readings": readings,
        "findings": [*findings, *review],
        "facts": _quoted(iter(texts), every_fact),
    }


def _nothing(findings: list[str]) -> dict[str, Any]:
    return {"readings": [], "findings": findings}


#: A finding about one hypothesis starts with its id.
_HID = re.compile(r"^H\w* ")


def _blocking(interpretation: dict[str, Any]) -> list[str]:
    findings = interpretation.get("findings") or []
    return [finding for finding in findings if not finding.startswith("wording to review")]


#: The parts that replace a held one together: a kind is never both live and ruled out, so the
#: two lists come from the same answer.
_GROUPS = (
    (ANSWER,),
    (RESTS_ON,),
    (EXPLANATIONS, RULED_OUT),
    (SIZE,),
    (AGAINST_KNOWN,),
    (WOULD_CHANGE,),
)


def _dropped(reading: dict[str, Any], group: tuple[str, ...]) -> list[dict[str, Any]]:
    """The entries of ``not_published`` that belong to the parts of ``group``."""
    hid = reading["hypothesis_id"]
    return [
        d
        for d in reading.get("not_published") or []
        if re.split(r"[\[ ]", d["part"].removeprefix(f"{hid} ").removeprefix("left_out."))[0]
        in group
    ]


def _passes(reading: dict[str, Any], group: tuple[str, ...]) -> bool:
    left = reading.get("left_out") or {}
    return not _dropped(reading, group) and all(
        bool(reading.get(part)) != (part in left) for part in group if part in PARTS
    )


def _holds(reading: dict[str, Any], group: tuple[str, ...]) -> bool:
    left = reading.get("left_out") or {}
    return any(reading.get(part) or part in left for part in group)


def _merged(
    task: Task, previous: dict[str, Any], new: dict[str, Any], frozen: set[str]
) -> dict[str, Any]:
    """The held interpretation with each part of ``new`` that passes put in its place. A part
    that fails keeps what was held; the reading of a hypothesis in ``frozen`` stays as it is."""
    old_by = {r["hypothesis_id"]: r for r in previous.get("readings") or []}
    new_by = {r["hypothesis_id"]: r for r in new["readings"]}
    readings: list[dict[str, Any]] = []
    findings: list[str] = []
    review: list[str] = []
    for hypothesis, _ in task.hypotheses:
        hid = hypothesis["id"]
        old = old_by.get(hid)
        fresh = None if hid in frozen else new_by.get(hid)
        if old is None and fresh is None:
            findings.append(f"{hid} reading: no reading is published")
            continue
        out: dict[str, Any] = {
            "hypothesis_id": hid,
            "rests_on": [],
            "explanations": [],
            "ruled_out": [],
            "left_out": {},
            "not_published": [],
        }
        for group in _GROUPS:
            take_new = fresh is not None and (
                _passes(fresh, group) or old is None or not _holds(old, group)
            )
            source, written = (fresh, new) if take_new else (old, previous)
            out |= {part: source[part] for part in group if part in source}
            left = source.get("left_out") or {}
            out["left_out"] |= {part: left[part] for part in group if part in left}
            dropped = _dropped(source, group)
            out["not_published"] += dropped
            findings += [
                f"{d['part']} is not published: it still broke code's checks after "
                f"{REPAIRS} repairs: {d['reason']}"
                for d in dropped
            ]
            for part in group:
                if part not in PARTS:
                    continue
                if out.get(part) and part in out["left_out"]:
                    findings.append(f"{hid} reading: {part} is both written and left out")
                elif not out.get(part) and part not in out["left_out"] and not dropped:
                    findings.append(f"{hid} reading: write {part} or name it in left_out")
            heads = tuple(
                f"wording to review: {hid} {name}{end}"
                for part in group
                for name in (part, f"left_out.{part}")
                for end in (" ", "[")
            )
            review += [f for f in written.get("findings") or [] if f.startswith(heads)]
        readings.append(out)
    quoted = {f["key"]: f for f in [*(previous.get("facts") or []), *(new.get("facts") or [])]}
    used = set(MARK.findall(json.dumps(readings, ensure_ascii=False)))
    return {
        "readings": readings,
        "findings": [*findings, *review],
        "facts": [quoted[key] for key in sorted(used) if key in quoted],
    }


# -- the call ------------------------------------------------------------------------------------


async def interpret(ctx: RunContext, ws: Workspace) -> dict[str, Any]:
    """Write the checked interpretation. A retry replaces only the parts that pass, and never the
    reading of a hypothesis whose claim the researcher accepted."""
    previous = mapping(ws, KEY)
    if not mains(ws):
        stored = _nothing(["no main result has a verdict to interpret"])
        if not previous.get("readings"):
            put(ws, KEY, stored, Actor.agent)
        return {"ok": False, "findings": stored["findings"]}
    task = task_for(ctx, ws)
    nonce = nonce_for(ctx, "interpretation")
    frozen = accepted_ids(ws)
    # one call per hypothesis: a reading of every hypothesis in one answer is long enough that the
    # model is silent past the proxy's limit in front of the provider, and the call fails whole
    pieces = []
    for one in _each(task):
        hid = one.hypotheses[0][0]["id"]
        if hid in frozen and previous.get("readings"):
            continue  # the reading of an accepted claim stays as it is
        pieces.append(await _read(ctx, one, nonce, previous))
    stored = _joined(pieces)
    if not (previous.get("readings") or frozen):
        put(ws, KEY, stored, Actor.agent)
    elif stored["readings"]:
        stored = _merged(task, previous, stored, frozen)
        put(ws, KEY, stored, Actor.agent)
    return {"ok": not _blocking(stored), "findings": stored["findings"]}


def _each(task: Task) -> list[Task]:
    """``task`` cut into one task per hypothesis, each with that hypothesis's records and facts."""
    return [
        Task(
            [pair],
            {hid: task.records.get(hid, {})},
            {hid: task.facts.get(hid, {})},
            task.columns,
        )
        for pair in task.hypotheses
        for hid in [pair[0]["id"]]
    ]


def _joined(pieces: list[dict[str, Any]]) -> dict[str, Any]:
    """The interpretations of single hypotheses as one: readings and findings in order, each fact
    once."""
    facts = {f["key"]: f for piece in pieces for f in piece.get("facts") or []}
    return {
        "readings": [r for piece in pieces for r in piece["readings"]],
        "findings": [f for piece in pieces for f in piece["findings"]],
        **({"facts": list(facts.values())} if facts else {}),
    }


async def _read(
    ctx: RunContext, task: Task, nonce: str, previous: dict[str, Any]
) -> dict[str, Any]:
    """The checked interpretation of the one hypothesis of ``task``, from one model call."""
    hid = task.hypotheses[0][0]["id"]
    request = task_of(task, nonce)
    own = [p for p in _blocking(previous) if not _HID.match(p) or p.startswith(f"{hid} ")]
    if own:
        request["previous_findings"] = [frame(problem, nonce) for problem in own]

    def validate(args: dict[str, Any], trace: Any) -> tuple[_Answer | None, list[str]]:
        """The rules check each try but the last: the last try is kept and each part that still
        fails is dropped alone. A word to review sends a try back only with a blocking problem."""
        try:
            answer = _Answer.model_validate(args)
        except ValidationError as exc:
            return None, [
                f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}"
                for e in exc.errors(include_url=False, include_context=False, include_input=False)
            ]
        if trace.final:
            return answer, []
        subject = task.reading(answer)
        if all(f.rule == WORDS for f in _found(subject)):
            return answer, []
        broken = violations(RULES, subject)
        return None, [f"{text} ({rule.fix})" for rule, text in broken]

    result = await call(
        ctx,
        CALL,
        system=PROSE,
        whole=True,
        role="stage",
        task=json.dumps(request, ensure_ascii=False),
        finish=Finish(_Answer, lambda answer, trace: [], validate=validate),
        repairs=REPAIRS,
    )
    if result is None or result.output is None:
        why = result.reason if result is not None else "the call ran out of time"
        return _nothing([f"{hid} reading: the model gave no interpretation: {why}"])
    return published(task, result.output)


def interpret_tool(ws: Workspace) -> Tool[Any]:
    async def run(ctx: RunContext, args: InterpretArgs) -> dict[str, Any]:
        if ws.get("unseal") is None:
            return {"error": "the results are sealed until request_unseal succeeds"}
        if accepted_ids(ws) and not open_hypotheses(ws):
            return {"error": "the researcher has accepted every claim; keep the interpretation"}
        previous = mapping(ws, KEY)
        if previous.get("readings") and not _blocking(previous):
            return {"error": "the interpretation is written already"}
        written = await interpret(ctx, ws)
        return {**written, **keep_visuals(ws, args.visuals, build_story)}

    return Tool(
        TOOL,
        "Write a scientific reading of each main result: what it rests on, the live "
        "explanations, its size, how it stands against the literature and what would "
        "change it, in one model call checked part by part by code. Call it once the "
        "results are judged and you have read the verdicts, flags, replication and "
        "rival tests. Call it again if its checks left blocking findings: each part that "
        "passes replaces the held one and a part that fails keeps it; the reading of an "
        "accepted claim stays as it is. It changes no verdict, grade or tier.",
        InterpretArgs,
        run,
        mutates=True,
    )
