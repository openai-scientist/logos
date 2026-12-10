"""The nine phases of the question stage (0-8), on the same frame as the data stage's.

Each phase has a goal and exit conditions code checks against the study record; a phase is done
when every condition holds. The stops where a person decides (``Decision.stop``) are exit
conditions, so the stage cannot pass them on an agent's word. Phases 4-6 (theory, threats,
hypotheses) are ``not_applicable`` when no question of the stage holds hypotheses: a describe,
structure or monitor question goes on without one invented for it.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from logos_data.record import StudyRecord
from logos_question import ethics, framing, review, rules
from logos_question.cards import current as current_cards
from logos_question.cards import gap_problems
from logos_question.data_view import DataView
from logos_question.families import HYPOTHESES
from logos_question.feasibility import feasibility, feasible, issues_for
from logos_question.objects import (
    Critique,
    Decision,
    Gap,
    Handed,
    Hypothesis,
    Question,
    QuestionPhaseEntered,
    QuestionPhaseSummary,
    SourceCard,
    Stopped,
)

PHASES = (
    ("frame", "Mục tiêu, domain & đạo đức"),
    ("question", "Loại câu hỏi & đóng khung"),
    ("literature", "Tài liệu"),
    ("gaps", "Gaps"),
    ("theory", "Khung lý thuyết & chuỗi lập luận"),
    ("threats", "Đe dọa & đối thủ"),
    ("hypotheses", "Giả thuyết"),
    ("check", "Khả thi & phản biện"),
    ("handoff", "Người chọn & bàn giao"),
)
GOALS: dict[str, str] = {
    "frame": "Know what the answer is for, what the data is about and what it may touch.",
    "question": "Name the kind of each candidate question and frame it on the data.",
    "literature": "Find, screen and read the studies, every quote checked.",
    "gaps": "Name what the literature has not answered, and which gap is worth the study.",
    "theory": "Choose a theory and state the chain from it to a prediction.",
    "threats": "Name what else could explain the answer, and the rival theories.",
    "hypotheses": "State the hypotheses the questions need, each with how it would be refuted.",
    "check": "Check the questions can be answered and have them critiqued independently.",
    "handoff": "The researcher chooses the question, and the stage hands it on.",
}
#: The stops where a person decides, as ``Decision.stop`` reads them.
GOAL, DOMAIN, ETHICS, GAP, THEORY, RIVALS = "goal", "domain", "ethics", "gap", "theory", "rivals"
PURPOSE_FIT = "purpose_fit"
#: The stop where the researcher says what answer A and answer B of a question lead to, once a
#: question exists. "Tôi không biết" is a valid answer: the agent then offers choices.
DECIDES = "decides"
#: The stop where the researcher reads the candidate questions again against the gap they
#: confirmed: a question proposed before any study was read is a first draft, and the gap is what
#: makes it worth asking. ``choice`` says which questions stand and which were revised.
REFINE = "refine"
#: The stop where the researcher says whether the study touches sensitive data or a vulnerable
#: group: ``choice`` "yes" or "no"; "Tôi không biết" (``known`` False) counts as yes, so the
#: ethics checklist is asked rather than skipped.
SENSITIVE = "sensitive"
EXITS: dict[str, tuple[tuple[str, str], ...]] = {
    "frame": (
        ("goal", "the researcher said what the answer is for"),
        ("domain", "the domain is known, confirmed by a person, or there is no data"),
        ("sensitive", "the researcher said whether the study touches sensitive data"),
        (
            "ethics",
            "the ethics questions about the data are answered (where it comes from, whether a "
            "person can be identified), when the study touches sensitive data",
        ),
    ),
    "question": (
        ("candidates", "the candidate questions are proposed"),
        ("framed", "every candidate stands on the data: roles filled, ceiling not exceeded"),
        (
            "decides",
            "the researcher said what answer A and answer B lead to, or said they do not know",
        ),
    ),
    "literature": (
        ("protocol", "the criteria were written before any study was screened"),
        ("library_screened", "every PDF in the researcher's project library was screened"),
        ("library_guided", "the researcher approved the library-guided search protocol"),
        ("screened", "studies were screened"),
        ("quotes", "every study kept has its quote checked"),
        (
            "appraised",
            "every study kept has its design, risk of bias and fit to this data appraised, "
            "confirmed by a person",
        ),
    ),
    "gaps": (
        ("named", "the gaps are named, each on the studies it cites"),
        ("confirmed", "the researcher confirmed which gap is worth the study"),
        (
            "refined",
            "the researcher read the questions again against the gap and kept or revised them, "
            "and no question changed its meaning since",
        ),
    ),
    "theory": (("chosen", "the researcher chose a theory and stated the mechanism"),),
    "threats": (
        (
            "named",
            "every question of an association, comparison, prediction or effect names its threats",
        ),
        ("sketched", "every effect question draws its causal graph"),
        ("reviewed", "the rivals and the causal diagram are reviewed by a person"),
    ),
    "hypotheses": (("standing", "every question holds the hypotheses its family allows"),),
    "check": (
        (
            "feasible",
            "every candidate question can be answered on the data: its columns, their time "
            "order, its groups and, for a hypothesis stated after looking, unseen rows",
        ),
        ("critique", "the independent critique is done, or no independent model is set"),
    ),
    "handoff": (
        (
            "chosen",
            "the researcher chose the main question, or stopped saying why the data cannot "
            "answer it",
        ),
        ("purpose_fit", "the researcher confirmed the main question serves the current purpose"),
        (
            "ethics",
            "the ethics questions about the question are answered (could it harm a group, does "
            "the claim go beyond the evidence), when the study touches sensitive data",
        ),
        ("handed", "the stage handed it to the design stage"),
    ),
}
#: What the researcher does next when an exit condition is not met, in plain words for someone
#: new to research. Shown beside the condition; the condition's own text stays the rule.
HINTS: dict[tuple[str, str], str] = {
    ("frame", "goal"): "Say what the result of this study will be used for, in one sentence.",
    ("frame", "domain"): "Confirm what the data is about (for example banking, health, "
    "materials), so the search finds the right studies.",
    ("frame", "sensitive"): "Say whether the data holds sensitive information or concerns a "
    "vulnerable group. If you are not sure, say you do not know.",
    ("frame", "ethics"): "Say where the data comes from and whether a person could be "
    "identified; check what the system already sees. A sentence each is enough.",
    ("question", "candidates"): "Let the agent propose a few candidate questions, or add your own.",
    ("question", "decides"): "Now that there is a question: if the answer comes out yes, what "
    "will you do; if no, what will you do differently? The agent shows it on the first question, "
    "you try on the next. If both lead to the same action, the question is not worth asking. You "
    "may say you do not know.",
    ("question", "framed"): "Each question names which column is the outcome and which are the "
    "factors, and asks no more than the data allows (observational data cannot show cause and "
    "effect).",
    ("literature", "protocol"): "Write down how studies are chosen before reading any, so you "
    "do not keep only those that agree with you. You can start from the agent's criteria.",
    ("literature", "library_screened"): "Read every project PDF and keep or set it aside "
    "with a reason.",
    ("literature", "library_guided"): "Review the search criteria and keywords grounded in "
    "the kept PDFs.",
    ("literature", "screened"): "Let the agent search and screen studies against the criteria.",
    ("literature", "quotes"): "Each kept study needs a quote that matches its text word for "
    "word. Paste the full text if the abstract does not hold the passage.",
    ("literature", "appraised"): "Look over the quality rating the agent filled in for each kept "
    "study, fix it if needed, then confirm.",
    ("gaps", "named"): "Name what the studies have not answered yet (a gap), each resting on the "
    "studies you kept.",
    ("gaps", "confirmed"): "Choose the gap you want to study; the agent suggests one.",
    ("gaps", "refined"): "Read your questions again now that you know the gap: does each one aim "
    "at it? Keep it, or revise it. If a question changed its meaning since, check that the "
    "studies and the gap still fit it (search again if not), then confirm once more.",
    ("theory", "chosen"): "Choose the theory that explains why you expect the result; the agent "
    "suggests one.",
    ("threats", "named"): "Name what else could produce the same result: a confounder, how the "
    "sample was chosen, or the effect running the other way; for a prediction, a leak of the "
    "answer into the predictors, an evaluation tuned on its own test rows, or new cases unlike "
    "these.",
    ("threats", "sketched"): "For a cause-and-effect question, draw how the factors affect each "
    "other; the agent can draft it.",
    ("threats", "reviewed"): "Look over the other explanations and the diagram, then accept or "
    "edit them.",
    ("hypotheses", "standing"): "Each question needs the number of hypotheses its kind allows: "
    "one main hypothesis, maybe rivals, each saying what result would prove it wrong.",
    ("check", "feasible"): "A question cannot be answered on this data yet: open its feasibility "
    "list to see what is missing, then change the question or stop and say what data is needed.",
    ("check", "critique"): "Wait for the independent critique, then read its comments.",
    ("handoff", "chosen"): "Choose one main question. If the data cannot answer any, stop and "
    "say why: that is a valid result too.",
    ("handoff", "purpose_fit"): "Compare the chosen question with the purpose, then confirm "
    "whether answering it helps that purpose; revise or stop if it does not.",
    ("handoff", "ethics"): "Now that you have a question: could it harm or stigmatise a group, "
    "and does the conclusion go beyond what the data can show?",
    ("handoff", "handed"): "Hand the question on to the experiment design stage.",
}
FIRST = "frame"
#: The phases a stage of questions with no hypothesis does not need.
FOR_HYPOTHESES = frozenset({"theory", "threats", "hypotheses"})
#: The families whose answer another explanation can stand behind; for a prediction, a score
#: that a leak or a tuned evaluation produced rather than the predictors.
THREATENED = frozenset({"compare", "associate", "predict", "effect"})
CRITIQUE_DONE = ("done", "not_independent")


def latest[T](items: list[T]) -> list[T]:
    """The latest version of each object: those no other one is based on."""
    replaced = {ref for item in items for ref in item.based_on}  # type: ignore[attr-defined]
    return [item for item in items if item.id not in replaced]  # type: ignore[attr-defined]


def current_hypotheses(record: StudyRecord) -> list[Hypothesis]:
    """The latest hypotheses, each with ``question`` the latest version of its question: a new
    version of a question (its threats named, a person's choice, an edit) keeps its hypotheses."""
    questions = list(record.items(Question))
    newer = {b: q.id for q in questions for b in q.based_on}  # type: ignore[attr-defined]

    def now(question_id: str) -> str:
        seen = set()
        while question_id in newer and question_id not in seen:
            seen.add(question_id)
            question_id = newer[question_id]
        return question_id

    return [
        h.model_copy(update={"question": now(h.question)})  # type: ignore[attr-defined]
        for h in latest(list(record.items(Hypothesis)))
    ]


def current_phase(record: StudyRecord) -> str:
    entered = list(record.items(QuestionPhaseEntered))
    return entered[-1].phase if entered else FIRST  # type: ignore[attr-defined]


def _stopped(decisions: list[Decision], stop: str) -> bool:
    return any(d.stop == stop for d in decisions)


def review_bindings(record: StudyRecord, stop: str, subject: str) -> dict[str, str | None]:
    """Bind a person's review to the current objects, never to client-supplied versions."""
    questions: list[Question] = latest(list(record.items(Question)))  # type: ignore[arg-type]
    if stop == PURPOSE_FIT:
        main = [q for q in questions if q.main and q.chosen_by]
        purpose = framing.purpose(record)
        if len(main) != 1 or main[0].id != subject or purpose is None:
            raise ValueError("review the current main question against the current purpose")
        return {"reviewed_question": subject, "reviewed_purpose": purpose.id,
                "reviewed_sketch": None}  # fmt: skip
    if stop == RIVALS:
        found = next((q for q in questions if q.id == subject and q.family in THREATENED), None)
        if found is None or not (found.threats or found.rivals):
            raise ValueError("review the current threats of a named question")
        sketch = framing.sketch(record, subject) if found.family == "effect" else None
        if found.family == "effect" and sketch is None:
            raise ValueError("draw the current causal graph before reviewing its threats")
        return {"reviewed_question": subject, "reviewed_purpose": None,
                "reviewed_sketch": None if sketch is None else sketch.id}  # fmt: skip
    raise ValueError(f"{stop} is not a version-bound review")


def review_choice(stop: str, choice: str) -> bool:
    """The only positive review choices; unknown, changes and delegation stay open."""
    return (stop == RIVALS and choice == "approve") or (
        stop == PURPOSE_FIT and choice == "aligned"
    )


def _review_decision(record: StudyRecord, stop: str, subject: str) -> Decision | None:
    try:
        binding = review_bindings(record, stop, subject)
    except ValueError:
        return None
    matching = [
        d for d in record.items(Decision)
        if d.stop == stop and d.subject == subject
        and d.reviewed_question == binding["reviewed_question"]
        and d.reviewed_purpose == binding["reviewed_purpose"]
        and d.reviewed_sketch == binding["reviewed_sketch"]
        and d.by and not d.by.startswith("agent:")
    ]
    return matching[-1] if matching else None  # type: ignore[return-value]


def review_approved(record: StudyRecord, stop: str, subject: str) -> bool:
    decision = _review_decision(record, stop, subject)
    return bool(
        decision and decision.known and decision.response in ("choose", "answer")
        and review_choice(stop, decision.choice)
    )


def purpose_fit(record: StudyRecord) -> bool:
    questions: list[Question] = latest(list(record.items(Question)))  # type: ignore[arg-type]
    main = [q for q in questions if q.main and q.chosen_by]
    return len(main) == 1 and review_approved(record, PURPOSE_FIT, main[0].id)


def refined(record: StudyRecord) -> bool:
    """Whether the researcher read the questions again against the gap (the ``refine`` stop) after
    the last change of meaning: a new question, or a new version whose text, family, columns,
    population or unit differ. A version that only names threats keeps it."""
    last_refine = last_change = -1
    seen: dict[str, Question] = {}
    for at, item in enumerate(record.items()):
        if isinstance(item, Decision) and item.stop == REFINE:
            last_refine = at
        elif isinstance(item, Question):
            before = [seen[b] for b in item.based_on if b in seen]
            if not before or any(
                getattr(b, f) != getattr(item, f) for b in before for f in rules.MEANING
            ):
                last_change = at
            seen[item.id] = item
    return last_refine > last_change


def sensitive_of(record: StudyRecord) -> bool | None:
    """Whether the study touches sensitive data, as the researcher last said; None when not
    asked yet. Not knowing counts as yes."""
    said = [d for d in record.items(Decision) if d.stop == SENSITIVE]  # type: ignore[attr-defined]
    if not said:
        return None
    last = said[-1]
    return not last.known or not _says_no(last.choice)  # type: ignore[attr-defined]


def used_sensitive(record: StudyRecord, data: DataView | None) -> list[str]:
    """The sensitive columns of ``data`` that a current question uses, by name."""
    if data is None or not data.sensitive:
        return []
    questions: list[Question] = latest(list(record.items(Question)))  # type: ignore[arg-type]
    used = {c for q in questions for cols in q.targets.values() for c in cols}
    return sorted(used & data.sensitive.keys())


def study_sensitive(record: StudyRecord, data: DataView | None) -> bool | None:
    """Whether the study touches sensitive data. With data, code reads it from the columns the
    questions use, so the researcher is not asked about the data again; a yes the researcher
    still gave stands. With no data, it is the researcher's answer at the ``sensitive`` stop."""
    said = sensitive_of(record)
    if data is None or data.version is None:
        return said
    return bool(said) or bool(used_sensitive(record, data))


#: the first word of an answer that says no, in the languages the researcher writes in
_NO = frozenset({"no", "không", "khong", "not", "none"})


def _says_no(choice: str) -> bool:
    """Whether an answer at the ``sensitive`` stop says no: "no", "No, it does not", "Không",
    "Không có dữ liệu nhạy cảm". Anything else, or an empty answer, counts as yes."""
    words = choice.strip().lower().replace(",", " ").replace(".", " ").split()
    return bool(words) and words[0] in _NO


def critique_of(record: StudyRecord) -> Critique | None:
    """The latest critique, None when none ran."""
    found = list(record.items(Critique))
    return found[-1] if found else None  # type: ignore[return-value]


def subjects(record: StudyRecord) -> list[str]:
    """The ids a critique reads: the latest questions and hypotheses."""
    items = latest(list(record.items(Question))) + latest(list(record.items(Hypothesis)))
    return sorted(i.id for i in items)  # type: ignore[attr-defined]


def critique_snapshot(record: StudyRecord) -> dict[str, Any]:
    """Only the record evidence given to the independent critic, in a stable shape."""
    from logos_question import data_view

    data = data_view.read(record)
    purpose = framing.purpose(record)
    return {
        "data": {
            "version": data.version,
            "columns": sorted(data.columns),
            "roles": data.roles,
            "domain": data.domain,
            "domain_known": data.domain_known,
            "looks": len(data.looks),
        },
        "purpose": None if purpose is None else purpose.model_dump(mode="json"),
        "questions": [q.model_dump(mode="json") for q in latest(list(record.items(Question)))],
        "hypotheses": [h.model_dump(mode="json") for h in current_hypotheses(record)],
        "sketches": [
            sketch.model_dump(mode="json")
            for q in latest(list(record.items(Question)))
            if (sketch := framing.sketch(record, q.id)) is not None
        ],
        "sources": [c.model_dump(mode="json") for c in record.items(SourceCard)],
        "gaps": [g.model_dump(mode="json") for g in record.items(Gap)],
        "appraisals": [a.model_dump(mode="json") for a in review.appraisals(record).values()],
    }


def critique_fingerprint(record: StudyRecord) -> str:
    packed = json.dumps(critique_snapshot(record), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(packed.encode()).hexdigest()


def critique_ready(record: StudyRecord) -> bool:
    found = critique_of(record)
    return bool(
        found is not None and found.state == "done" and found.input_sha256
        and sorted(found.on) == subjects(record)
        and found.input_sha256 == critique_fingerprint(record)
    )


def critique_state(record: StudyRecord) -> str | None:
    """``done``, ``not_independent``, ``stale`` (a question or hypothesis changed since) or None."""
    found = critique_of(record)
    if found is None:
        return None
    if sorted(found.on) != subjects(record):
        return "stale"
    if found.input_sha256 and found.input_sha256 != critique_fingerprint(record):
        return "stale"
    return found.state


def stopped_of(record: StudyRecord) -> Stopped | None:
    """The researcher's stop, while no main question is chosen: a choice replaces it."""
    main = [q for q in latest(list(record.items(Question))) if q.main and q.chosen_by]  # type: ignore[attr-defined]
    stops = list(record.items(Stopped))
    return None if main or not stops else stops[-1]  # type: ignore[return-value]


def handed_of(record: StudyRecord) -> Handed | None:
    """The handoff of the current main question (or of the current stop), None when it was not
    handed or changed since."""
    main = [q for q in latest(list(record.items(Question))) if q.main and q.chosen_by]  # type: ignore[attr-defined]
    stop = stopped_of(record)
    subject = main[0].id if main else (stop.id if stop else None)
    found = [h for h in record.items(Handed) if subject and h.question == subject]  # type: ignore[attr-defined]
    return found[-1] if found else None  # type: ignore[return-value]


def _rows(
    record: StudyRecord,
    data: DataView | None,
    *,
    sensitive: bool | None,
    critique: str | None,
    handed: bool,
) -> dict[str, tuple[dict[str, bool], bool, dict[str, Any]]]:
    """Each phase's exit conditions (key -> holds), whether it started, and its counts."""
    questions: list[Question] = latest(list(record.items(Question)))  # type: ignore[arg-type]
    hypotheses = current_hypotheses(record)
    decisions: list[Decision] = list(record.items(Decision))  # type: ignore[arg-type]
    cards = current_cards(record)
    kept = [c for c in cards if c.included]
    gaps = [g for g in record.items(Gap) if not gap_problems(g, record)]  # type: ignore[arg-type]
    unframed = [q for q in questions if rules.question_problems(q, data)]
    threatened = [q for q in questions if q.family in THREATENED]
    causal = [q for q in questions if q.family == "effect"]
    sketches = {q.id: framing.sketch(record, q.id) for q in causal}
    unsettled = [
        q
        for q in questions
        if rules.set_problems(q, hypotheses)
        or any(rules.hypothesis_problems(h, data) for h in hypotheses if h.question == q.id)
    ]
    domain = (
        data is None or data.version is None or data.domain_known or _stopped(decisions, DOMAIN)
    )
    main = [q for q in questions if q.main and q.chosen_by]
    checks = {q.id: feasibility(q, hypotheses, data) for q in questions}
    return {
        "frame": (
            {
                "goal": framing.purpose(record) is not None or _stopped(decisions, GOAL),
                "domain": domain,
                "sensitive": sensitive is not None,
                "ethics": not sensitive or ethics.complete(record),
            },
            True,
            {
                "decisions": len(decisions),
                "purpose": None if (p := framing.purpose(record)) is None else p.model_dump(),
                "warnings": framing.warnings(record),
                "sensitive": sensitive,
                "sensitive_columns": used_sensitive(record, data),
                "ethics": ethics.checklist(record, questions, data),
            },
        ),
        "question": (
            {
                "candidates": bool(questions),
                "framed": bool(questions) and not unframed,
                "decides": framing.has_outcomes(record) or _stopped(decisions, DECIDES),
            },
            bool(questions),
            {"questions": len(questions), "unframed": len(unframed)},
        ),
        "literature": (
            {
                "protocol": review.protocol(record) is not None,
                "library_screened": review.library_screened(record),
                "library_guided": review.library_protocol_ready(record),
                "screened": bool(cards),
                "quotes": all(c.quote_checked for c in kept),
                "appraised": bool(kept) and not review.unappraised(record),
            },
            bool(cards) or review.protocol(record) is not None,
            {
                "screened": len(cards),
                "kept": len(kept),
                "prisma": review.prisma(record),
                "unappraised": review.unappraised(record),
                "library_missing": review.library_missing(record),
            },
        ),
        "gaps": (
            {
                "named": bool(gaps),
                "confirmed": _stopped(decisions, GAP),
                "refined": refined(record),
            },
            bool(gaps),
            {"gaps": len(gaps)},
        ),
        "theory": ({"chosen": _stopped(decisions, THEORY)}, _stopped(decisions, THEORY), {}),
        "threats": (
            {
                "named": all(q.threats or q.rivals for q in threatened),
                "sketched": all(sketches[q.id] is not None for q in causal),
                "reviewed": not threatened or all(
                    review_approved(record, RIVALS, q.id) for q in threatened
                ),
            },
            any(q.threats or q.rivals for q in threatened),
            {
                "threatened": len(threatened),
                "sketches": {k: None if v is None else v.model_dump() for k, v in sketches.items()},
                "unsourced": {k: framing.unsourced(v) for k, v in sketches.items()},
            },
        ),
        "hypotheses": (
            {"standing": bool(questions) and not unsettled},
            bool(hypotheses),
            {"hypotheses": len(hypotheses), "unsettled": len(unsettled)},
        ),
        "check": (
            {
                "feasible": bool(questions)
                and not unframed
                and all(feasible(items) for items in checks.values()),
                "critique": critique in CRITIQUE_DONE,
            },
            critique is not None,
            {
                "critique": critique,
                "critique_ready": critique_ready(record),
                "feasibility": checks,
                "data_issues": {q.id: issues_for(q, hypotheses, data) for q in questions},
                "objections": []
                if critique_of(record) is None
                else [
                    o.model_dump()
                    for o in critique_of(record).objections  # type: ignore[union-attr]
                ],
            },
        ),
        "handoff": (
            {
                "chosen": len(main) == 1 or stopped_of(record) is not None,
                "purpose_fit": stopped_of(record) is not None or purpose_fit(record),
                "ethics": not sensitive or ethics.reviewed(record),
                "handed": handed,
            },
            bool(main) or stopped_of(record) is not None,
            {"chosen": len(main), "stopped": stopped_of(record) is not None,
             "purpose_fit": purpose_fit(record)},  # fmt: skip
        ),
    }


def _state(done: bool, started: bool) -> str:
    return "done" if done else ("in_progress" if started else "not_started")


def progress(record: StudyRecord, data: DataView | None) -> list[dict[str, Any]]:
    """The nine phases, each with its goal, its exit conditions, its state, whether it is the
    current phase and the counts it rests on. Everything is read from the record: whether the
    study is sensitive (read from the columns its questions use, or the researcher's answer when
    there is no data), the state of the independent critique, and
    whether the chosen question was handed to the design stage."""
    rows = _rows(
        record,
        data,
        sensitive=study_sensitive(record, data),
        critique=critique_state(record),
        handed=handed_of(record) is not None,
    )
    questions: list[Question] = latest(list(record.items(Question)))  # type: ignore[arg-type]
    need_hypotheses = any(HYPOTHESES[q.family][1] > 0 for q in questions)
    now = current_phase(record)
    from logos_question import outputs  # outputs reads the phases' own helpers

    review_again = set(outputs.to_review(record))
    out = []
    for number, (key, name) in enumerate(PHASES):
        met, started, counts = rows[key]
        if key in FOR_HYPOTHESES and questions and not need_hypotheses:
            state = "not_applicable"
        else:
            state = _state(all(met.values()), started or key == now)
        out.append(
            {
                "phase": number,
                "key": key,
                "name": name,
                "goal": GOALS[key],
                "state": state,
                "current": key == now,
                "to_review": key in review_again,
                "output": outputs.output(record, data, key),
                "exit": [
                    {"key": k, "text": text, "met": met[k], "hint": HINTS[(key, k)]}
                    for k, text in EXITS[key]
                    if key != "literature" or review.library_files(record)
                    or k not in ("library_screened", "library_guided")
                    if key != "handoff" or framing.purpose(record) is not None
                    or k != "purpose_fit"
                ],
                **counts,
            }
        )
    return out


_NOT_COUNTS = {
    "phase", "key", "name", "goal", "state", "current", "exit", "to_review", "output"
}  # fmt: skip


def _open(phase: dict[str, Any]) -> list[str]:
    if phase["state"] == "not_applicable":
        return []
    return [f"{phase['name']}: {c['text']}" for c in phase["exit"] if not c["met"]]


def phase_change(record: StudyRecord, data: DataView | None, to: str) -> dict[str, Any]:
    """What moving to ``to`` would record, written nowhere: the phase left, the direction, its
    counts and the exit conditions not met (of the phase left and of every phase moved past going
    forward, each to be carried to the handoff as a limitation; none going back)."""
    keys = [k for k, _ in PHASES]
    if to not in keys:
        raise ValueError(f"no phase {to!r}: one of {', '.join(keys)}")
    rows = progress(record, data)
    now = next(p for p in rows if p["current"])
    if to == now["key"]:
        raise ValueError(f"the stage is in phase {to} already")
    back = keys.index(to) < now["phase"]
    passed = [now] if back else rows[now["phase"] : keys.index(to)]
    unmet = [text for p in passed for text in _open(p)]
    return {
        "from": now["key"],
        "to": to,
        "back": back,
        "counts": {k: v for k, v in now.items() if k not in _NOT_COUNTS},
        "output": now["output"],
        "open": unmet,
        "carried": [] if back else unmet,
    }


def change_phase(
    record: StudyRecord,
    data: DataView | None,
    to: str,
    *,
    by: str,
    summary: str,
    reason: str | None = None,
) -> tuple[QuestionPhaseSummary, QuestionPhaseEntered]:
    """Move the stage to ``to``: a summary of the phase left (the words of who moved, with the
    counts and the open conditions code adds), then the phase entered. Going back needs a reason.
    Going forward with exit conditions not met is allowed: each is carried to the handoff as a
    limitation, so no one is forced through a phase and nothing left open is lost."""
    if not summary.strip():
        raise ValueError("a change of phase needs a summary of what was done")
    plan = phase_change(record, data, to)
    reason = (reason or "").strip() or None
    if plan["back"] and reason is None:
        raise ValueError("going back to an earlier phase needs a reason")
    number = record.count(QuestionPhaseEntered)
    done = QuestionPhaseSummary(
        phase=plan["from"],
        text=summary.strip(),
        open=plan["open"],
        carried=plan["carried"],
        counts=plan["counts"],
        output=plan["output"],
        by=by,
        number=number,
    )
    record.append(done)
    entered = QuestionPhaseEntered(
        phase=to, from_phase=plan["from"], reason=reason, by=by, number=number,
        based_on=[done.id],
    )  # fmt: skip
    record.append(entered)
    return done, entered


def summaries(record: StudyRecord) -> list[QuestionPhaseSummary]:
    return list(record.items(QuestionPhaseSummary))  # type: ignore[arg-type]


def carried(record: StudyRecord) -> list[str]:
    """Every exit condition left unmet on a move forward, once each, in order: the limitations
    the handoff carries."""
    return list(dict.fromkeys(t for s in summaries(record) for t in s.carried))
