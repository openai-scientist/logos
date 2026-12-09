"""What frames the questions before they are asked, on the record and checked by code.

- **Purpose**: what the answer is for, and later what answer A and answer B each lead to. A and B
  are said once a question exists, not before; when both lead to the same action the question
  carries no information, and the stage says so.
- **Candidates**: an agent proposes at most ``CANDIDATES`` questions; every one stays in the
  denominator of what was considered.
- **Causal sketch**: an effect question draws its causal graph; each arrow rests on a citable
  card or is marked as having no source yet, and the graph has no cycle.
"""

from __future__ import annotations

from typing import Any

from logos_data.record import StudyRecord
from logos_question import cards
from logos_question.objects import CausalSketch, Edge, Purpose, Question

#: The most questions an agent proposes: enough to choose from, too few to try many and keep the
#: one that looks best.
CANDIDATES = 5
SAME_ACTION = "answer A and answer B lead to the same action: the question carries no information"


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def purpose(record: StudyRecord) -> Purpose | None:
    found = list(record.items(Purpose))
    return found[-1] if found else None  # type: ignore[return-value]


def write_purpose(
    record: StudyRecord,
    *,
    use: str,
    by: str,
    if_a: str = "",
    if_b: str = "",
    users: str = "",
    same_action: bool = False,
) -> Purpose:
    """The purpose a person states, with A and B when they can say them; the same words for A and
    B count as the same action."""
    same = same_action or bool(if_a.strip() and _norm(if_a) == _norm(if_b))
    item = Purpose(use=use, users=users, if_a=if_a, if_b=if_b, same_action=same, by=by)
    return record.append(item)  # type: ignore[return-value]


def has_outcomes(record: StudyRecord) -> bool:
    """Whether the researcher said what answer A and answer B each lead to."""
    found = purpose(record)
    return found is not None and bool(found.if_a.strip() and found.if_b.strip())


def write_outcomes(record: StudyRecord, *, if_a: str, if_b: str, by: str) -> Purpose:
    """A and B added to the purpose already stated: a new version, the use kept."""
    found = purpose(record)
    if found is None:
        raise ValueError("say what the answer is for before what answer A and B lead to")
    return write_purpose(record, use=found.use, users=found.users, if_a=if_a, if_b=if_b, by=by)


def warnings(record: StudyRecord) -> list[str]:
    found = purpose(record)
    return [SAME_ACTION] if found is not None and found.same_action else []


def check_candidates(record: StudyRecord, proposed_by: str) -> None:
    """Refuse an agent's question past ``CANDIDATES``; a person may always add one."""
    if not proposed_by.startswith("agent:"):
        return
    first = [
        q
        for q in record.items(Question)
        if not q.based_on and q.proposed_by.startswith("agent:")  # type: ignore[attr-defined]
    ]
    if len(first) >= CANDIDATES:
        raise ValueError(
            f"an agent proposes at most {CANDIDATES} questions: revise one, or let the "
            "researcher choose among them"
        )


def _lineage(record: StudyRecord, question_id: str) -> set[str]:
    """The id of a question and of every version it is based on."""
    parents = {q.id: q.based_on for q in record.items(Question)}
    seen, todo = set(), [question_id]
    while todo:
        if (node := todo.pop()) not in seen:
            seen.add(node)
            todo.extend(parents.get(node, []))
    return seen


def sketch(record: StudyRecord, question_id: str) -> CausalSketch | None:
    """The latest graph drawn for a question or any earlier version of it."""
    ids = _lineage(record, question_id)
    found = [s for s in record.items(CausalSketch) if s.question in ids]  # type: ignore[attr-defined]
    return found[-1] if found else None  # type: ignore[return-value]


def _cycle(edges: list[Edge]) -> bool:
    nodes = {n for e in edges for n in (e.cause, e.effect)}
    out = {n: [e.effect for e in edges if e.cause == n] for n in nodes}
    state: dict[str, int] = {}

    def visit(node: str) -> bool:
        state[node] = 1
        for nxt in out[node]:
            if state.get(nxt) == 1 or (nxt not in state and visit(nxt)):
                return True
        state[node] = 2
        return False

    return any(n not in state and visit(n) for n in nodes)


def draw(
    record: StudyRecord, question: Question, edges: list[Edge | dict[str, Any]], *, by: str
) -> CausalSketch:
    """The causal sketch of an effect question, checked: sources citable, no loop, no cycle."""
    if question.family != "effect":
        raise ValueError(f"a {question.family} question draws no causal graph")
    made = [e if isinstance(e, Edge) else Edge(**e) for e in edges]
    if not made:
        raise ValueError("draw at least one arrow")
    if loops := [f"{e.cause}->{e.effect}" for e in made if e.cause == e.effect]:
        raise ValueError(f"an arrow from a variable to itself: {loops}")
    if _cycle(made):
        raise ValueError("the graph has a cycle: a causal graph is acyclic")
    if bad := cards.uncited(record, [e.source for e in made if e.source]):
        raise ValueError(f"sources are not kept cards with a checked quote: {bad}")
    before = sketch(record, question.id)
    item = CausalSketch(
        question=question.id,
        edges=made,
        by=by,
        version=before.version + 1 if before else 1,
        based_on=[before.id] if before else [],
    )
    return record.append(item)  # type: ignore[return-value]


def unsourced(found: CausalSketch | None) -> list[str]:
    return [] if found is None else [f"{e.cause}->{e.effect}" for e in found.edges if not e.source]
