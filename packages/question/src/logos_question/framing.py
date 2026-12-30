"""What frames the questions before they are asked, on the record and checked by code.

- **Purpose**: what the answer is for and what answer A and answer B each lead to. When both
  lead to the same action the question carries no information, and the stage says so.
- **Candidates**: an agent proposes as many questions as it judges useful; every one stays on the
  record and in the handoff's ``considered``, so the one kept is read against all it was chosen
  from.
- **Causal sketch**: an effect question draws its causal graph; each arrow rests on a citable
  card or is marked as having no source yet, and the graph has no cycle.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from logos_data.record import StudyRecord
from logos_question import cards
from logos_question.objects import CausalSketch, Decision, Edge, Purpose, Question, StudyAnswer

SAME_ACTION = "answer A and answer B lead to the same action: the question carries no information"
#: The stop where the assistant withdraws one of its hypotheses (a duplicate, a draft it no
#: longer holds), with the reason; the hypothesis stays on the record.
HYPOTHESIS_WITHDRAWN = "hypothesis_withdrawn"
#: The stop that says what the answer is for: written with each purpose.
GOAL = "goal"


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def purpose(record: StudyRecord) -> Purpose | None:
    found = list(record.items(Purpose))
    return found[-1] if found else None  # type: ignore[return-value]


def write_purpose(
    record: StudyRecord,
    *,
    use: str,
    if_a: str,
    if_b: str,
    by: str,
    users: str = "",
    same_action: bool = False,
    a_when: Sequence[StudyAnswer] = (),
    b_when: Sequence[StudyAnswer] = (),
    confirmed: bool = True,
) -> Purpose:
    """The purpose a person states; the same words for A and B count as the same action, and
    words nobody said yet (blank) as nothing. The goal is decided with it, so the one on record
    is the one that stands; ``confirmed`` False: the assistant's proposal."""
    held = purpose(record)
    words = "researcher" if confirmed else by  # who wrote them down is on the record beside it
    goals = [d for d in record.items(Decision) if d.stop == GOAL]  # type: ignore[attr-defined]
    said = goals[-1].known if goals else held is not None  # type: ignore[attr-defined]
    if held is not None and said and not confirmed:
        kept = ((held.use, use), (held.if_a, if_a), (held.if_b, if_b))
        if any(was.strip() and _norm(was) != _norm(now) for was, now in kept):
            raise ValueError(f"the researcher stated the goal ({held.use}): your proposal does not "
                             "replace it; ask with question_request_change")  # fmt: skip
        confirmed = True  # what they stated stays theirs; what is added to it is the writer's
        was = held.model_dump()
        added = dict(users=users, if_a=if_a, if_b=if_b, a_when=[*a_when], b_when=[*b_when])
        words = by if any(v and v != was.get(k) for k, v in added.items()) else held.by
    same = same_action or bool(_norm(if_a)) and _norm(if_a) == _norm(if_b)
    item = Purpose(use=use, users=users, if_a=if_a, if_b=if_b, same_action=same,
                   a_when=list(a_when), b_when=list(b_when), by=words)  # fmt: skip
    record.append(item)
    if use.strip():
        record.append(Decision(
            stop=GOAL, subject=GOAL, choice=use, known=confirmed, by=by, based_on=[item.id],
            reason="the researcher said it" if confirmed
            else "nobody confirmed it: the goal the table serves best",
        ))  # fmt: skip
    return item


def warnings(record: StudyRecord) -> list[str]:
    found = purpose(record)
    return [SAME_ACTION] if found is not None and found.same_action else []


def lineage(record: StudyRecord, question_id: str) -> set[str]:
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
    ids = lineage(record, question_id)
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
    made = [e if isinstance(e, Edge) else Edge(**e) for e in edges]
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
