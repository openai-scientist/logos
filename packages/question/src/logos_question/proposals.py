"""How a question or a hypothesis comes onto the record, the same for a person (a route) and an
agent (a tool): code sets the ceiling and the look, checks what the data and the cards can carry,
and refuses with the reasons (``ValueError``). A change is a new version based on the old one."""

from __future__ import annotations

from typing import Any, Literal

from logos_data.record import StudyRecord
from logos_question import cards, framing, hypothesis_candidates, review, rules, synthesis
from logos_question.data_view import DataView, evidence_ids
from logos_question.falsification import PAIRS, falsification, pair
from logos_question.families import HYPOTHESES
from logos_question.objects import Decision, EvidenceFinding, Hypothesis, Question
from logos_question.phases import THREATENED, current_hypotheses, latest

SelectionLevel = Literal["working", "primary"]


def questions(record: StudyRecord) -> list[Question]:
    return latest(list(record.items(Question)))  # type: ignore[arg-type]


def hypotheses(record: StudyRecord) -> list[Hypothesis]:
    return current_hypotheses(record)


def find(record: StudyRecord, question_id: str) -> Question:
    current = questions(record)
    for item in current:
        if item.id == question_id:
            return item
    by_id = {q.id: q for q in record.items(Question)}
    for item in current:
        prior = item
        while prior.based_on and prior.based_on[0] in by_id:
            prior = by_id[prior.based_on[0]]
            if prior.id == question_id:
                raise ValueError(
                    f"{question_id} is an earlier version: the latest version of this "
                    f"question is {item.id}, use that id"
                )
    raise ValueError(f"no question {question_id}: name the latest version of a question")


def find_for_deferral(record: StudyRecord, question_id: str) -> Question:
    """Resolve an unchanged predecessor when only the choice created a new version."""
    current = next((q for q in questions(record) if q.main and q.chosen_by), None)
    if current is None:
        raise ValueError("Choose a primary question before deferring its hypothesis.")
    if current.id == question_id:
        return current
    by_id = {q.id: q for q in record.items(Question)}
    old = by_id.get(question_id)
    prior = current
    while prior.based_on and prior.based_on[0] in by_id:
        prior = by_id[prior.based_on[0]]
        if prior.id == question_id:
            changed_by_choice = {"id", "version", "based_on", "main", "chosen_by", "source"}
            if old.model_dump(exclude=changed_by_choice) == current.model_dump(
                exclude=changed_by_choice
            ):
                return current
            break
    raise ValueError("Use the current primary question for this decision.")


def working_question(record: StudyRecord) -> Question | None:
    chosen = next(
        (
            d
            for d in reversed(list(record.items(Decision)))
            if d.stop == "choose" and d.choice == "working"
        ),
        None,
    )
    if chosen is None:
        return None
    by_id = {q.id: q for q in record.items(Question)}
    original = by_id.get(chosen.subject)
    if original is None:
        return None
    meaning = {"text", "family", "targets", "population", "unit"}
    for current in questions(record):
        parent = current
        while parent.id != original.id and parent.based_on and parent.based_on[0] in by_id:
            parent = by_id[parent.based_on[0]]
        if parent.id == original.id and current.model_dump(include=meaning) == original.model_dump(
            include=meaning
        ):
            return current
    return None


def choose(
    record: StudyRecord,
    data: DataView | None,
    question_id: str,
    *,
    by: str,
    reason: str,
    level: SelectionLevel = "primary",
    approval_key: str = "",
) -> Question:
    chosen = find(record, question_id)
    if level == "primary":
        for candidate in questions(record):
            if candidate.main and candidate.id != chosen.id:
                revise_question(record, data, candidate.id, main=False, chosen_by=None)
        if not chosen.main or not chosen.chosen_by:
            source = "proposal_kept" if chosen.source == "agent" else chosen.source
            chosen = revise_question(
                record,
                data,
                chosen.id,
                main=True,
                chosen_by=by,
                source=source,
            )
    record.append(
        Decision(
            stop="choose",
            subject=chosen.id,
            choice="main" if level == "primary" else "working",
            reason=reason,
            by=by,
            approval_key=approval_key,
            based_on=(*review.corpus_basis(record), *(gap.id for gap in synthesis.gaps(record)))
            if level == "primary"
            else [],
        )
    )
    return chosen


def _framed(fields: dict[str, Any], data: DataView | None) -> Question:
    claim, reasons = rules.ceiling(fields["family"], data)
    question = Question(**{**fields, "ceiling": claim, "ceiling_reasons": reasons})
    if problems := rules.question_problems(question, data):
        raise ValueError("; ".join(problems))
    return question


def new_question(record: StudyRecord, data: DataView | None, **fields: Any) -> Question:
    """A question proposed by ``fields["proposed_by"]``, its ceiling set by code."""
    return record.append(_framed(fields, data))  # type: ignore[return-value]


def revise_question(
    record: StudyRecord, data: DataView | None, question_id: str, **changes: Any
) -> Question:
    """A new version of a question with ``changes``; its ceiling is set again. A person's edit of
    an agent's words makes it ``researcher_edited``; a change of meaning loses the choice."""
    old = find(record, question_id)
    fields = old.model_dump(exclude={"id", "version", "based_on", "ceiling", "ceiling_reasons"})
    fields.update(changes)
    if "chosen_by" not in changes and set(changes) & set(rules.MEANING):
        fields["chosen_by"], fields["main"] = None, False
    fields.update(version=old.version + 1, based_on=[old.id])
    return record.append(_framed(fields, data))  # type: ignore[return-value]


def correct(
    record: StudyRecord,
    data: DataView | None,
    question_id: str,
    *,
    by: str,
    reason: str,
    approval_key: str = "",
    **changes: Any,
) -> Question:
    """The chosen question with its words or scope corrected, as a person approved: it stays the
    one chosen, and the hypotheses and candidates built on it go on with it."""
    old = find(record, question_id)
    if not (old.main and old.chosen_by):
        raise ValueError("Correct the chosen main question; propose another one otherwise.")
    changed = {k: v for k, v in changes.items() if v and v != getattr(old, k)}
    if not changed:
        raise ValueError("Change at least one field of the question.")
    made = revise_question(
        record, data, old.id, **changed, main=True, chosen_by=old.chosen_by, source=old.source
    )
    record.append(
        Decision(
            stop=rules.MEANING_CHANGE,
            subject=old.id,
            choice="corrected",
            by=by,
            reason=reason,
            approval_key=approval_key,
            based_on=[made.id],
        )
    )
    return made


def name_threats(
    record: StudyRecord,
    data: DataView | None,
    question_id: str,
    threats: list[str],
    rivals: list[str],
) -> Question:
    """What else could explain the answer of a question (``threats``) and the rival theories."""
    question = find(record, question_id)
    if question.family not in THREATENED:
        raise ValueError(f"a {question.family} question has no rival explanation to name")
    if not threats and not rivals:
        raise ValueError("name at least one threat or rival")
    return revise_question(record, data, question_id, threats=threats, rivals=rivals)


def _grown_from(
    record: StudyRecord, question_id: str, candidate_id: str, fields: dict[str, Any]
) -> dict[str, Any]:
    """The fields of a hypothesis grown from one of the question's exploratory candidates: what
    the writer leaves out is taken from the candidate, and what the candidate cannot give (a
    general theory, a predicted direction) is said in the hypothesis's limits, not invented."""
    found = {c["id"]: c for c in hypothesis_candidates.view(record, question_id)}.get(candidate_id)
    if found is None:
        raise ValueError(
            f"{candidate_id} is not a current exploratory candidate of this question: "
            "read them with the question's candidates"
        )
    fields = dict(fields)
    limits = list(fields.get("limits") or [])
    fields["statement"] = str(fields.get("statement") or "").strip() or found["statement"]
    chain = fields.get("chain") or {}
    chain = chain.model_dump() if hasattr(chain, "model_dump") else dict(chain)
    chain["mechanism"] = str(chain.get("mechanism") or "").strip() or found["mechanism"]
    if not str(chain.get("theory") or "").strip():
        limits.append(
            "no general theory is stated: the hypothesis grows from an exploratory candidate"
        )
    fields["chain"] = chain
    if not fields.get("grounds"):
        data = evidence_ids(record)
        fields["grounds"] = [
            r for r in found.get("refs") or [] if r in data or not cards.uncited(record, [r])
        ]
    if not fields["grounds"] and not chain.get("theory_grounds"):
        limits.append("no kept study with a checked quote and no data evidence grounds it yet")
    if not fields.get("columns") and found.get("columns"):
        fields["columns"] = found["columns"]
    if not fields.get("prediction") and not fields.get("refuted_if"):
        fields["refuted_if"] = f"Refuted if this is not observed: {found['expected_observation']}"
        limits.append(
            "it predicts no direction: what would refute it is the candidate's expected observation"
        )
    fields["limits"] = limits
    fields["based_on"] = list(dict.fromkeys([*fields.get("based_on", []), candidate_id]))
    return fields


def withdraw_hypothesis(record: StudyRecord, hypothesis_id: str, reason: str, by: str) -> Decision:
    """Withdraw one of the current hypotheses (a duplicate, a draft no longer held), with the
    reason; it stays on the record and leaves the current set."""
    held = {h.id for h in hypotheses(record)}
    if hypothesis_id not in held:
        raise ValueError(f"{hypothesis_id} is not a current hypothesis: one of {sorted(held)}")
    if not reason.strip():
        raise ValueError("say why the hypothesis is withdrawn (reason)")
    return record.append(  # type: ignore[return-value]
        Decision(
            stop=framing.HYPOTHESIS_WITHDRAWN,
            subject=hypothesis_id,
            choice="withdrawn",
            reason=reason,
            by=by,
        )
    )


def new_hypothesis(
    record: StudyRecord, data: DataView | None, *, question_id: str, **fields: Any
) -> Hypothesis:
    """A hypothesis of a question: code computes its look from the ledger, checks its grounds and
    the sources of its theory are cards that may be cited and that its question's family takes one
    more. With a ``prediction`` on the pair of its family, code writes ``refuted_if``, its zone and
    unit, so no one words the refutation to fit; without one, the writer states it.
    ``replaces``: the id of a current hypothesis of the question this one is a new version of."""
    question = find(record, question_id)
    most = HYPOTHESES[question.family][1]
    held = [h for h in hypotheses(record) if h.question == question_id]
    replaced = None
    if replaces := fields.pop("replaces", None):
        replaced = next((h for h in held if h.id == replaces), None)
        if replaced is None:
            raise ValueError(
                f"{replaces} is not a current hypothesis of {question_id}: "
                f"replace one of {[h.id for h in held]}"
            )
        held = [h for h in held if h.id != replaces]
    if len(held) >= most:
        raise ValueError(
            f"a {question.family} question holds at most {most} hypotheses: "
            f"revise one of {[h.id for h in held]} with replaces instead of adding another"
        )
    if candidate := fields.pop("candidate", None):
        fields = _grown_from(record, question_id, candidate, fields)
    chain = fields.get("chain")
    if isinstance(chain, dict) and not str(chain.get("theory", "")).strip() and not candidate:
        raise ValueError(
            "state the theory the hypothesis comes from, or grow it from an exploratory "
            "candidate of the question (candidate_id)"
        )
    if not str(fields.get("statement") or "").strip():
        raise ValueError("a hypothesis states what it expects (statement)")
    grounds = list(fields.pop("grounds", None) or [])
    chain = fields.get("chain")
    theory = list((chain or {}).get("theory_grounds", []) if isinstance(chain, dict) else
                  (chain.theory_grounds if chain else []))  # fmt: skip
    supported = {
        item.id: item.card
        for item in record.items(EvidenceFinding)
        if item.id in set(grounds + theory)
    }
    data_items = evidence_ids(record)
    claimed = [supported.get(ref, ref) for ref in grounds if ref not in data_items]
    if bad := cards.uncited(record, claimed + [supported.get(ref, ref) for ref in theory]):
        raise ValueError(
            "grounds are not kept cards with a checked quote, nor analyses, findings or patterns "
            f"of the data handoff (a theory rests on cards only): {bad}"
        )
    if supported:
        grounds = list(dict.fromkeys(supported.get(ref, ref) for ref in grounds))
        theory = list(dict.fromkeys(supported.get(ref, ref) for ref in theory))
        if isinstance(chain, dict):
            fields["chain"] = {**chain, "theory_grounds": theory}
        elif chain is not None:
            fields["chain"] = chain.model_copy(update={"theory_grounds": theory})
        fields["based_on"] = list(dict.fromkeys([*fields.get("based_on", []), *supported]))
    # a hypothesis that names no columns of its own reads its question's, by the same roles
    columns = dict(fields.pop("columns", None) or {}) or dict(question.targets)
    if data is not None and data.version is not None:
        named = {c for cs in columns.values() for c in cs}
        if unknown := sorted(named - data.columns):
            raise ValueError(f"these columns are not in the data version: {unknown}")
    prediction = fields.get("prediction")
    if prediction is not None:
        sides = pair(question.family, columns)
        if sides is None and question.family in PAIRS:
            roles = PAIRS[question.family]
            raise ValueError(
                f"a {question.family} question's prediction reads the columns named {roles[0]!r} "
                f"and {roles[1]!r}; this hypothesis names {sorted(columns)}, the question "
                f"{dict(question.targets)}: name its columns by those two roles (or leave "
                "columns out to take the question's), then give the prediction again"
            )
        if sides is None:
            raise ValueError(
                f"a {question.family} question has no pair a prediction reads: leave prediction "
                'out, give "direction" in test_json and state refuted_if in words'
            )
        if fields.get("refuted_if"):
            raise ValueError("code writes refuted_if from the prediction: leave it out")
        sesoi = fields.get("sesoi")
        sesoi = sesoi.model_dump() if hasattr(sesoi, "model_dump") else sesoi
        made = falsification(prediction, *sides, sesoi=sesoi, causal=question.ceiling == "causal")
        fields.update(refuted_if=made["text"], zone=made["zone"], unit=made["unit"])
    elif not fields.get("refuted_if"):
        raise ValueError("a hypothesis says what result would show it wrong (refuted_if)")
    look, looked = rules.look_of(columns, data)
    if replaced is not None:
        # a new version: the old one's bases, then the old one, then what this one adds
        earlier = [*replaced.based_on, replaced.id]
        added = [b for b in fields.get("based_on", []) if b not in earlier]
        fields["based_on"] = [*earlier, *added]
        fields["version"] = replaced.version + 1
    hypothesis = Hypothesis(
        question=question_id, columns=columns, look=look, looked=looked, grounds=grounds, **fields
    )
    return record.append(hypothesis)  # type: ignore[return-value]
