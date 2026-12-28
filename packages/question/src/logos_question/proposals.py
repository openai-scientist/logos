"""How a question or a hypothesis comes onto the record, the same for a person (a route) and an
agent (a tool): code sets the ceiling and the look, checks what the data and the cards can carry,
and refuses with the reasons (``ValueError``). A change is a new version based on the old one."""

from __future__ import annotations

import re
from typing import Any

from logos_data.record import StudyRecord
from logos_question import (
    cards,
    framing,
    hypothesis_candidates,
    independent,
    review,
    rules,
    synthesis,
)
from logos_question.data_view import DataView, evidence_ids, package_ids
from logos_question.falsification import PAIRS, falsification, pair
from logos_question.objects import Decision, EvidenceFinding, Hypothesis, Question, Sesoi
from logos_question.phases import SESOI, current_hypotheses, current_questions


def questions(record: StudyRecord) -> list[Question]:
    """The open questions: the latest version of each, without those taken back."""
    return current_questions(record)


def hypotheses(record: StudyRecord) -> list[Hypothesis]:
    return current_hypotheses(record)


def find(record: StudyRecord, question_id: str) -> Question:
    current = questions(record)
    for item in current:
        if item.id == question_id:
            return item
    if same := hypothesis_candidates.latest_of(record, question_id, current):
        return same
    by_id = {q.id: q for q in record.items(Question)}
    for item in current:
        prior = item
        while prior.based_on and prior.based_on[0] in by_id:
            prior = by_id[prior.based_on[0]]
            if prior.id == question_id:
                raise ValueError(
                    f"{question_id} asked something else: the latest version of this "
                    f"question is {item.id}, use that id"
                )
    raise ValueError(f"no question {question_id}: name the latest version of a question")


def choose(
    record: StudyRecord,
    data: DataView | None,
    question_id: str,
    *,
    by: str,
    reason: str,
    why_not: dict[str, str] | None = None,
    approval_key: str = "",
) -> Question:
    """The main question, as a person chose it. ``why_not``: for each other open question, why it
    is not this one; it stays a direction of the study and goes with the handoff."""
    chosen = find(record, question_id)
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
            choice="main",
            reason=reason,
            by=by,
            approval_key=approval_key,
            based_on=(*review.corpus_basis(record), *(gap.id for gap in synthesis.gaps(record))),
        )
    )
    for other, why in (why_not or {}).items():
        record.append(
            Decision(stop=rules.NOT_CHOSEN, subject=other, choice="kept_open", reason=why, by=by)
        )
    return chosen


def agree_size(record: StudyRecord, question_id: str, size: Sesoi, *, by: str, known: bool):
    """The smallest difference that matters to the question, settled with its choice. ``known``
    False: the assistant's own suggestion, which the researcher saw and may not have judged."""
    return record.append(
        Decision(
            stop=SESOI,
            subject=question_id,
            choice=f"{size.value:g} {size.metric}",
            reason=size.source,
            known=known,
            by=by,
            size=size,
        )
    )


def agreed_size(record: StudyRecord, question_id: str) -> Sesoi | None:
    """The size settled with the choice of the question, unless a later answer took its place; a
    question corrected since keeps it while it reads the same columns."""
    by_id = {q.id: q for q in record.items(Question)}
    asked = question = by_id.get(question_id)
    while question is not None and question.targets == asked.targets:
        # a size given for one of its hypotheses is the question's too
        members = {h.id for h in record.items(Hypothesis) if h.question == question.id}
        said = [
            d
            for d in record.items(Decision)
            if d.stop == SESOI and (d.subject == question.id or (d.subject in members and d.size))
        ]
        if said:
            return said[-1].size
        question = by_id.get(question.based_on[0]) if question.based_on else None
    return None


def size_said(record: StudyRecord, subject: str, text: str) -> Sesoi | None:
    """The size an option chosen at that stop names: its one number, alone or beside the unit
    agreed before. None when nothing was agreed before, or the option says another unit ("5%" of a
    size agreed as a share), no single number or zero."""
    held = next((h.question for h in hypotheses(record) if h.id == subject), subject)
    agreed, numbers = agreed_size(record, held), re.findall(r"\d+(?:\.\d+)?", text)
    if agreed is None or len(numbers) != 1 or float(numbers[0]) <= 0:
        return None
    beside = text.replace(numbers[0], "").strip().lower()
    if beside and agreed.metric.lower() not in beside:
        return None
    return agreed.model_copy(update={"value": float(numbers[0]), "source": text.strip()})


def _framed(fields: dict[str, Any], data: DataView | None) -> Question:
    question = Question(**{**fields, "ceiling": "describe", "ceiling_reasons": []})
    assigned = rules.randomised(question, data)
    claim, reasons = rules.ceiling(question.family, data, randomised=assigned)
    if question.assigned and not assigned:
        said = [q for c in question.targets.get("exposure", []) for q in data.quotes.get(c, ())]
        reasons = [
            *reasons,
            "the question stands; for a causal claim give assigned word for word from what the "
            f"data dictionary quotes for the exposure: {said or 'nothing'}",
        ]
    question = question.model_copy(update={"ceiling": claim, "ceiling_reasons": reasons})
    if problems := rules.question_problems(question, data):
        raise ValueError("; ".join(problems))
    return question


def _opened_by(record: StudyRecord, data: DataView | None, refs: list[str]) -> list[str]:
    """The ids a question rests on, each on the record, in the data handoff or a source."""
    refs = list(dict.fromkeys(r.strip() for r in refs if r.strip()))
    known = independent.known_ids(record, None, data) | package_ids(record)
    if bad := [r for r in refs if r not in known and not independent.CONTEXT_REF.fullmatch(r)]:
        raise ValueError(
            "refs are ids of the data handoff, of your own analyses, of cards and findings, "
            f"column:<name> or a document: {bad} are none"
        )
    return refs


def new_question(
    record: StudyRecord,
    data: DataView | None,
    *,
    replaces: str = "",
    refs: list[str] | None = None,
    **fields: Any,
) -> Question:
    """A question proposed by ``fields["proposed_by"]``, its ceiling set by code. ``refs``: what
    opened it. ``replaces``: the open question of the assistant this is a new version of; what is
    left out is kept, and the refs of both are."""
    opened = _opened_by(record, data, list(refs or []))
    if not replaces:
        return record.append(_framed({**fields, "refs": opened}, data))  # type: ignore[return-value]
    old = find(record, replaces)
    if old.main and old.chosen_by:
        raise ValueError(
            f"{replaces} is the chosen main question: a person approves its correction "
            "(question_request_correct)"
        )
    if old.source != "agent":
        raise ValueError(f"{replaces} is the researcher's question: propose yours beside it")
    changes = {k: v for k, v in fields.items() if v and k != "proposed_by"}
    if "targets" in changes and changes.get("family", old.family) == old.family:
        changes["targets"] = _targets(old, changes["targets"])
    merged = list(dict.fromkeys([*old.refs, *opened]))
    return revise_question(record, data, old.id, **changes, refs=merged)


def _targets(old: Question, given: dict[str, list[str]]) -> dict[str, list[str]]:
    """The columns of a question by role after a change: a role not named stays, and one given an
    empty list goes."""
    return {role: cs for role, cs in {**old.targets, **given}.items() if cs}


def withdraw_question(record: StudyRecord, question_id: str, reason: str, by: str) -> Decision:
    """Take back an open question of the assistant (a duplicate, a direction no longer held), with
    the reason; it stays on the record and in the handoff's count of what was considered."""
    old = find(record, question_id)
    if old.main and old.chosen_by:
        raise ValueError("the chosen main question is not taken back: choose another one first")
    if old.source != "agent":
        raise ValueError(f"{question_id} is the researcher's question: only they take it back")
    if not reason.strip():
        raise ValueError("say why the question is taken back (reason)")
    return record.append(  # type: ignore[return-value]
        Decision(
            stop=rules.QUESTION_WITHDRAWN,
            subject=question_id,
            choice="withdrawn",
            reason=reason,
            by=by,
        )
    )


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


def correction(
    record: StudyRecord, data: DataView | None, question_id: str, **changes: Any
) -> tuple[Question, dict[str, Any]]:
    """The chosen question and what a correction changes in it, once the corrected question holds:
    known before a person is asked to approve it."""
    old = find(record, question_id)
    if not (old.main and old.chosen_by):
        raise ValueError("Correct the chosen main question; propose another one otherwise.")
    if changes.get("targets"):
        changes["targets"] = _targets(old, changes["targets"])
    changed = {k: v for k, v in changes.items() if v and v != getattr(old, k)}
    if not changed:
        raise ValueError("Change at least one field of the question.")
    kept = old.model_dump(exclude={"id", "ceiling", "ceiling_reasons"})
    _framed({**kept, **changed}, data)
    return old, changed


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
    old, changed = correction(record, data, question_id, **changes)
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
    rivals: list[str] | None,
) -> Question:
    """What else could explain the answer of a question (``threats``) and the rival theories;
    ``rivals`` None keeps those it has."""
    given = {} if rivals is None else {"rivals": rivals}
    return revise_question(record, data, question_id, threats=threats, **given)


def _standing(record: StudyRecord, refs: list[str]) -> list[str]:
    """The refs a hypothesis may still rest on: items of the data handoff or of this study's own
    analyses, kept cards, and findings read in one."""
    data = evidence_ids(record)
    card = {f.id: f.card for f in record.items(EvidenceFinding)}  # type: ignore[attr-defined]
    return [r for r in refs if r in data or not cards.uncited(record, [card.get(r, r)])]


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
    # what the candidate rests on stays with what grows from it, beside what the writer adds
    fields["grounds"] = list(
        dict.fromkeys([*(fields.get("grounds") or []), *_standing(record, found.get("refs") or [])])
    )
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


def _nested(test: Any, predictors: list[str]) -> None:
    """The sets a model must do better than, each held by the next and the last by its own."""
    test = test.model_dump() if hasattr(test, "model_dump") else test or {}
    sets = [(s["id"], s["columns"]) for s in test.get("against") or []]
    if not sets:
        return
    if "full" in (names := [name for name, _ in sets]) or len(set(names)) < len(names):
        raise ValueError('each set in "against" needs its own id, and "full" is the main model')
    for (name, held), (after, wider) in zip(
        sets, [*sets[1:], ("the hypothesis's predictors", predictors)], strict=True
    ):
        if not set(held) < set(wider):
            raise ValueError(f"{after} must hold every column of the set {name!r} and add one")


def _kept(old: Hypothesis, fields: dict[str, Any]) -> dict[str, Any]:
    """The fields of a new version, with what it leaves out as the old one had it."""
    out = dict(fields)
    if out.get("rival") is None:
        out["rival"] = old.rival
    for key in ("reasoning", "rival_prediction", "limits", "test", "columns"):
        if not out.get(key):
            out[key] = getattr(old, key)
    chain, before = out.get("chain") or {}, old.chain.model_dump() if old.chain else {}
    chain = chain if isinstance(chain, dict) else chain.model_dump()
    out["chain"] = {**before, **{k: v for k, v in chain.items() if v}} or None
    if not out.get("prediction") and not out.get("refuted_if"):
        if old.prediction is not None:
            out["prediction"] = old.prediction
        else:
            out["refuted_if"] = old.refuted_if
    return out


def new_hypothesis(
    record: StudyRecord, data: DataView | None, *, question_id: str, **fields: Any
) -> Hypothesis:
    """A hypothesis of a question: code computes its look from the ledger, checks its grounds and
    the sources of its theory are cards that may be cited and that its question's family takes one
    more. With a ``prediction`` on the pair of its family, code writes ``refuted_if``, its zone and
    unit, so no one words the refutation to fit; without one, the writer states it.
    ``replaces``: the id of a current hypothesis of the question this one is a new version of:
    what is left out is kept from it (``rival`` None: as it was)."""
    question = find(record, question_id)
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
    if candidate := fields.pop("candidate", None):
        fields = _grown_from(record, question_id, candidate, fields)
    if replaced is not None:  # after the candidate: what it gives is not the old version's
        fields = _kept(replaced, fields)
    fields["rival"] = bool(fields.get("rival"))
    if not str(fields.get("statement") or "").strip():
        raise ValueError("a hypothesis states what it expects (statement)")
    grounds = list(fields.pop("grounds", None) or [])
    if replaced is not None:  # a new wording does not lose what the old one rested on
        grounds = list(dict.fromkeys([*grounds, *_standing(record, replaced.grounds)]))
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
            raise ValueError(
                f"these columns are not in the data version: {unknown}. Name columns it holds, or "
                "ask Data for them with question_record_data_need"
            )
    sized = not fields.get("rival") and fields.get("form") != "structure"
    if not sized and not fields.get("sesoi") and replaced is not None and replaced.sesoi:
        fields["sesoi"] = replaced.sesoi
    if sized and not fields.get("sesoi"):
        # settled with the question or given to the version this one replaces: never lost
        size = agreed_size(record, question_id) or (replaced.sesoi if replaced else None)
        if size is not None:
            fields["sesoi"] = size
    prediction = fields.get("prediction")
    if prediction is not None:
        sides = pair(question.family, columns)
        if sides is not None:  # kept under the family's own names: later stages read by them
            named = {role for roles in PAIRS.values() for role in roles}
            columns = {
                **{role: cs for role, cs in columns.items() if role not in named},
                **dict(zip(PAIRS[question.family], sides, strict=True)),
            }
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
    _nested(fields.get("test"), columns.get("predictors", []))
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
