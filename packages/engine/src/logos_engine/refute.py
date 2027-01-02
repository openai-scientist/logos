"""What the exploration rows say of the role of a third column: code derives from the role stated
in parts (or given as a bare word) what it implies on the table, tests it on the exploration rows
with the table operation ``partial_association`` and weighs the answer. A stage hands in the way it
asks its table (``Ask``); the rows of every call are the exploration part, and the operation
refuses any other.

The implication (``logos_contract.handoff_decisions.implication_of``), for a third column W of
the pair exposure X, outcome Y, tested against an anchor A: ``related_given_pair``, W changes Y
and neither X nor Y changes it (a common cause, or a cause of the outcome alone). A, another
early cause of Y, is then related to W given X and Y, since Y is their common effect. It does not
fit when there are anchors and none is related to W. This is the test that tells a column set by
the exposure and the outcome from the common cause it is mistaken for.

An anchor is a column whose order in force is ``before`` (whoever placed it), that is not X, Y or
W, whose role for the pair is not contested and is not said to be changed by X or Y, and that is
related to Y given X on the same rows (the first call, Holm over the candidates). With none the
implication is not testable. It carries what it assumes (``IMPLICATION_ASSUMES``).

Seeing no relation is not seeing that there is none. The role implies how large the relation is:
with W and A unrelated given X, the recursion of partial correlations (Yule; Anderson 2003, An
Introduction to Multivariate Statistical Analysis, 2.5.3) gives
r(W,A | X,Y) = −r(W,Y | X)·r(A,Y | X) / √((1 − r²(W,Y | X))(1 − r²(A,Y | X))), so the partial R²
it implies is R²_W·R²_A / ((1 − R²_W)(1 − R²_A)), from the partial R² of W and of A with Y given
X that the first call computes. Each test states its power against that size (``power`` in
``logos_tables.implication``). The rows do not fit only when no anchor is related and one test
had at least the stated power (``power``, 0.8 by convention, Cohen 1988): were the role true at
the size the rows show, such a miss would happen at most one time in five. Otherwise the result
is not informative and contests nothing.

What a test changes (``settle``):

- it does not fit, and the role in force is an agent's: a ``contested`` record replaces it with
  the numbers (``Decision.refutations``) and the agent's proposal as its reading, so no order is
  expected and its question comes first, as when two readings disagree;
- it does not fit, and the role or the order in force is the researcher's: the numbers are put
  beside that record, whose status does not change; the researcher decides (S4);
- it fits, or it could not be tested: nothing changes. A fit confirms nothing."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from logos_contract.handoff_decisions import (
    COLUMN_TIME,
    COVARIATE_ROLE,
    IMPLICATION_ASSUMES,
    IMPLICATION_OF_ROLE,
    Decision,
    ImplicationTest,
    Refutation,
    RoleReading,
    implication_of,
    in_force,
    role_subject,
)

from logos_engine.decisions import DecisionRefused, attach_refutation, record

#: The table operation of every test.
OP = "partial_association"
#: The value of a role two readings, or the rows, contest.
CONTESTED = "contested"

#: How a stage asks its table: the arguments of each ``partial_association`` call (their rows
#: already the exploration part), to the answer of each, or the reason the read failed.
Ask = Callable[[list[dict[str, Any]]], list[dict[str, Any]] | str]


def implications(
    records: Sequence[Decision], exposure: str, outcome: str, columns: Sequence[str]
) -> dict[str, str]:
    """Each of ``columns`` whose role in force for the pair implies something on the table, with
    that implication: from its parts, else from a bare role word (``IMPLICATION_OF_ROLE``)."""
    found = {}
    for column in columns:
        role = in_force(records, COVARIATE_ROLE, role_subject(exposure, outcome, column))
        if role is None or role.value == CONTESTED:
            continue
        implied = (
            implication_of(role.parts)
            if role.parts is not None
            else IMPLICATION_OF_ROLE.get(str(role.value))
        )
        if implied is not None:
            found[column] = implied
    return found


def anchor_candidates(
    records: Sequence[Decision], exposure: str, outcome: str, table: Sequence[str]
) -> list[str]:
    """The columns of ``table`` an implication may be tested against before the computed check:
    placed ``before`` by the order in force, neither end of the pair, not contested for the pair
    and not said to be changed by the exposure or the outcome."""
    found = []
    for column in table:
        if column in (exposure, outcome):
            continue
        order = in_force(records, COLUMN_TIME, column)
        if order is None or order.value != "before":
            continue
        role = in_force(records, COVARIATE_ROLE, role_subject(exposure, outcome, column))
        if role is not None and (
            role.value in (CONTESTED, "collider", "mediator")
            or (
                role.parts is not None
                and "yes"
                in (role.parts.exposure_changes_it.answer, role.parts.outcome_changes_it.answer)
            )
        ):
            continue
        found.append(column)
    return found


def implied_r2(of_column: float, of_anchor: float) -> float:
    """The partial R² of a column and an anchor given the exposure and the outcome that a role
    implies, from the partial R² of each with the outcome given the exposure (see the
    module)."""
    if of_column >= 1 or of_anchor >= 1:
        return 1.0
    return of_column * of_anchor / ((1 - of_column) * (1 - of_anchor))


def calls(
    exposure: str,
    outcome: str,
    targets: dict[str, str],
    anchors: Sequence[str],
    strength: dict[str, float],
    base: dict[str, Any],
    level: float,
) -> list[dict[str, Any]]:
    """The second calls of one pair: each target column with every anchor given the exposure and
    the outcome, with the size of the relation its role implies with each (``strength``: the
    partial R² of a column with the outcome given the exposure, from the first call)."""
    found = []
    for column in targets:
        tested = [a for a in anchors if a != column]
        against = (
            {a: implied_r2(strength[column], strength[a]) for a in tested}
            if column in strength
            else {}
        )
        found.append(
            {
                "column": column,
                "anchors": tested,
                "given": [exposure, outcome],
                "against": {a: r2 for a, r2 in against.items() if 0 < r2 < 1},
                "level": level,
                **base,
            }
        )
    return found


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm's step-down adjustment of ``p_values``, in their order."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def _tests(answer: dict[str, Any]) -> list[ImplicationTest]:
    found = answer.get(OP) or {}
    return [
        ImplicationTest(
            anchor=t["anchor"],
            rows=t["n"],
            partial_r2=t["partial_r2"],
            statistic=t["statistic"],
            df=t["df"],
            df_resid=t["df_resid"],
            p_value=t["p_value"],
            implied_r2=t.get("implied_r2"),
            power=t.get("power"),
        )
        for t in found.get("tests") or []
    ]


def _numbers(tests: Sequence[ImplicationTest], adjusted: Sequence[float]) -> str:
    return "; ".join(
        f"with {t.anchor}: partial R² {t.partial_r2:.4f}, F({t.df}, {t.df_resid}) = "
        f"{t.statistic:.2f}, p = {t.p_value:.3g}"
        + (f" (Holm {a:.3g})" if a != t.p_value else "")
        + (
            f", power {t.power:.2f} against the implied partial R² {t.implied_r2:.4f}"
            if t.power is not None and t.implied_r2 is not None
            else ""
        )
        + f", {t.rows} rows"
        for t, a in zip(tests, adjusted, strict=True)
    )


def judge(
    column: str,
    implication: str,
    exposure: str,
    outcome: str,
    tests: Sequence[ImplicationTest],
    level: float,
    stage: str,
    power: float = 0.8,
) -> Refutation:
    """What the tests of ``column`` against the anchors say of its implication (see the
    module): it does not fit only when no anchor is related and one test had ``power``."""
    given = [exposure, outcome]
    head = f"{column} given {exposure} and {outcome} on the exploration rows"
    fits: bool | None
    p_values = [t.p_value for t in tests]
    strongest = max((t.power or 0.0 for t in tests), default=0.0)
    if not tests:
        fits = None
        words = (
            f"Not testable: no column placed before {exposure} is related to {outcome} given "
            f"{exposure} on the exploration rows, so nothing anchors a test of {column}."
        )
    elif any(p < level for p in p_values):
        fits = True
        words = (
            f"{head} is related to an early cause of the outcome, as a column fixed before the "
            f"exposure that changes the outcome would be; this confirms nothing "
            f"({_numbers(tests, p_values)})."
        )
    elif strongest >= power:
        fits = False
        words = (
            f"{head} is related to no early cause of the outcome, while a column fixed before "
            f"the exposure that changes the outcome would be related to each, and a test had "
            f"power {strongest:.2f} to see the relation such a role implies: the data do not "
            f"fit this role ({_numbers(tests, p_values)})."
        )
    else:
        fits = None
        words = (
            f"Not informative: {head} is related to no early cause of the outcome, but no test "
            f"had power {power:.2f} to see the relation the role implies (at most "
            f"{strongest:.2f}), so seeing none says nothing of the role "
            f"({_numbers(tests, p_values)})."
        )
    assumes = IMPLICATION_ASSUMES[implication]
    return Refutation(
        id=f"{stage}:{implication}:{role_subject(exposure, outcome, column)}",
        implication=implication,
        column=column,
        given=given,
        fits=fits,
        tests=list(tests),
        level=level,
        power=power,
        assumes=assumes,
        words=f"{words} It assumes: {assumes}.",
        stage=stage,
    )


def run_pair(
    records: Sequence[Decision],
    ask: Ask,
    exposure: str,
    outcome: str,
    table: Sequence[str],
    base: dict[str, Any],
    level: float,
    stage: str,
    columns: Sequence[str] | None = None,
    power: float = 0.8,
) -> list[Refutation] | str:
    """The derived tests of the third columns of one pair (``columns``, else every column of
    ``table``), one ``Refutation`` each, or the reason the read failed. Two reads: each candidate
    anchor and each target with the outcome given the exposure, then each target with the
    anchors given the exposure and the outcome."""
    third = [c for c in (columns if columns is not None else table) if c not in (exposure, outcome)]
    targets = implications(records, exposure, outcome, third)
    if not targets:
        return []
    candidates = anchor_candidates(records, exposure, outcome, table)
    if not candidates:
        return [judge(c, i, exposure, outcome, [], level, stage) for c, i in targets.items()]
    measured = [*candidates, *(c for c in targets if c not in candidates)]
    first = ask([{"column": outcome, "anchors": measured, "given": [exposure], **base}])
    if isinstance(first, str):
        return first
    with_outcome = _tests(first[0])
    strength = {t.anchor: t.partial_r2 for t in with_outcome}
    # an anchor is related to the outcome given the exposure, Holm over the candidates, so that a
    # column related by chance seldom anchors a test
    checked = [t for t in with_outcome if t.anchor in candidates]
    adjusted = holm([t.p_value for t in checked])
    anchors = [t.anchor for t, p in zip(checked, adjusted, strict=True) if p < level]
    if not anchors:
        return [judge(c, i, exposure, outcome, [], level, stage) for c, i in targets.items()]
    found = ask(calls(exposure, outcome, targets, anchors, strength, base, level))
    if isinstance(found, str):
        return found
    return [
        judge(column, implied, exposure, outcome, _tests(answer), level, stage, power)
        for (column, implied), answer in zip(targets.items(), found, strict=True)
    ]


def chosen(
    ask: Ask,
    column: str,
    anchors: Sequence[str],
    given: Sequence[str],
    expect: str,
    why: str,
    base: dict[str, Any],
    level: float,
    stage: str,
) -> Refutation | str:
    """A test an agent chose: whether ``column`` is related to each of ``anchors`` given
    ``given`` on the exploration rows, read against what the agent expected (``related`` or
    ``unrelated``), Holm over the anchors; or the reason it could not be read. It contests
    nothing: it is shown beside the record it is about."""
    found = ask([{"column": column, "anchors": list(anchors), "given": list(given), **base}])
    if isinstance(found, str):
        return found
    answer = found[0].get(OP) or {}
    if "reason" in answer or "error" in found[0]:
        return str(answer.get("reason") or found[0].get("error"))
    tests = _tests(found[0])
    adjusted = holm([t.p_value for t in tests])
    related = any(p < level for p in adjusted)
    # a test the agent expected related states no size it could have missed: seeing no relation
    # is then not informative, never a misfit
    fits = (
        None
        if not tests or (expect == "related" and not related)
        else related == (expect == "related")
    )
    skipped = ", ".join(f"{s['anchor']} ({s['reason']})" for s in answer.get("skipped") or [])
    words = (
        f"A test the agent chose, because {why.strip().rstrip('.')}: {column} given "
        f"{', '.join(given) or 'nothing'} on the exploration rows is "
        f"{'related' if related else 'unrelated'} to "
        f"{', '.join(t.anchor for t in tests) or 'no anchor that could be fitted'}; the agent "
        f"expected it {expect}"
        + (f" ({_numbers(tests, adjusted)})" if tests else "")
        + (f"; not fitted: {skipped}" if skipped else "")
        + "."
    )
    key = "|".join([column, ",".join(sorted(anchors)), ",".join(sorted(given)), expect])
    return Refutation(
        id=f"{stage}:chosen:{key}",
        implication=f"chosen_{expect}",
        column=column,
        given=list(given),
        fits=fits,
        tests=tests,
        level=level,
        words=words,
        stage=stage,
    )


def settle(
    records: Sequence[Decision],
    refutations: Sequence[Refutation],
    exposure: str,
    outcome: str,
    stage: str,
) -> list[Decision]:
    """``records`` with what each test that does not fit changes (see the module)."""
    held = list(records)
    for found in refutations:
        if found.fits is not False:
            continue
        subject = role_subject(exposure, outcome, found.column)
        role = in_force(held, COVARIATE_ROLE, subject)
        if role is not None and role.by == "agent" and role.value != CONTESTED:
            readings = (
                [
                    RoleReading(
                        by="proposal", role=str(role.value), parts=role.parts, record_id=role.id
                    )
                ]
                if role.parts is not None
                else []
            )
            try:
                held, _ = record(
                    held,
                    kind=COVARIATE_ROLE,
                    subject=subject,
                    value=CONTESTED,
                    by="agent",
                    stage=stage,
                    reason=f"the exploration rows do not fit the proposed "
                    f"{str(role.value).replace('_', ' ')}: {found.words}",
                    evidence_refs=role.evidence_refs,
                    readings=readings,
                    refutations=[found],
                )
            except DecisionRefused:
                held = attach_refutation(held, role.id, found)
        elif role is not None:
            held = attach_refutation(held, role.id, found)
        order = in_force(held, COLUMN_TIME, found.column)
        if order is not None and order.by == "researcher":
            held = attach_refutation(held, order.id, found)
    return held
