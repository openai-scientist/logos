"""Whether the data can answer a question (phase 7), checked by code on what the data stage
recorded; nothing is asked again and nothing is guessed.

- **Columns**: every column the question names is in the data version.
- **Time order**: for an effect or a prediction, each column on the predicting side is known
  before the outcome, as the researcher answered at the data stage. One known only after cannot
  cause or predict it; one never answered is not settled, and says where to settle it.
- **Groups**: a categorical group or exposure has, on average, enough rows per level. The data
  stage counts distinct values, not rows per level, so this is an average and says so.
- **Unseen rows**: a hypothesis stated after its columns were looked at is confirmed only on rows
  nobody looked at, new data or a replication; the check says whether unseen rows remain.

- **Row order**: when the data stage found drift or a change point along the rows, an effect or a
  prediction waits until a person verifies the order before any split by time.
- **Outcome checks**: when the data stage skipped its checks of the outcome (leakage, the outcome's
  profile...) because no outcome was named, a question with an outcome waits until they run.
- **Data issues**: what the data stage found on the columns a question names, or on the whole
  table, is carried as a limitation of its handoff (``issues_for``).

Each item is met (True), not met (False) or not known yet (None); only True lets the phase pass.
"""

from __future__ import annotations

from typing import Any

from logos_question.data_view import DataView
from logos_question.objects import Hypothesis, Question

#: The roles on the predicting side whose time order matters, by family.
TIME_ORDERED: dict[str, tuple[str, ...]] = {"effect": ("exposure",), "predict": ("predictors",)}
#: The role that splits the rows into groups, by family.
GROUPS: dict[str, str] = {"compare": "group", "effect": "exposure"}
#: A column with at most this many distinct values is read as categorical.
MAX_LEVELS = 20
#: The fewest rows per level, on average, for a comparison to say anything.
MIN_PER_LEVEL = 10


#: Finding kinds that read the order of the rows.
ORDER_KINDS = frozenset({"drift", "change_point"})
#: Finding kinds about the whole table, carried whatever the columns.
TABLE_KINDS = ORDER_KINDS | {"exact_duplicates"}
#: The data stage's checks that need the outcome named; skipped without one.
OUTCOME_CHECKS = frozenset({"leakage", "outcome_profile", "outcome_relation", "sorted_by_outcome"})
#: The roles that name what a question explains.
ANSWER_ROLES = ("target", "outcome", "y", "measure")


def _named(question: Question, hypotheses: list[Hypothesis]) -> set[str]:
    mine = [h for h in hypotheses if h.question == question.id]
    return {c for m in [question.targets, *(h.columns for h in mine)] for cs in m.values()
            for c in cs}  # fmt: skip


def issues_for(
    question: Question, hypotheses: list[Hypothesis], data: DataView | None
) -> list[str]:
    """What the data stage found that the question must carry, in one line each: findings on
    the columns it names, and findings about the whole table (order, duplicates) once by kind."""
    if data is None:
        return []
    named, out, seen = _named(question, hypotheses), [], set()
    for issue in data.issues:
        on = named & set(issue.columns)
        if on:
            out.append(f"data stage found {issue.kind} on {', '.join(sorted(on))}")
        elif issue.kind in TABLE_KINDS and issue.kind not in seen:
            seen.add(issue.kind)
            cols = sorted({c for i in data.issues if i.kind == issue.kind for c in i.columns})
            out.append(f"data stage found {issue.kind} in the table ({', '.join(cols[:8])})")
    if missing := sorted(OUTCOME_CHECKS & data.skipped):
        out.append(f"data stage skipped {', '.join(missing)}: no outcome was named")
    return list(dict.fromkeys(out))


def _item(key: str, met: bool | None, text: str) -> dict[str, Any]:
    return {"key": key, "met": met, "text": text}


def feasibility(
    question: Question, hypotheses: list[Hypothesis], data: DataView | None
) -> list[dict[str, Any]]:
    """The feasibility items of ``question`` and its ``hypotheses`` on ``data``."""
    if data is None or data.version is None:
        return [_item("data", None, "no data version yet: feasibility is checked once there is")]
    named = {c for cols in question.targets.values() for c in cols}
    unknown = sorted(named - data.columns)
    out = [
        _item(
            "columns",
            not unknown,
            f"not in the data version: {unknown}" if unknown else "every column is in the data",
        )
    ]
    for role in TIME_ORDERED.get(question.family, ()):
        for column in question.targets.get(role, []):
            known = data.known_before.get(column)
            text = {
                True: f"{column} is known before the outcome",
                False: f"{column} is known only after the outcome: it cannot cause or predict it",
                None: f"the time order of {column} is not settled: answer it at the data stage",
            }[known]
            out.append(_item(f"time:{column}", known, text))
    role = GROUPS.get(question.family)
    for column in question.targets.get(role, []) if role else []:
        levels = data.distinct.get(column)
        if levels is None or levels > MAX_LEVELS or not data.rows:
            continue
        per = data.rows / max(levels, 1)
        out.append(
            _item(
                f"groups:{column}",
                per >= MIN_PER_LEVEL,
                f"{column}: {levels} levels, about {per:.0f} rows each on average "
                f"(at least {MIN_PER_LEVEL} needed)",
            )
        )
    if question.family in TIME_ORDERED and any(i.kind in ORDER_KINDS for i in data.issues):
        out.append(_item(
            "order", True if data.order_verified else None,
            "a person verified the row order" if data.order_verified else
            "the data stage found drift or a change point along the rows: a person verifies the "
            "row order (stop row_order) before any split by time",
        ))  # fmt: skip
    answers = [c for r in ANSWER_ROLES for c in question.targets.get(r, [])]
    if answers and (missing := sorted(OUTCOME_CHECKS & data.skipped)):
        out.append(_item(
            "outcome_checks", None,
            f"the data stage skipped {', '.join(missing)} with no outcome named: run its checks "
            f"with {answers[0]} as the outcome",
        ))  # fmt: skip
    after = [h for h in hypotheses if h.question == question.id and h.look == "after"]
    if after:
        out.append(_unseen(data))
    return out


def unseen_rows(data: DataView | None) -> int:
    """The rows held out that no look at the outcome read: none when the seal came after a look,
    or when the data stage's package does not say (version 1)."""
    if data is None or data.late_seal is not False:
        return 0
    return data.confirmation_rows or 0


def _unseen(data: DataView) -> dict[str, Any]:
    held = data.confirmation_rows or 0
    if unseen := unseen_rows(data):
        return _item(
            "unseen", True, f"{unseen} unseen rows remain to confirm the hypotheses stated after "
            "looking",
        )  # fmt: skip
    if held and data.late_seal is None:
        return _item(
            "unseen", None, f"{held} rows are held out, but the data stage's package does not "
            "say whether the outcome was looked at before the seal: until it does, a hypothesis "
            "stated after looking needs new data or a replication",
        )  # fmt: skip
    if held:
        return _item(
            "unseen", False, f"the seal came after looks at the outcome, the largest of them "
            f"reading {data.rows_seen} rows: the {held} rows held out are not unseen, so a "
            "hypothesis stated after looking needs new data or a replication",
        )  # fmt: skip
    return _item(
        "unseen", False, "no unseen rows remain: a hypothesis stated after looking needs new "
        "data or a replication",
    )  # fmt: skip


def feasible(items: list[dict[str, Any]]) -> bool:
    return all(i["met"] is True for i in items)


def confirm_on(hypothesis: Hypothesis, data: DataView | None) -> str:
    """Where the design stage may confirm ``hypothesis``: one stated before looking on the same
    rows; one stated after only on unseen rows, or on new data when none remain."""
    if hypothesis.look == "before":
        return "the same rows"
    if unseen_rows(data) > 0:
        return "unseen rows"
    return "new data or a replication"
