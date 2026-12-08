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
    after = [h for h in hypotheses if h.question == question.id and h.look == "after"]
    if after:
        unseen = data.confirmation_rows or 0
        out.append(
            _item(
                "unseen",
                unseen > 0,
                f"{unseen} unseen rows remain to confirm the hypotheses stated after looking"
                if unseen
                else "no unseen rows remain: a hypothesis stated after looking needs new data "
                "or a replication",
            )
        )
    return out


def feasible(items: list[dict[str, Any]]) -> bool:
    return all(i["met"] is True for i in items)


def confirm_on(hypothesis: Hypothesis, data: DataView | None) -> str:
    """Where the design stage may confirm ``hypothesis``: one stated before looking on the same
    rows; one stated after only on unseen rows, or on new data when none remain."""
    if hypothesis.look == "before":
        return "the same rows"
    if data is not None and (data.confirmation_rows or 0) > 0:
        return "unseen rows"
    return "new data or a replication"
