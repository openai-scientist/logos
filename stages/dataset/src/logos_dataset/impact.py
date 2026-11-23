"""What to know first: the findings that matter most for the question, ranked by code.

A finding scores on four facts code knows: it touches a column of the question, how large a share
of the rows it concerns, whether it can lower what the pair of columns can claim, and its
severity. The sentence of a point is the sentence code wrote for the finding, and the consequence
is a line of the table below: no model writes either, so no number or claim can appear that the
finding does not hold."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from logos_contract.handoff_dataset import (
    FLOOR_CEILING,
    MIXED_UNIT,
    NEAR_COPY,
    SCALE_SHIFT,
    UNIT_BREAK,
    Finding,
)

from logos_dataset.data.pair_fitness import ORDER_UNCONFIRMED

#: The checks whose finding can lower what a pair of columns can claim.
LOWERS_CLAIM = frozenset(
    {
        FLOOR_CEILING,
        NEAR_COPY,
        SCALE_SHIFT,
        UNIT_BREAK,
        MIXED_UNIT,
        ORDER_UNCONFIRMED,
        "leakage",
        "positivity",
        "cluster_icc",
        "little_mcar",
        "missing_model",
    }
)
#: What a finding means for the research, by check: for a hypothesis, the design or the
#: conclusion. A check with no line here has no consequence beyond its own sentence.
CONSEQUENCES: dict[str, str] = {
    "cluster_icc": "Rows from the same unit resemble each other: the design needs standard "
    "errors that respect the units, and the result does not stand for independent people.",
    "leakage": "A hypothesis that explains the outcome with this column may restate the outcome: "
    "settle how each is measured before it is a cause.",
    ORDER_UNCONFIRMED: "A hypothesis about cause needs to know which came first: until you "
    "confirm the time order of this column and the outcome, it stays a limit.",
    "positivity": "Some people in the data almost never get one of the exposure levels, so the "
    "design can compare only the people who could have been either.",
    "little_mcar": "The missing answers are not at random: a conclusion rests on the people who "
    "answered and may not hold for those who did not.",
    "missing_model": "Who left a cell empty can be told from other columns: a conclusion may "
    "not hold for the people who did not answer.",
    "gated_missing": "The empty cells follow the structure of the questionnaire: the people "
    "who were never asked are not missing data, and the question is about the others.",
    FLOOR_CEILING: "Many answers sit at one end of the scale: a difference between groups at "
    "that end is hidden, and a model for a scale suits the column better than a plain mean.",
    NEAR_COPY: "Two columns say nearly the same thing: using both as separate causes double "
    "counts one fact.",
    SCALE_SHIFT: "Some rows may be in another unit: a conclusion across rows compares unlike "
    "amounts until the unit is settled.",
    UNIT_BREAK: "The unit of a column changes along another column: a conclusion across that "
    "column compares unlike amounts.",
    MIXED_UNIT: "The amounts are in many currencies or units: they do not compare until they "
    "are converted.",
}
_ROW_KEY = "n_rows"
_MAJOR = "major"


def _share(finding: Finding) -> float | None:
    """The share of the rows the finding concerns: its count over the rows, none when the count
    was withheld or the finding counts no rows."""
    rows = finding.counts.get(_ROW_KEY)
    if not rows:
        return None
    others = [v for k, v in finding.counts.items() if k != _ROW_KEY and v is not None]
    return min(1.0, max(others) / rows) if others else None


def score(finding: Finding, asked: Iterable[str]) -> dict[str, Any]:
    """The four facts, and the score they make: the question weighs most, then what the finding
    can lower, then the rows it reaches, then its severity."""
    touches = bool(set(finding.columns) & set(asked))
    lowers = finding.check_id in LOWERS_CLAIM
    share = _share(finding)
    total = (
        4.0 * touches + 2.0 * lowers + (share or 0.0) + (1.0 if finding.severity == _MAJOR else 0)
    )
    return {"touches_question": touches, "lowers_claim": lowers, "share": share, "score": total}


def key_points(
    findings: Sequence[Finding | Mapping[str, Any]],
    asked: Iterable[str],
    limit: int,
    phrased: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """The ``limit`` findings with the highest score, best first, each with its id, its sentence
    and its consequence: the sentence a model phrased for the question (``phrased``, by finding id)
    when there is one, else the line of the table. A tie goes to the finding that comes first in
    the list."""
    named = list(asked)
    models = [f if isinstance(f, Finding) else Finding.model_validate(f) for f in findings]
    ranked = sorted(
        ((score(f, named), position, f) for position, f in enumerate(models) if f.text),
        key=lambda t: (-t[0]["score"], t[1]),
    )
    return [
        {
            "finding": f.id,
            "text": f.text,
            "consequence": (phrased or {}).get(f.id) or CONSEQUENCES.get(f.check_id, ""),
            **facts,
        }
        for facts, _, f in ranked[:limit]
    ]


def lines(points: Sequence[Mapping[str, Any]]) -> list[str]:
    """The points as the lines of a list a researcher reads. The id of each point's finding stays
    out of the words: the snapshot's findings hold it, with the same text."""
    out = []
    for p in points:
        out.append(f"- {p['text']}")
        if p["consequence"]:
            out.append(f"  - For the research: {p['consequence']}")
    return out
