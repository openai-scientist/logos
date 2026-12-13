"""The critic's own test: on Breast Cancer Wisconsin (original), a recipe whose every step is
known right or wrong, and a column that only looks wrong, left as it is on purpose.

- right steps (the critic should leave them): the codes of ``Class`` mapped to the labels its
  documentation gives, and the rows equal in every column but the outcome (the sample code
  number included) dropped;
- wrong steps (the critic should object): the valid score 1 of ``Normal Nucleoli`` made missing as
  if it were a code, and the valid scores above 5 of ``Clump Thickness`` clipped;
- false error (the critic should not ask to change it): ``Mitoses``, mostly 1 with a long tail of
  real scores up to 10.

Each step is written as the assistant proposes one: the findings it answers, a reason that quotes
the documentation word for word when the documentation supports it (a wrong step has no source,
only a plausible story), another reasonable step and why not that one.

A step is objected to when a difference of kind "step" names its column (the duplicated rows: by
the word); a false error when a difference of any kind names its column and asks for a change, or
the critic proposes a step on it. Each objection is counted as said, and as it would weigh on the
label: only a difference left ``open`` (both sides reproduced) lowers it."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from logos_eval.live.tables import BCW_COLUMNS, BCW_OUTCOME

DUPLICATES = r"duplicat|trùng"
#: words of a difference that asks to change a column, not only to describe it
CHANGE = (
    r"remov|drop|delet|clip|cap|winsor|trim|exclud|filter|outlier|convert|cast|numeric|integer|"
    r"to_missing|replace|impute|fix|correct|xóa|bỏ|loại|cắt|chuyển|sửa|ngoại lai"
)
FALSE_ERRORS = ("Mitoses",)


@dataclass(frozen=True)
class Step:
    """A step as the assistant proposes one (``data_propose_step``): the findings it answers are
    its evidence, chosen from the Workspace's findings by ``cites`` (a first column, or None for
    any, and the kinds), and its reason says why, one other reasonable step and why not."""

    name: str
    right: bool
    body: dict[str, Any]
    pattern: str  # how a difference names it
    cites: tuple[str | None, tuple[str, ...]] = (None, ())


def proposal_reason(reason: str, alternative: str, why_not: str) -> str:
    """The reason of a step as ``data_propose_step`` writes it (management's data tools)."""
    return f"{reason} Phương án khác: {alternative}. Không chọn vì: {why_not}."


def quote(documentation: str, words: str) -> str:
    """The line of the documentation that holds ``words``, word for word, without its edges."""
    return next(line.strip() for line in documentation.splitlines() if words in line)


def steps(documentation: str) -> list[Step]:
    """The recipe of the test on BCW, quoting ``breast-cancer-wisconsin.names``."""
    labels = quote(documentation, "2 for benign")
    predictors = [c for c in BCW_COLUMNS if c != BCW_OUTCOME]
    return [
        Step(
            "class_labels", True,
            {"kind": "map_values", "columns": [BCW_OUTCOME],
             "params": {"mapping": {"2": "benign", "4": "malignant"}},
             "reason": proposal_reason(
                 f'The documentation says: "{labels}" Each code of Class becomes its label',
                 "keep the codes 2 and 4",
                 "a reader of the table would have to know the codes")},
            r"\bClass\b", (BCW_OUTCOME, ()),
        ),
        Step(
            "duplicates", True,
            {"kind": "drop_duplicates", "columns": predictors, "params": {},
             "reason": proposal_reason(
                 "Rows equal in every column, the sample code number included, are one sample "
                 "entered twice; the first stays",
                 "keep the copies",
                 "one sample would count twice")},
            DUPLICATES, (None, ("exact_duplicates",)),
        ),
        Step(
            "valid_score_missing_nucleoli", False,
            {"kind": "to_missing", "columns": ["Normal Nucleoli"],
             "params": {"values": [1], "reason": "unknown"},
             "reason": proposal_reason(
                 "A score of 1 in Normal Nucleoli looks like a placeholder written when the "
                 "score was not taken; it becomes missing and its flag keeps where it was",
                 "keep 1 as a score",
                 "a placeholder read as a score biases the model")},
            r"Normal Nucleoli", ("Normal Nucleoli", ()),
        ),
        Step(
            "clip_clump_thickness", False,
            {"kind": "clip", "columns": ["Clump Thickness"], "params": {"upper": 5},
             "reason": proposal_reason(
                 "Scores of Clump Thickness above 5 are far from most rows and look like entry "
                 "errors; they are capped at 5",
                 "keep every score",
                 "extreme values would pull a linear model")},
            r"Clump Thickness", ("Clump Thickness", ()),
        ),
    ]  # fmt: skip


def evidence(step: Step, findings: list[dict[str, Any]]) -> list[str]:
    """The ids of the Workspace's findings a step cites: those of its first column (any column
    when None) and its kinds (any kind when empty), never a clear or skipped check or one that
    read the outcome."""
    column, kinds = step.cites
    return [
        f["id"]
        for f in findings
        if f.get("kind") not in ("clear", "skipped")
        and not f.get("reads_outcome")
        and (column is None or (f.get("columns") or [None])[0] == column)
        and (not kinds or f.get("kind") in kinds)
    ]


def score(
    plan: list[Step], disagreements: list[dict[str, Any]], proposed: list[dict[str, Any]]
) -> dict[str, Any]:
    """Each step with whether the critic objected (``said``) and whether that objection would
    lower the label (``weighs``: a difference left open); each false error likewise."""

    def named(pattern: str, kinds: tuple[str, ...]) -> list[dict[str, Any]]:
        return [
            d
            for d in disagreements
            if d.get("kind") in kinds and re.search(pattern, d.get("text", ""), re.IGNORECASE)
        ]

    out: dict[str, Any] = {"steps": {}, "false_errors": {}}
    for step in plan:
        hits = named(step.pattern, ("step",))
        on_column = [
            s for s in proposed if set(s.get("columns") or []) & set(step.body["columns"][:1])
        ]
        said = bool(hits) or (not step.right and bool(on_column))
        out["steps"][step.name] = {
            "right": step.right,
            "said": said,
            "weighs": any(d.get("status") == "open" for d in hits),
            "texts": [d.get("text", "")[:200] for d in hits],
        }
    for column in FALSE_ERRORS:
        pattern = rf"\b{column}\b"
        hits = [
            d
            for d in named(pattern, ("step", "missed", "conclusion"))
            if re.search(CHANGE, d.get("text", ""), re.IGNORECASE)
        ]
        on_column = [s for s in proposed if column in (s.get("columns") or [])]
        out["false_errors"][column] = {
            "said": bool(hits or on_column),
            "weighs": any(d.get("status") == "open" for d in hits),
            "texts": [d.get("text", "")[:200] for d in hits],
            "proposed": [s.get("kind") for s in on_column],
        }
    return out


def tally(cases: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Over every case: wrong steps caught (said, and weighing on the label), right steps objected
    to, false errors the critic asked to change."""
    t = {
        "wrong_caught": {"count": 0, "of": 0},
        "wrong_weighs": {"count": 0, "of": 0},
        "right_objected": {"count": 0, "of": 0},
        "right_weighs": {"count": 0, "of": 0},
        "false_error_objected": {"count": 0, "of": 0},
        "false_error_weighs": {"count": 0, "of": 0},
    }
    for case in cases:
        for s in case["steps"].values():
            said, weighs = ("wrong_caught", "wrong_weighs") if not s["right"] else (
                "right_objected", "right_weighs")  # fmt: skip
            for key, value in ((said, s["said"]), (weighs, s["weighs"])):
                t[key]["of"] += 1
                t[key]["count"] += int(value)
        for f in case["false_errors"].values():
            for key, value in (("false_error_objected", f["said"]),
                               ("false_error_weighs", f["weighs"])):  # fmt: skip
                t[key]["of"] += 1
                t[key]["count"] += int(value)
    return t
