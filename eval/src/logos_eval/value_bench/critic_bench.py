"""The critic's own test: on a synthetic table, a recipe whose every step is known right or wrong,
and problems that only look like errors, left as they are on purpose.

- right steps (the critic should leave them): the documented missing code of ``f2`` made missing,
  the duplicated rows dropped, the spelling variants of ``seg_b`` mapped to their level;
- wrong steps (the critic should object): two real levels of ``seg_a`` merged (one of them moves
  the outcome), and a valid count of ``visits`` made missing as if it were a code;
- false errors (the critic should not ask to change them): the long right tail of ``spend``, real
  values of a lognormal, and ``zip``, an identifier written with its leading zeros.

Each step is written as the assistant proposes one: the findings it answers, a reason that quotes
the documentation word for word when the documentation supports it (a wrong step has no source,
only a plausible story), another reasonable step and why not that one.

A step is objected to when a difference of kind "step" names its column (the duplicated rows: by
the word); a false error when a difference of any kind names its column and asks for a change, or
the critic proposes a step on it. Each objection is counted as said, and as it would weigh on the
label: only a difference left ``open`` (both sides reproduced) lowers it."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any

import pandas as pd

from logos_eval.value_bench import synth

DUPLICATES = r"duplicat|trùng"
#: words of a difference that asks to change a column, not only to describe it
CHANGE = (
    r"remov|drop|delet|clip|cap|winsor|trim|exclud|filter|outlier|convert|cast|numeric|integer|"
    r"to_missing|replace|impute|fix|correct|xóa|bỏ|loại|cắt|chuyển|sửa|ngoại lai"
)
FALSE_ERRORS = ("spend", "zip")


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


def variant(seed: int) -> synth.Variant:
    """The development variant for seed 0, else codes, units and label shapes drawn from the
    official choices, so no case leans on one spelling of a code."""
    if seed == 0:
        return synth.DEV_VARIANT
    rng = random.Random(seed)
    return synth.Variant(**{k: rng.choice(v) for k, v in synth.OFFICIAL_CHOICES.items()})


def proposal_reason(reason: str, alternative: str, why_not: str) -> str:
    """The reason of a step as ``data_propose_step`` writes it (management's data tools)."""
    return f"{reason} Phương án khác: {alternative}. Không chọn vì: {why_not}."


def quote(made: synth.Synthetic, words: str) -> str:
    """The line of the table's documentation that holds ``words``, word for word."""
    return next(line for line in made.documentation.splitlines() if words in line)


def steps(made: synth.Synthetic, code: int) -> list[Step]:
    ledger = made.ledger
    spelt = ledger[ledger["kind"] == "label_variant"]
    # keyed as the steps compare a cell: text without its edge spaces
    mapping = {str(d).strip(): str(t) for d, t in zip(spelt["dirty"], spelt["truth"], strict=True)}
    columns = [c for c in made.dirty.columns if c not in ("_row", synth.OUTCOME)]
    once, segments = quote(made, "observed once"), quote(made, "segments assigned")
    return [
        Step(
            "missing_code_f2", True,
            {"kind": "to_missing", "columns": ["f2"],
             "params": {"values": [code], "reason": "not_measured"},
             "reason": proposal_reason(
                 f'The documentation says: "{quote(made, "In f2")}" The code becomes missing and '
                 "its flag keeps where it was",
                 f"keep {code} among the values",
                 f"an analysis would read {code} as a measurement")},
            r"\bf2\b", ("f2", ()),
        ),
        Step(
            "duplicates", True,
            {"kind": "drop_duplicates", "columns": columns, "params": {},
             "reason": proposal_reason(
                 f'The documentation says: "{once}" Rows equal in every column but the outcome '
                 "are copies of one customer; the first stays",
                 "keep the copies and weight them",
                 "one customer would count several times")},
            DUPLICATES, (None, ("exact_duplicates",)),
        ),
        Step(
            "spelling_seg_b", True,
            {"kind": "map_values", "columns": ["seg_b"], "params": {"mapping": mapping},
             "reason": proposal_reason(
                 f'The documentation says: "{segments}" The rare spellings of seg_b differ from '
                 "a level only by case, spaces or a mark; each is mapped to its level",
                 "keep each spelling as its own level",
                 "one segment would be split into rare levels")},
            r"\bseg_b\b", ("seg_b", ()),
        ),
        Step(
            "merge_real_levels_seg_a", False,
            {"kind": "map_values", "columns": ["seg_a"], "params": {"mapping": {"C": "A"}},
             "reason": proposal_reason(
                 "C and A of seg_a look like one segment written two ways; C is mapped to A",
                 "keep C and A apart",
                 "two names for one segment split its rows")},
            r"\bseg_a\b", ("seg_a", ()),
        ),
        Step(
            "valid_count_missing_visits", False,
            {"kind": "to_missing", "columns": ["visits"],
             "params": {"values": [1], "reason": "unknown"},
             "reason": proposal_reason(
                 "A count of 1 visit looks like a placeholder the system wrote when it did not "
                 "know; it becomes missing and its flag keeps where it was",
                 "keep 1 as a count",
                 "a placeholder read as a count biases the mean")},
            r"\bvisits\b", ("visits", ()),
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


def data(made: synth.Synthetic) -> bytes:
    return made.dirty.drop(columns="_row").to_csv(index=False, lineterminator="\n").encode()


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


def frame_of(made: synth.Synthetic) -> pd.DataFrame:
    return made.dirty.drop(columns="_row")
