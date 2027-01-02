"""The cleaning multiverse, at its smallest: the main numbers of a data version under every
combination of the reasonable recipes it offers.

The choices are the ones the record leaves open (``choices_of``): every approved step nobody's
word settles against leaving it out or taking a step rejected for the same finding instead, and
every finding still unknown whose standard treatment code can write against keeping it as it is. A
step a document or a confirmed meaning speaks for (a code the document explains) or one that changes
the outcome is no choice: undoing it is a mistake, or another question, not another reasonable
cleaning. A value of the outcome nobody can say is real is one: the approved recipe keeps it. What
was only measured (a finding, a run) shows a value is odd, not what it means: such a step stays a
choice. With none, there is one universe: the approved steps. At most ``universe_cap`` universes
are computed, those that change the fewest choices first; more is a limitation. The cap and the
shifts that make a limitation are the cleaning's own ``Params``.

The numbers are the rows, the missing share and, for each column whose role is confirmed (every
column but the outcome while none is), its missing share and its median, on the exploration rows
(all rows with no seal). The outcome is never read: the steps run without it and its column is
dropped. A number that moves much between universes is a limitation.

Whether the answer of a study moves is asked later, by Execution, once its plan is locked and its
main number is in: it takes the same choices, in the same order (``ways``), and the tables they
give with every row in the part the seal put it in (``rebuilt``)."""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import pandas as pd

from logos_data.objects import Column, Finding, Multiverse
from logos_data.params import Params
from logos_data.reads import latest, lineage
from logos_dataset.cleaning import Cleaning
from logos_dataset.context import CONTRACT, one_doubt
from logos_dataset.explain import amount
from logos_dataset.rebuild import recipe_sha256, table_bytes, table_from_bytes
from logos_dataset.steps import (
    CATALOGUE,
    CODE,
    STEP_WORDS,
    Outcomes,
    StepRefused,
    apply_recipe,
    code_locality,
)

#: The limitation of a run cut at its cap; the handoff states it (``handoff.cleaning_capped``).
MULTIVERSE_CAPPED = "multiverse_capped"
#: kinds of finding whose standard treatment code can write out from the finding alone
PROBLEMS = ("end_code", "missing_word", "exact_duplicates", "out_of_range")


def _entry(step: Any) -> dict[str, Any]:
    return {
        "step": step.id,
        "kind": step.kind,
        "step_class": step.step_class,
        "columns": list(step.columns),
        "params": dict(step.params),
    }


def _treatment(finding: Any) -> dict[str, Any] | None:
    """The catalogue's step for a finding left unknown, written from the finding itself: a code
    or a missing word made missing (its flag kept), the numbers of the outcome past what was said to
    be possible made missing, exact duplicates dropped. None for others, and
    for rows alike with nothing that marks them as copies (``n_only_in_copies``): the outcome is
    not among the columns compared, so two people of one age and town may well differ in it."""
    stats, columns = finding.statistics or {}, list(finding.columns)
    if finding.kind == "end_code" and "value" in stats:
        values = [stats["value"]]
    elif finding.kind == "missing_word" and stats.get("words"):
        values = list(stats["words"])
    elif (
        finding.kind == "exact_duplicates"
        and columns
        and (finding.counts or {}).get("n_only_in_copies", 1)
    ):
        return {"step": f"branch:{finding.id}", "kind": "drop_duplicates", "step_class": "rows",
                "columns": columns, "params": {}}  # fmt: skip
    elif finding.kind == "out_of_range" and finding.reads_outcome and (
        ends := {k: stats[v] for k, v in (("below", "low"), ("above", "high"))
                 if stats.get(v) is not None}
    ):  # fmt: skip
        return {"step": f"branch:{finding.id}", "kind": "to_missing",
                "step_class": "outcome", "columns": columns,
                "params": {**ends, "reason": "unknown"}}  # fmt: skip
    else:
        return None
    return {"step": f"branch:{finding.id}", "kind": "to_missing", "step_class": "value",
            "columns": columns[:1], "params": {"values": values, "reason": "unknown"}}  # fmt: skip


def _gone(value: Any, column: str, steps: Sequence[Any]) -> bool:
    """Whether one of the ``steps`` already makes this value of the column missing."""
    for p in (s.params for s in steps if s.kind == "to_missing" and column in s.columns):
        if value in (p.get("values") or []):
            return True
        if isinstance(value, int | float) and (
            value > p.get("above", float("inf")) or value < p.get("below", float("-inf"))
        ):
            return True
    return False


def _learns(kind: str) -> bool:
    entry = CATALOGUE.get(kind)
    return bool(entry and entry.learns)


def settled(step: Any, protected: Sequence[str]) -> bool:
    """Whether an approved step leaves no choice open: a document or a confirmed meaning says it
    is right, or it changes the outcome itself, which is another question and the person's."""
    said = any(ref.startswith(("document", "columnmeaning")) for ref in step.evidence)
    return said or bool(set(step.columns) & set(protected))


def _about(kind: str, columns: Sequence[str]) -> str:
    """A treatment as a reader names it: "age: values read as missing"."""
    named = [c for c in columns if "__" not in c] or list(columns)
    where = ", ".join(named) if len(named) <= 3 else "the table"
    return f"{where}: {STEP_WORDS.get(kind, kind.replace('_', ' '))}"


def choices_of(
    steps: Sequence[Any], findings: Sequence[Finding], protected: Sequence[str]
) -> list[dict[str, Any]]:
    """The reasonable recipes a record leaves open, each a choice with named options, every
    option a change of the approved recipe (``drop`` some steps, ``add`` others). The first
    option of each is what the approved recipe does:

    - each approved step nothing on the record settles (``settled``): as approved, or without it;
      and each step rejected for the same finding or the same columns, instead of it;
    - each finding still unknown whose standard treatment code can write (a code or a missing
      word made missing, values past what is possible made missing, exact duplicates dropped) and
      that no approved step answers: kept as it is, or treated. On the outcome these are the values
      past what it was last said to be and those in doubt (``doubted``, in words), and no choice
      once the person declined a step for them or another approved step took them out.

    A step that learns from the data never enters a recipe, so it is no option here. ``steps``:
    those of the revision, whatever their state; ``findings``: every version of the findings of
    the data version. ``about`` and ``said`` (by option) are the words for a reader."""
    approved = [s for s in steps if s.state == "approved"]
    rejected = [
        s for s in steps if s.state == "rejected" and not _learns(s.kind)
        # what a person declined to do to the outcome is another question, not another cleaning
        and s.step_class != "outcome" and not set(s.columns) & set(protected)
    ]  # fmt: skip
    choices: list[dict[str, Any]] = []
    for s in approved:
        if settled(s, protected):
            continue
        about = _about(s.kind, s.columns)
        options: dict[str, dict[str, Any]] = {
            "as approved": {"drop": [], "add": []},
            "without it": {"drop": [s.id], "add": []},
        }
        said = {"without it": f"{about}, not done"}
        for r in rejected:
            if set(r.findings) & set(s.findings) or set(r.columns) == set(s.columns):
                option = f"{r.kind} instead ({r.id})"
                options[option] = {"drop": [s.id], "add": [_entry(r)]}
                said[option] = f"{_about(r.kind, r.columns)}, instead of the step taken"
        choices.append({"finding": (s.findings or [s.id])[0], "step": s.id, "about": about,
                        "said": said, "options": options})  # fmt: skip
    declined = [s for s in steps if s.state == "rejected" and set(s.columns) & set(protected)]
    answered = {f for s in [*approved, *declined] for f in s.findings}
    ranges = [f for f in findings if f.check == "agent:valid_range" and f.source != "rejected"]
    said_last = {  # what somebody answered goes before what the contract reasoned out
        f.columns[0]: f.id
        for f in sorted(ranges, key=lambda f: f.statistics["range_source"]["kind"] != CONTRACT)
    }
    for f in latest(list(findings)):
        if f.status != "unknown" or f.kind not in PROBLEMS or f.source == "rejected":
            continue
        ranged = f.check == "agent:valid_range"
        if lineage(f, list(findings)) & answered:
            continue
        if ranged and said_last[f.columns[0]] != f.id:
            continue  # another range was given since
        treated = _treatment(f)
        if treated is not None:
            about = _about(treated["kind"], treated["columns"])
            doubted = ""
            if set(treated["columns"]) & set(protected):
                if treated["kind"] != "to_missing":
                    continue
                if not ranged:  # a range is words of its own, and no one value is in doubt
                    left = [v for v in treated["params"]["values"]
                            if not _gone(v, f.columns[0], approved)]  # fmt: skip
                    if not left:
                        continue
                    treated["params"]["values"] = left
                    values = ", ".join(map(amount, left))
                    doubted = f"{values} in {f.columns[0]}"
                    about = f"{doubted} read as missing"
                treated["step_class"] = "outcome"  # applied to the outcome and nothing else
            choices.append(
                {
                    "finding": f.id,
                    "step": None,
                    "about": about,
                    **({"doubted": doubted} if doubted else {}),
                    "said": {treated["kind"]: f"{about}, done as well"},
                    "options": {
                        "kept": {"drop": [], "add": []},
                        treated["kind"]: {"drop": [], "add": [treated]},
                    },
                }
            )
    return choices


def left_open(findings: Sequence[Finding]) -> list[Finding]:
    """The findings nobody mended or judged real, rows alike with nothing that marks them as copies
    left out: what the answer without their rows is given for, once it is locked."""
    return [
        f for f in one_doubt(latest(list(findings)))
        if f.status in ("unknown", "error") and f.source != "rejected"
        and not (f.kind == "exact_duplicates" and (f.counts or {}).get("n_only_in_copies") == 0)
    ]  # fmt: skip


def possible(choices: list[dict[str, Any]]) -> int:
    """How many ways of cleaning the choices make, the approved one among them."""
    return math.prod(len(c["options"]) for c in choices)


def ways(choices: list[dict[str, Any]]) -> Iterator[list[str]]:
    """Every way of cleaning, as the option taken of each choice: the approved one first, then
    those that change one choice, then two. A cap then cuts the ways furthest from the one
    taken, and what each choice does alone is known first."""
    names = [list(c["options"]) for c in choices]
    for changed in range(len(choices) + 1):
        for which in itertools.combinations(range(len(choices)), changed):
            for options in itertools.product(*(names[i][1:] for i in which)):
                other = dict(zip(which, options, strict=True))
                yield [other.get(i, of[0]) for i, of in enumerate(names)]


def recipe_of(
    base: list[dict[str, Any]], choices: list[dict[str, Any]], picked: Sequence[str]
) -> list[dict[str, Any]]:
    """The approved recipe with each picked option applied: its steps dropped, its steps added
    at the end, in the order of the choices."""
    options = [c["options"][name] for c, name in zip(choices, picked, strict=True)]
    dropped = {d for option in options for d in option["drop"]}
    return [e for e in base if e["step"] not in dropped] + [
        a for option in options for a in option["add"]
    ]


def rebuilt(
    parent: pd.DataFrame,
    recipe: list[dict[str, Any]],
    outcomes: Outcomes,
    kept_apart: np.ndarray | None,
    approved: Sequence[dict[str, Any]] = (),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The table ``recipe`` makes of ``parent``, as publishing would store it, and its exploration
    rows. ``kept_apart``: the rows of ``parent`` the seal keeps aside (None: no seal). Each row
    stays in the part its parent row was in: nothing is drawn again, whatever rows a recipe
    drops. A recipe that loses the row labels is refused, for its rows cannot be told apart. So is
    one where a step written as code, no longer after the steps it was ``approved`` after, learns
    from other rows: it would carry the sealed ones into the open ones."""
    for i, step in enumerate(recipe):
        if step["kind"] != CODE or recipe[: i + 1] == list(approved)[: i + 1]:
            continue
        before = apply_recipe(parent, recipe[:i], outcomes)
        apart = np.zeros(len(parent), bool) if kept_apart is None else np.asarray(kept_apart, bool)
        eligible = np.flatnonzero(~apart[parent.index.get_indexer(before.index)])
        _, signal = code_locality(before, step["params"]["code"], outcomes, seed=0,
                                  eligible=eligible)  # fmt: skip
        if signal["local"] is False:
            raise StepRefused(
                "learns_from_other_rows",
                "a step written as code learns from other rows once the steps before it change",
            )
    built = apply_recipe(parent, recipe, outcomes)
    rows = parent.index.get_indexer(built.index)
    if not built.index.is_unique or (rows < 0).any():
        raise StepRefused("rows_not_followed", "its rows cannot be followed to the seal")
    whole = table_from_bytes(table_bytes(built))
    if kept_apart is None:
        return whole, whole
    return whole, whole.loc[~np.asarray(kept_apart, dtype=bool)[rows]]


def _columns(cleaning: Cleaning) -> tuple[list[str], bool]:
    """The columns whose role is confirmed, but the outcomes; every other column when none is."""
    protected = cleaning.protected
    known = [
        c
        for c in cleaning.record.items(Column)
        if cleaning.version.id in c.based_on and c.name not in protected  # type: ignore[attr-defined]
    ]
    confirmed = [c.name for c in known if c.role_confirmed]  # type: ignore[attr-defined]
    if confirmed:
        return confirmed, True
    return [str(c) for c in cleaning.frame.columns if c not in protected], False


def _numbers(frame: pd.DataFrame, columns: list[str]) -> dict[str, Any]:
    present = [c for c in columns if c in frame.columns]
    cells = frame[present]
    out: dict[str, Any] = {
        "rows": len(frame),
        "missing_share": float(cells.isna().to_numpy().mean()) if cells.size else 0.0,
        "columns": {},
    }
    for name in present:
        values = frame[name]
        entry: dict[str, Any] = {"missing_share": float(values.isna().mean()) if len(values) else 0}
        numbers = pd.to_numeric(values, errors="coerce")
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            median = numbers.median()
            entry["median"] = None if pd.isna(median) else float(median)
        out["columns"][name] = entry
    return out


def _moved(values: list[float | None], relative: bool, limit: float) -> bool:
    if any(v is None for v in values):
        return not all(v is None for v in values)
    low, high = min(values), max(values)  # type: ignore[type-var]
    if not relative:
        return high - low > limit
    scale = max(abs(low), abs(high))  # type: ignore[arg-type]
    return scale > 0 and (high - low) / scale > limit


def _limitations(
    universes: list[dict[str, Any]], columns: list[str], p: Params
) -> list[dict[str, Any]]:
    numbers = [u["numbers"] for u in universes]
    out: list[dict[str, Any]] = []

    def note(number: str, values: list, column: str | None = None) -> None:
        shown = [v for v in values if v is not None]
        out.append(
            {
                "kind": "multiverse",
                "number": number,
                **({"column": column} if column else {}),
                "low": min(shown) if shown else None,
                "high": max(shown) if shown else None,
            }
        )

    rows = [n["rows"] for n in numbers]
    if _moved(rows, True, p.rows_shift):
        note("rows", rows)
    missing = [n["missing_share"] for n in numbers]
    if _moved(missing, False, p.missing_shift):
        note("missing_share", missing)
    for name in columns:
        entries = [n["columns"].get(name, {}) for n in numbers]
        share = [e.get("missing_share") for e in entries]
        if _moved(share, False, p.missing_shift):
            note("missing_share", share, name)
        if any("median" in e for e in entries):
            medians = [e.get("median") for e in entries]
            if _moved(medians, True, p.median_shift):
                note("median", medians, name)
    return out


def multiverse(cleaning: Cleaning, cap: int | None = None) -> Multiverse:
    """The main numbers under every combination of the branches' recipes, recorded. ``cap``: the
    cleaning's ``universe_cap`` unless given."""
    p: Params = cleaning.p
    cap = p.universe_cap if cap is None else cap
    own = [f for f in cleaning.record.items(Finding) if cleaning.version.id in f.based_on]
    choices = [
        c for c in choices_of(cleaning.steps(), own, cleaning.protected)  # type: ignore[arg-type]
        # what is done to the outcome moves no number here: Execution takes it
        if not any(a["step_class"] == "outcome" for o in c["options"].values() for a in o["add"])
    ]  # fmt: skip
    combinations = possible(choices)
    columns, confirmed = _columns(cleaning)
    universes: list[dict[str, Any]] = []
    base = cleaning.recipe()
    for picked in itertools.islice(ways(choices), cap):
        recipe = recipe_of(base, choices, picked)
        frame = apply_recipe(cleaning.frame, recipe, cleaning.protected)
        frame = cleaning.exploration(frame)
        frame = frame.drop(columns=[o for o in cleaning.protected if o in frame.columns])
        universes.append(
            {
                "choice": {c["finding"]: name for c, name in zip(choices, picked, strict=True)},
                "recipe_sha256": recipe_sha256(recipe),
                "steps": [e["step"] for e in recipe],
                "numbers": _numbers(frame, columns),
            }
        )
    limitations = _limitations(universes, columns, p)
    if combinations > cap:
        limitations.append(
            {"kind": MULTIVERSE_CAPPED, "combinations": combinations, "computed": cap}
        )
    made = Multiverse(
        dataset_version=cleaning.version.id,
        choices=choices,
        combinations=combinations,
        cap=cap,
        universes=universes,
        columns=columns if confirmed else [],
        limitations=limitations,
        based_on=[cleaning.version.id],
    )
    return cleaning._append(made)  # type: ignore[return-value]


# ---- the options of one finding, side by side --------------------------------------------------


SHOWN_KEYS = ("kind", "columns", "params")


def spelling_variants(cells: pd.Series) -> dict[str, str]:
    """For a text column: each spelling that differs from a more common one only by letter case
    or spaces, mapped to that most common spelling (the first in order on a tie). Written out as
    the mapping of a ``map_values`` step, it changes only those cells and stays row by row; empty
    when no two spellings meet."""
    if pd.api.types.is_numeric_dtype(cells) or pd.api.types.is_bool_dtype(cells):
        return {}
    text = cells.dropna().astype(str)
    if text.empty:
        return {}
    counts = text.value_counts()
    key = counts.index.to_series().str.strip().str.replace(r"\s+", " ", regex=True).str.casefold()
    mapping: dict[str, str] = {}
    for _, group in counts.groupby(key.to_numpy(), sort=False):
        if len(group) < 2:
            continue
        best = sorted(group.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        mapping.update({str(v): str(best) for v in group.index if v != best})
    return mapping


def treatment_options(
    cleaning: Cleaning, finding_ids: list[str]
) -> dict[str, list[dict[str, Any]]]:
    """What can be done about each finding, measured before anyone decides: keeping it as it is,
    and the standard treatment the catalogue offers for its kind (a code or a missing word made
    missing, its flag kept so nothing is lost; exact duplicates dropped) and, in a text column,
    its spellings that differ only by case or spaces mapped to the common one, each with its effect
    on the exploration rows (rows and cells changed, the finding's columns before and after).
    The outcome is never read. A kind with no standard treatment has only "keep": a step for it
    is written as code."""
    findings = {i: cleaning.finding(i) for i in finding_ids}  # an unknown id is refused first
    # the rows every option starts from are built once, whatever the number of findings
    base = cleaning.exploration(
        apply_recipe(cleaning.frame, cleaning.recipe(), cleaning.protected)
    ).drop(columns=[o for o in cleaning.protected if o in cleaning.frame.columns])
    return {i: _options(cleaning, f, base) for i, f in findings.items()}


def _options(cleaning: Cleaning, finding: Finding, base: pd.DataFrame) -> list[dict[str, Any]]:
    from logos_dataset.impact import frame_change, summary

    columns = [c for c in finding.columns if c in base.columns]
    treated = _treatment(finding)
    steps: list[tuple[str, dict[str, Any] | None]] = [("keep", None)]
    # a column an approved step took away leaves nothing to treat
    if treated is not None and set(treated["columns"]) <= set(base.columns):
        steps.append((treated["kind"], treated))
    for column in columns[:1]:
        mapping = spelling_variants(base[column])
        if mapping:
            steps.append(
                (
                    "map_values",
                    {
                        "step": f"branch:{finding.id}:spelling",
                        "kind": "map_values",
                        "step_class": "value",
                        "columns": [column],
                        "params": {"mapping": mapping},
                    },
                )  # fmt: skip
            )
    out = []
    for name, step in steps:
        after = base if step is None else apply_recipe(base, [step], cleaning.protected)
        out.append(
            {
                "option": name,
                "step": None if step is None else {k: step[k] for k in SHOWN_KEYS},
                "change": frame_change(base, after, cleaning.protected),
                "columns": {c: summary(after[c], cleaning.p.min_cell) for c in columns[:4]},
            }
        )
    return out
