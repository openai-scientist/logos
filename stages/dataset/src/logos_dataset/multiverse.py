"""The cleaning multiverse, at its smallest: the main numbers of a data version under every
combination of the reasonable recipes it offers.

The choices are the ones the record leaves open (``_choices``): every approved step against
leaving it out or taking a step rejected for the same finding instead, and every finding still
unknown whose standard treatment code can write against keeping it as it is. With none, there is
one universe: the approved steps. At most ``universe_cap`` universes are computed; more is a
limitation. The cap and the shifts that make a limitation are the cleaning's own ``Params``.

The numbers are the rows, the missing share and, for each column whose role is confirmed (every
column but the outcome while none is), its missing share and its median, on the exploration rows
(all rows with no seal). The outcome is never read: the steps run without it and its column is
dropped. A number that moves much between universes is a limitation."""

from __future__ import annotations

import itertools
import math
from typing import Any

import pandas as pd

from logos_data.objects import Column, Finding, Multiverse
from logos_data.params import Params
from logos_dataset.cleaning import Cleaning
from logos_dataset.rebuild import recipe_sha256
from logos_dataset.steps import CATALOGUE, apply_recipe

#: The limitation of a run cut at its cap; the handoff states it (``handoff.cleaning_capped``).
MULTIVERSE_CAPPED = "multiverse_capped"
#: kinds of finding whose standard treatment code can write out from the finding alone
PROBLEMS = ("end_code", "zero_at_end", "missing_word", "exact_duplicates")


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
    or a missing word made missing (its flag kept), exact duplicates dropped. None for others."""
    stats, columns = finding.statistics or {}, list(finding.columns)
    if finding.kind in ("end_code", "zero_at_end") and "value" in stats:
        values = [stats["value"]]
    elif finding.kind == "missing_word" and stats.get("words"):
        values = list(stats["words"])
    elif finding.kind == "exact_duplicates" and columns:
        return {"step": f"branch:{finding.id}", "kind": "drop_duplicates", "step_class": "rows",
                "columns": columns, "params": {}}  # fmt: skip
    else:
        return None
    return {"step": f"branch:{finding.id}", "kind": "to_missing", "step_class": "value",
            "columns": columns[:1], "params": {"values": values, "reason": "unknown"}}  # fmt: skip


def _learns(kind: str) -> bool:
    entry = CATALOGUE.get(kind)
    return bool(entry and entry.learns)


def _choices(cleaning: Cleaning) -> list[dict[str, Any]]:
    """The reasonable recipes the record leaves open, each a choice with named options, every
    option a change of the approved recipe (``drop`` some steps, ``add`` others):

    - each approved step that answers a finding: as approved, or without it; and each step
      rejected for the same finding or the same columns, instead of it;
    - each finding still unknown whose standard treatment code can write (a code or a missing
      word made missing, exact duplicates dropped) and that no approved step answers: kept as
      it is, or treated.

    A step that learns from the data never enters a recipe, so it is no option here."""
    steps = cleaning.steps()
    approved = [s for s in steps if s.state == "approved"]
    rejected = [s for s in steps if s.state == "rejected" and not _learns(s.kind)]
    choices: list[dict[str, Any]] = []
    for s in approved:
        options: dict[str, dict[str, Any]] = {
            "as approved": {"drop": [], "add": []},
            "without it": {"drop": [s.id], "add": []},
        }
        for r in rejected:
            if set(r.findings) & set(s.findings) or set(r.columns) == set(s.columns):
                options[f"{r.kind} instead ({r.id})"] = {"drop": [s.id], "add": [_entry(r)]}
        choices.append({"finding": (s.findings or [s.id])[0], "step": s.id, "options": options})
    answered = {f for s in approved for f in s.findings}
    for f in cleaning.findings():
        if f.status != "unknown" or f.kind not in PROBLEMS or f.id in answered:
            continue
        if set(f.columns) & set(cleaning.protected):
            continue
        treated = _treatment(f)
        if treated is not None:
            choices.append(
                {
                    "finding": f.id,
                    "step": None,
                    "options": {
                        "kept": {"drop": [], "add": []},
                        treated["kind"]: {"drop": [], "add": [treated]},
                    },
                }
            )
    return choices


def _recipe(base: list[dict[str, Any]], picked: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The approved recipe with each picked option applied: its steps dropped, its steps added
    at the end, in the order of the choices."""
    dropped = {d for option in picked for d in option["drop"]}
    return [e for e in base if e["step"] not in dropped] + [
        a for option in picked for a in option["add"]
    ]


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
    choices = _choices(cleaning)
    combinations = math.prod(len(c["options"]) for c in choices)
    columns, confirmed = _columns(cleaning)
    universes: list[dict[str, Any]] = []
    base = cleaning.recipe()
    for picked in itertools.islice(itertools.product(*(c["options"] for c in choices)), cap):
        recipe = _recipe(
            base, [c["options"][name] for c, name in zip(choices, picked, strict=True)]
        )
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
    is written as code (``data_propose_code_step``)."""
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
