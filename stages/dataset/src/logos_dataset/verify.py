"""Whether a clean version is clean, by the four conditions code can check.

1. ``findings``: every finding of the data version has a treatment: fixed by a step of the
   recipe (the step answers it and the suite run on layer 2 no longer finds it), kept as a
   signal, rejected with evidence, or unknown and listed as a limitation. A finding classified
   as an error that no step fixes fails the condition. So does a finding a step answers that the
   suite run on layer 2 cannot see (it reads the outcome, or the agent added it): it is not
   checked again, and listed as a limitation.
2. ``steps``: every step of the recipe keeps the outcome rule, and passed the row-locality test,
   or only drops copies of rows that stay. A step written as code that dropped rows before such
   steps were tested was measured by its effect alone: a limitation says so. A step that learns
   from the data fails, whoever approved it: layer 2 learns no parameter, such a step is fitted in
   the fold.
3. ``rebuild``: layer 2 built again in a new process from layer 0 and the recipe has the hash
   recorded, and the recipe has the hash recorded. A recipe with a step written as code is built
   again by running that code again in the sandbox, never from what a run kept; such a step only
   guarantees that it can be built again, and the label lists that as a limitation.
4. ``rerun``: the suite run again on layer 2 finds nothing new that is not handled. A finding a
   step answered and layer 2 still shows is new too. A new finding is recorded; once classified
   or rejected it is handled.

A finding is fixed when a step names it or works on its column, and its own condition, counted
again on layer 2 (``recheck``), holds for no row; for a kind with no count, when the rerun spoke of
its column and did not find it. One that went with no step on its column keeps its status. A recipe
that can no longer be applied is recorded as not rebuilt, with the steps to withdraw. The ``steps``
condition gives, for each step, the rows it dropped, the cells it changed and the columns it
dropped and added, and the label gives the totals.

The coverage card is no condition: every kind of error it does not check is a limitation. The
label says "Clean vN by checks X, K limitations left", K being the unknown findings that touch
the question (``coverage.columns_in_use``; the others are on the card under ``see_also``) plus the
kinds of error not checked; or which conditions do not hold. Findings that relate a column to the
outcome are hypotheses for the picture story, not problems of the data, and are no limitation."""

from __future__ import annotations

from typing import Any

import pandas as pd
from pandas.api.types import is_numeric_dtype

from logos_data.objects import CleanVersion, Finding, Verification
from logos_data.reads import date_orders_of
from logos_dataset.cleaning import Cleaning
from logos_dataset.cleaning import latest as newest
from logos_dataset.coverage import INFORMATIONAL, unchecked
from logos_dataset.decisions import same_code
from logos_dataset.dictionary import roles_of
from logos_dataset.findings import SKIPPED
from logos_dataset.impact import findings_of, frame_change, signature
from logos_dataset.layers import frame_sha256
from logos_dataset.profile import profile
from logos_dataset.rebuild import (
    RebuildError,
    readable_from_bytes,
    rebuild_elsewhere,
    recipe_sha256,
)
from logos_dataset.recheck import COUNTS, recheck, unit_left
from logos_dataset.steps import (
    CATALOGUE,
    CODE,
    ROWS_BY_IMPACT,
    StepRefused,
    apply_recipe,
    apply_step,
    fresh,
    outcome_rule,
)
from logos_dataset.suite import unit_rows

CODE_LIMITATION = "code_step_rebuild_only"
CODE_LIMITATION_TEXT = (
    "A step the agent wrote as code is only rebuildable: run again in the sandbox it gives the "
    "same digest, with none of the other guarantees of a catalogue step"
)
UNTESTED_LIMITATION = "rows_code_not_tested"
UNTESTED_LIMITATION_TEXT = (
    "A step written as code that drops rows was approved before such steps were tested for "
    "learning from the other rows: it may carry the rows kept aside into the table. Propose the "
    "same code again to test it"
)
READ_LIMITATION = "file_reads_differently"
READ_LIMITATION_TEXT = (
    "The original file now reads into a table that differs from the one first checked, so the "
    "checks may describe values that changed; the cleaned table itself is rebuilt the same"
)

NAMES = {
    "findings": "every finding has a treatment",
    "steps": "no step learns from the data or touches the relation with the outcome",
    "rebuild": "rebuilt from the source and the recipe",
    "rerun": "running the checks again finds nothing new left untreated",
}


def _problems(findings: list[Finding]) -> list[Finding]:
    return [f for f in findings if f.kind not in INFORMATIONAL]


def _claimed(cleaning: Cleaning, version: CleanVersion) -> set[str]:
    """The findings the steps of the recipe say they answer."""
    claimed: set[str] = set()
    for entry in version.recipe:
        step = cleaning.step(entry["step"])
        claimed.update(step.findings)
    return claimed


def _answered(f: Finding, claimed: set[str]) -> bool:
    return bool({f.id, *f.based_on} & claimed)


def _unit_left(cleaning: Cleaning, table: pd.DataFrame, f: Finding) -> int | None:
    """How many of the rows a finding of two units is about, or rows beside them, are in the wrong
    one in ``table``: each row before and after, on the rows the check read. None when those rows
    cannot be found again: nothing then says they were put right."""
    column, rows = f.columns[0], cleaning.frame
    if column not in table.columns:
        return 0
    if f.part == "exploration":
        rows = cleaning.exploration(rows)
    outcomes = cleaning.protected
    if f.reads_outcome:  # the finding is on this one of the outcomes
        outcomes = [column, *(o for o in outcomes if o != column)]
    view = profile(cleaning.ingested, outcomes, cleaning.p,
                   roles_of(cleaning.record, cleaning.version.id),
                   date_orders_of(cleaning.record, cleaning.version.id)).view  # fmt: skip
    marked = unit_rows(view, rows, f, cleaning.p)
    cells = table.loc[table.index.isin(rows.index), column]
    now, was = (pd.to_numeric(x, errors="coerce") for x in (cells, rows[column]))
    # a cell that was a number and is now filled with something else is not an emptied one
    unread = cells.notna() & now.isna() & was.reindex(cells.index).notna()
    if marked is None or not len(now) or unread.any():
        return None
    return unit_left(was, now, marked, f.statistics["power"], f.statistics["side"])


def _treatments(
    cleaning: Cleaning,
    version: CleanVersion,
    found: list[Finding],
    table: pd.DataFrame | None = None,
) -> tuple[dict, list[Finding], list[Finding]]:
    claimed = _claimed(cleaning, version)
    every = cleaning.findings()
    still = {signature(f) for f in _problems(found)}
    # a check that could not run on layer 2 is silent, not a proof that a step fixed its finding:
    # skipped on the columns it names, or on every column when it names none
    layer1 = set(cleaning.frame.columns)
    whole = {f.check for f in found if f.kind == SKIPPED and not f.columns}
    on_columns = {(f.check, c) for f in found if f.kind == SKIPPED for c in f.columns}

    def rechecked(f: Finding) -> bool:
        if f.source == "agent" or f.reads_outcome or f.check in whole:
            return False
        return not any((f.check, c) in on_columns for c in f.columns)

    def ran_on(f: Finding) -> bool:
        """The check spoke of the column again (a clear counts), or, for a check over several
        columns (a spread of scales between two), ran on layer 2 and named other columns: a
        kind whose check falls silent on a column it no longer fits has a count (``COUNTS``)."""
        if not f.columns:
            return False
        ran = [g for g in found if g.check == f.check and g.kind != SKIPPED]
        return any(f.columns[0] in g.columns for g in ran) or (len(f.columns) > 1 and bool(ran))

    def stepped(f: Finding) -> bool:
        """An approved step of the recipe names the finding and works on its columns: a step
        that changes nothing is refused when proposed, so it changed them. A finding of the agent
        is also treated by the column a step made to mark its rows."""
        lineage = {f.id, *f.based_on}
        return any(
            lineage & set(cleaning.step(e["step"]).findings)
            and (
                set(cleaning.step(e["step"]).columns) & set(f.columns)
                or (f.source == "agent" and set(cleaning.step(e["step"]).columns) - layer1)
            )
            for e in version.recipe
        )

    def same_type(f: Finding) -> bool:
        """The columns are in layer 2 as numbers or as text, like before: a check that says
        nothing when it finds nothing still read them, so its silence is an answer."""
        before = cleaning.frame
        return table is not None and all(
            c in table.columns
            and c in before.columns
            and is_numeric_dtype(table[c]) == is_numeric_dtype(before[c])
            for c in f.columns
        )

    def verdict(f: Finding) -> str:
        """``fixed``, ``present`` or ``unseen``: a count of the finding's own condition on
        layer 2 where its kind has one (``recheck``), else the rerun's word on its column."""
        # a pile at an end that is the rows of a code is counted as that code
        if table is not None and f.kind == "unit_scale" and f.statistics.get("bound") is not None:
            count = _unit_left(cleaning, table, f)
        else:
            # a finding of the rows open to a look is counted on those: the rest stay unread
            seen = cleaning.exploration(table) if table is not None and f.part == "exploration" \
                else table  # fmt: skip
            count = None if seen is None else recheck(seen, same_code(f, every) or f)
        if count is not None:
            detail["rechecked"][f.id] = count
            return "fixed" if count == 0 else "present"
        if f.source == "agent" and stepped(f):
            # no check of the library to run again: its step is the treatment, said as such
            detail["treated_by_step"].append(f.id)
            return "fixed"
        # a kind with a count that cannot be taken here (a compared column is gone) is not seen:
        # the rerun's word on the columns left is about another table
        if not rechecked(f) or (table is not None and f.kind in COUNTS):
            return "unseen"
        if signature(f) in still:
            return "present"
        return "fixed" if ran_on(f) or (stepped(f) and same_type(f)) else "unseen"

    touched = {c for entry in version.recipe for c in cleaning.step(entry["step"]).columns}
    kept = cleaning.kept()
    detail: dict[str, Any] = {
        "fixed": 0,
        "signal": 0,
        "kept": 0,
        "rejected": 0,
        "unknown": 0,
        "errors_unfixed": [],
        "not_rechecked": [],
        "treated_by_step": [],
        "fixed_ids": [],
        "rechecked": {},
    }
    unknown: list[Finding] = []
    unseen: list[Finding] = []
    for f in _problems(cleaning.findings()):
        if f.source == "rejected":
            detail["rejected"] += 1
            continue
        seen = verdict(f)
        if _answered(f, claimed) and seen == "unseen":
            # the rerun reads no outcome, runs no check of the agent, or fell silent on the
            # column: its silence says nothing
            unseen.append(f)
            if f.id in kept:  # kept as it was last judged: closed, and still told as unseen
                detail["kept"] += 1
            else:
                detail["not_rechecked"].append(f.id)
        elif _answered(f, claimed) and seen == "fixed":
            detail["fixed"] += 1
            detail["fixed_ids"].append(f.id)
        elif f.status == "signal":
            detail["signal"] += 1
        elif {f.id, *f.based_on} & kept:
            detail["kept"] += 1
        elif seen == "fixed" and set(f.columns[:1]) & touched:
            # a step on its column that does not name it, and the condition is gone
            detail["fixed"] += 1
            detail["fixed_ids"].append(f.id)
        elif f.status == "error":
            detail["errors_unfixed"].append(f.id)
        else:
            detail["unknown"] += 1
            unknown.append(f)
    return detail, unknown, unseen


def _steps(cleaning: Cleaning, version: CleanVersion) -> dict[str, Any]:
    failing = []
    for entry in version.recipe:
        step = cleaning.step(entry["step"])
        local = step.locality.get("local")  # type: ignore[attr-defined]
        try:
            for outcome in version.outcome_columns():
                outcome_rule(step.kind, step.columns, step.params, outcome, step.derived_from)  # type: ignore[attr-defined]
        except StepRefused as refused:
            failing.append({"step": step.id, "reason": refused.reason})
            continue
        if step.kind in CATALOGUE and CATALOGUE[step.kind].learns:  # type: ignore[attr-defined]
            failing.append({"step": step.id, "reason": "learns_from_the_data"})
        elif not (local is True or (local is None and step.step_class == "rows")):  # type: ignore[attr-defined]
            failing.append({"step": step.id, "reason": "no_locality_pass"})
        elif step.kind == CODE and step.locality.get("reason") == ROWS_BY_IMPACT:  # type: ignore[attr-defined]
            cleaning.add_limitation(UNTESTED_LIMITATION, UNTESTED_LIMITATION_TEXT)
    return {
        "holds": not failing,
        "failing": failing,
        "steps": len(version.recipe),
        "changes": _changes(cleaning, version),
    }


def _changes(cleaning: Cleaning, version: CleanVersion) -> list[dict[str, Any]]:
    """What each step of the recipe changed, applied in turn to layer 1."""
    out: list[dict[str, Any]] = []
    frame = cleaning.frame
    outcomes = version.outcome_columns()
    for entry in version.recipe:
        try:
            after = apply_step(frame, entry, outcomes)
        except StepRefused:
            break  # the rebuild condition reports a step that cannot be applied
        change = frame_change(frame, after, outcomes)
        out.append(
            {
                "step": entry["step"],
                "kind": entry["kind"],
                "rows_dropped": change["rows_dropped"],
                "cells_changed": change["cells_changed"],
                "columns_dropped": change["columns_removed"],
                "columns_added": change["columns_added"],
                "columns_changed": [c for c, n in change["cells_by_column"].items() if n],
            }
        )
        frame = after
    return out


def _changed_text(changes: list[dict[str, Any]]) -> str:
    rows = sum(c["rows_dropped"] for c in changes)
    cells = sum(c["cells_changed"] for c in changes)
    columns = sum(len(c["columns_dropped"]) for c in changes)
    return (
        f"changed: {rows} rows dropped, {cells} cells changed, {columns} columns dropped "
        f"by {len(changes)} steps"
    )


def _same_rows(f: Finding, before: list[Finding]) -> bool:
    """Whether ``f`` counts no more repeated rows than one of ``before``, over its columns and
    those the steps added."""
    return any(
        f.kind == old.kind
        and set(old.columns) <= set(f.columns)
        and f.counts.get("n_duplicates", 0) <= old.counts.get("n_duplicates", -1)
        for old in before
    )


def _rerun(
    cleaning: Cleaning, version: CleanVersion, found: list[Finding], added: set[str]
) -> tuple[dict[str, Any], list[Finding]]:
    # a finding of layer 1 is known on layer 2 unless a step answered it: then layer 2 must not
    # show it, and showing it is new
    claimed = _claimed(cleaning, version)
    known = {
        signature(f)
        for f in _problems(cleaning.findings())
        if f.source == "rejected" or not _answered(f, claimed)
    }
    # the rows that repeat, already weighed on layer 1: a column a step added renames none of them
    repeated = [
        f
        for f in _problems(cleaning.findings())
        if f.check == "exact_duplicates" and signature(f) in known
    ]
    recorded = [f for f in cleaning.record.items(Finding) if version.id in f.based_on]
    latest = newest(recorded)
    kept = cleaning.kept()
    handled = {
        signature(f)
        for f in latest
        if f.status != "unknown" or f.source == "rejected" or f.reason or {f.id, *f.based_on} & kept
    }
    new: list[Finding] = []
    consequences: list[Finding] = []
    for f in _problems(found):
        if signature(f) in known or (f.check == "exact_duplicates" and _same_rows(f, repeated)):
            continue
        mine = Finding(**{**f.model_dump(exclude={"id", "based_on"}), "based_on": [version.id]})
        if not any(r.id == mine.id or mine.id in r.based_on for r in recorded):
            cleaning.record.append(mine)
        if signature(f) in handled:
            continue
        # on columns an approved step made: a consequence of that step, carried, not new
        if f.columns and set(f.columns) <= added:
            consequences.append(mine)
        else:
            new.append(mine)
    detail = {
        "holds": not new,
        "findings_tier2": len(_problems(found)),
        "new_unhandled": [
            {"id": f.id, "check": f.check, "kind": f.kind, "columns": f.columns} for f in new
        ],
        "consequences": [
            {"id": f.id, "check": f.check, "kind": f.kind, "columns": f.columns}
            for f in consequences
        ],
    }
    return detail, new


def _not_built(cleaning: Cleaning, version: CleanVersion, error: Exception) -> Verification:
    """The verification of a recipe that can no longer be applied (an outcome declared after a
    step changed it): the rebuild does not hold, and the steps to withdraw are named."""
    failing = [{"step": s, "reason": "cannot_be_applied"} for s in cleaning.failing()]
    result = Verification(
        clean_version=version.id,
        conditions=[
            {"name": "steps", "holds": False, "failing": failing, "steps": len(version.recipe),
             "changes": []},
            {"name": "rebuild", "holds": False, "error": str(error)},
        ],
        rebuilt_sha256=None,
        limitations=[],
        clean=False,
        label=f"Not clean v{version.number}: {len(failing)} steps can no longer be applied",
        based_on=[version.id],
    )  # fmt: skip
    cleaning.record.append(result)
    return result


def verify(cleaning: Cleaning, version: CleanVersion) -> Verification:
    """The five conditions on ``version``, recorded with its label. Layer 2 is built again
    with every outcome the version's steps were kept from (``outcome_columns``) hidden, and the
    raw file read with the header the data version was read with."""
    outcomes = version.outcome_columns()
    try:
        table = cleaning.tier2(version)
    except (StepRefused, KeyError) as error:
        return _not_built(cleaning, version, error)
    found = findings_of(
        table,
        cleaning.version,
        cleaning.ingested.readable,
        [*outcomes, *cleaning.protected],
        cleaning.p,
    )
    treated, unknown, unseen = _treatments(cleaning, version, found, table)
    holds = not treated["errors_unfixed"] and not treated["not_rechecked"]
    conditions: list[dict[str, Any]] = [{"name": "findings", "holds": holds, **treated}]
    conditions.append({"name": "steps", **_steps(cleaning, version)})
    rebuilt: str | None = None
    try:
        data = cleaning.record.raw(cleaning.version.raw_sha256)
        name = str(cleaning.version.reader_options["file_name"])
        header = cleaning.version.reader_options.get("header")
        code = sum(1 for e in version.recipe if e["kind"] == CODE)
        if code:
            # the code runs only in the sandbox: layer 1 in a new process, then the recipe with
            # every step written as code run again there
            built = rebuild_elsewhere(data, name, [], outcomes, header)
            with fresh():
                rebuilt = frame_sha256(
                    apply_recipe(
                        readable_from_bytes(data, name, header).frame, version.recipe, outcomes
                    )
                )
            cleaning.add_limitation(CODE_LIMITATION, CODE_LIMITATION_TEXT)
        else:
            built = rebuild_elsewhere(data, name, version.recipe, outcomes, header)
            rebuilt = built["tier2_sha256"]
        recipe_same = recipe_sha256(version.recipe) == version.recipe_sha256
        read_same = built["tier1_sha256"] == version.tier1_sha256
        if not read_same and rebuilt == version.tier2_sha256:
            cleaning.add_limitation(READ_LIMITATION, READ_LIMITATION_TEXT)
        conditions.append(
            {
                "name": "rebuild",
                "holds": rebuilt == version.tier2_sha256 and recipe_same,
                "recorded_sha256": version.tier2_sha256,
                "rebuilt_sha256": rebuilt,
                "recipe_matches": recipe_same,
                "tier1_matches": read_same,
                **({"code_steps": code, "rebuilt_in": "sandbox"} if code else {}),
            }
        )
    except (RebuildError, StepRefused, KeyError) as error:
        conditions.append({"name": "rebuild", "holds": False, "error": str(error)})
    made = next(c for c in conditions if c["name"] == "steps")["changes"]
    # what a step made or rewrote: a finding there afterwards is that step's consequence
    added = {c for change in made for c in (*change["columns_added"], *change["columns_changed"])}
    rerun, _new = _rerun(cleaning, version, found, added)
    conditions.append({"name": "rerun", **rerun})
    card = cleaning.coverage(version=version, unknown=unknown)
    aside = {e["id"] for e in card.see_also}
    unknown = [f for f in unknown if f.id not in aside]
    gaps = unchecked(card)
    limitations = [
        {
            "kind": "finding",
            "id": f.id,
            "check": f.check,
            "finding": f.kind,
            "columns": f.columns,
            **({"note": "not checked again"} if f in unseen else {}),
        }
        for f in [*unknown, *unseen]
    ] + [{"kind": "coverage", "error": e["kind"], "name": e["name"]} for e in gaps]
    # what the rerun still finds goes to the handoff with the version: no data is clean on every
    # check; a finding on a column a step made names that step's consequence
    limitations += [
        {"kind": "finding", "id": f["id"], "check": f["check"], "finding": f["kind"],
         "columns": f["columns"], "note": note}
        for key, note in (("new_unhandled", "found again after the recipe"),
                          ("consequences", "a consequence of an approved step"))
        for f in rerun[key]
    ]  # fmt: skip
    limitations += [
        {
            "kind": "limitation",
            "id": x.id,
            "limitation": x.kind,
            "text": x.text,
            "columns": list(x.columns),
        }  # fmt: skip
        for x in cleaning.limitations()
    ]
    failing = [c["name"] for c in conditions if not c["holds"]]
    changed = _changed_text(next(c for c in conditions if c["name"] == "steps")["changes"])
    if failing:
        label = f"Not clean v{version.number}: not met " + "; ".join(
            f"{name} ({NAMES[name]})" for name in failing
        )
    else:
        label = (
            f"Clean v{version.number} by checks {version.suite_version}, "
            f"{len(limitations)} limitations left"
        )
    label += f"; {changed}"
    result = Verification(
        clean_version=version.id,
        conditions=conditions,
        rebuilt_sha256=rebuilt,
        limitations=limitations,
        clean=not failing,
        label=label,
        based_on=[version.id, card.id],
    )
    cleaning.record.append(result)
    return result
