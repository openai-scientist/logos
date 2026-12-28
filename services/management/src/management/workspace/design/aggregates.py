"""The counts and spreads the power step reads, and what the analysis plan reports before any result
(the share missing of each column it reads, the balance of the two groups on what it adjusts for,
the levels of each categorical column a model fits), computed on the data host and kept in the
design Workspace's record (``design.aggregates``).

Nothing here reads the relation the design tests: the size of each group is counted on the rows
the design will answer on (the group columns only), and the spread or the share of the outcome is
read on the exploration rows alone, pooled over both groups, never on the sealed part. So a blind
analysis stays blind and the sealed rows stay unread. The record holds counts, the spread or
share, and for a continuous outcome up to 400 quantiles of it (pooled, no group, no other column):
the power of a comparison of two means is simulated from that shape. On few exploration rows
those quantiles are nearly every outcome value, though never tied to a row; the plan keeps only
their hash and a summary."""

from __future__ import annotations

import hashlib
import json
from typing import Any
from uuid import UUID

import numpy as np
import pandas as pd
from fastapi.concurrency import run_in_threadpool
from logos_data.cells import is_class, main_unit, unit_codes
from logos_design.model import Protocol, RowFilter

from management.core.errors import APIError
from management.workspace.data import service as data_service
from management.workspace.data.tables import ParentUnreadable
from management.workspace.design import facts

KIND = "design.aggregates"
NEEDS = (
    "compare_groups",
    "describe",
    "predict",
    "compare_methods",
    "ablation",
    "forecast",
    "cluster",
)


def key_of(protocol: Protocol) -> str | None:
    """What the aggregates were computed for: the clean version, the outcome, the groups and the
    rows answered on. None when the question needs none."""
    if protocol.question_type not in NEEDS:
        return None
    d = protocol.decisions
    body = {
        "clean": protocol.data.clean_version_id,
        "outcome": d.outcome or protocol.data.outcome,
        "groups": None if d.groups is None else d.groups.model_dump(mode="json"),
        **({"exposure": d.exposure.column} if d.exposure is not None else {}),
        "part": protocol.strategy.part if protocol.strategy is not None else protocol.level,
        "columns": sorted(set(protocol.features) | set(protocol.adjust_for)),
        "version": 4,
        # rows that repeat a unit: how alike they are is read too
        **({"units": by} if (by := protocol.validation.group_by) else {}),
    }
    text = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _mask(table: pd.DataFrame, filters: list[RowFilter]) -> np.ndarray:
    keep = np.ones(len(table), dtype=bool)
    for f in filters:
        column = table[f.column]
        if f.op == "is_missing":
            keep &= column.isna().to_numpy()
            continue
        keep &= column.notna().to_numpy()  # as the harness: a blank satisfies no other filter
        if f.op == "in":
            keep &= column.isin(f.value).to_numpy()
        elif f.op == "not_in":
            keep &= ~column.isin(f.value).to_numpy()
        elif f.op == "==":
            keep &= (column == f.value).to_numpy()
        elif f.op == "!=":
            keep &= (column != f.value).to_numpy()
        else:
            numbers = pd.to_numeric(column, errors="coerce")
            value = float(f.value)
            compare = {
                "<": numbers < value,
                "<=": numbers <= value,
                ">": numbers > value,
                ">=": numbers >= value,
            }[f.op]
            keep &= compare.fillna(False).to_numpy()
    return keep


def compute(record, protocol: Protocol) -> dict[str, Any]:
    """On the data host: the counts of the rows answered on and the pooled spread or share of the
    outcome on the exploration rows."""
    work = data_service.cleaning(record)
    version = work.clean_version(protocol.data.clean_version_id)
    whole = work.tier2(version)
    return _compute(whole, work.exploration(whole), protocol)


def _compute(whole: pd.DataFrame, explore: pd.DataFrame, protocol: Protocol) -> dict[str, Any]:
    part = protocol.strategy.part if protocol.strategy is not None else "all_rows"
    if part == "sealed_part":
        answered = whole.loc[~whole.index.isin(explore.index)]
    elif part == "exploration_rows":
        answered = explore
    else:
        answered = whole
    d = protocol.decisions
    outcome = d.outcome or protocol.data.outcome
    found: dict[str, Any] = {"rows_answered": int(len(answered))}
    if outcome is None or outcome not in explore.columns:
        found.update(_plan_facts(protocol, answered, explore, outcome, part))
        return found
    values = explore[outcome]
    binary = protocol.data.outcome_kind == "binary"
    if binary:
        known = values.dropna()
        share = float(is_class(known, protocol.data.positive_class).mean()) if len(known) else None
        if share is not None:
            found["p_a"] = found["p_b"] = round(share, 6)
            found["share_rows"] = int(len(known))
    else:
        numbers = pd.to_numeric(values, errors="coerce").dropna()
        if len(numbers) >= 2:
            found["sd"] = round(float(numbers.std(ddof=1)), 6)
            # the shape of the outcome alone (pooled, no relation): the power of a comparison
            # of two means is simulated from it, so a skew is not hidden by its spread
            k = min(len(numbers), 400)
            levels = (np.arange(k) + 0.5) / k
            found["outcome_quantiles"] = _shaped(numbers.quantile(levels).to_numpy(), found["sd"])
            found["share_rows"] = int(len(numbers))  # the rows the shape was read on
    amount = d.exposure.column if d.exposure is not None and d.groups is None else None
    if amount in explore.columns and amount != outcome:
        there = pd.to_numeric(explore[amount], errors="coerce").dropna()
        if len(there):
            found["exposure_quarters"] = [round(float(q), 6) for q in there.quantile([0.25, 0.75])]
    if outcome in d.exposed:
        pass  # groups cut by the outcome: counting them would read it on the sealed rows
    elif protocol.question_type == "compare_groups" and d.groups is not None:
        # on the sealed part not even the presence of the outcome is read
        has_outcome = (
            np.ones(len(answered), dtype=bool)
            if part == "sealed_part"
            else answered[outcome].notna().to_numpy()
        )
        found["n_a"] = int((_mask(answered, d.groups.a) & has_outcome).sum())
        only_b = _mask(answered, d.groups.b) & ~_mask(answered, d.groups.a)
        found["n_b"] = int((only_b & has_outcome).sum())  # a row in both counts in the first
    else:
        there = answered if part == "sealed_part" else answered[answered[outcome].notna()]
        found["n"] = int(there[amount].notna().sum() if amount in there.columns else len(there))
    by = [c for c in protocol.validation.group_by if c in whole.columns]
    if by and (found.get("n") or (found.get("n_a") and found.get("n_b"))):
        # the outcome on the exploration rows, both groups together
        read = numbers
        if binary:
            counted = is_class(known, protocol.data.positive_class)
            read = pd.Series(counted.astype(float), index=known.index)
        codes = unit_codes(whole, by)
        units = pd.Series(codes[main_unit(codes)], index=whole.index)  # the one the plan splits by
        icc = _alike(read, units.loc[read.index])
        if icc is not None:
            masks = [np.ones(len(answered), dtype=bool)]
            if d.groups is not None:
                a, b = (_mask(answered, side) for side in (d.groups.a, d.groups.b))
                masks = [a, b & ~a]
            found.update(_repeats(icc, units.loc[answered.index], masks))
    found["outcome_read_on"] = "exploration rows, pooled"
    found.update(_plan_facts(protocol, answered, explore, outcome, part))
    return found


def _alike(values: pd.Series, units: pd.Series) -> float | None:
    """How alike the outcome is within a unit: the intraclass correlation of a one-way analysis
    of variance (Donner & Koval 1980), without the groups. None when no unit repeats."""
    by = values.groupby(units.to_numpy())
    sizes, n, k = by.size(), len(values), by.ngroups
    if k < 2 or n <= k:
        return None
    within = float(((values - by.transform("mean")) ** 2).sum()) / (n - k)
    between = float((sizes * (by.mean() - values.mean()) ** 2).sum()) / (k - 1)
    size = (n - float((sizes**2).sum()) / n) / (k - 1)
    spread = between + (size - 1) * within
    return None if spread <= 0 else round(max(0.0, (between - within) / spread), 4)


def _repeats(icc: float, units: pd.Series, sides: list[np.ndarray]) -> dict[str, Any]:
    """The design effect of the rows answered on, from how many rows of each unit each side holds
    (never their outcome): for units of one size m on one side, 1 + (m - 1) icc. What a comparison
    inside the units may gain is not counted on."""
    codes, names = pd.factorize(units)
    counts = [np.bincount(codes[keep], minlength=len(names)) for keep in sides]
    weights = counts[0] / counts[0].sum() - (counts[1] / counts[1].sum() if counts[1:] else 0)
    ratio = float((weights**2).sum()) / sum(1 / c.sum() for c in counts)
    return {
        "icc": icc,
        "units": int((sum(counts) > 0).sum()),
        "design_effect": round(max(1.0, 1 + (ratio - 1) * icc), 4),
    }


def _shaped(quantiles: np.ndarray, sd: float) -> list[float]:
    """Midpoint quantiles of few rows pull the tails in (10 normal rows: a spread of 0.79 where
    the rows give 0.95): they are scaled around their mean to the spread of the rows (ddof 1)."""
    mean, spread = float(quantiles.mean()), float(quantiles.std(ddof=1))
    scaled = mean + (quantiles - mean) * (sd / spread) if spread > 0 else quantiles
    return [round(float(v), 6) for v in scaled]


def _categorical(series: pd.Series) -> bool:
    return not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series)


#: a category held equal with more values than this is worth a word before anything runs on it
MANY = 50


def wordy(series: pd.Series) -> bool:
    """Whether a column held equal is a level for each of its values: a category, and no date,
    which the platform holds equal as a time."""
    if not _categorical(series) or pd.api.types.is_datetime64_any_dtype(series):
        return False
    said = series.dropna().astype(str)
    return not said.str.fullmatch(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}([ T].+)?").all()


def wide(levels: dict[str, int]) -> str | None:
    """What the assistant is told of columns held equal with very many values. The platform does
    not read them as amounts by itself: 101 to 180 may be hospitals, and that is Data's to say."""
    many = {c: n for c, n in levels.items() if n > MANY}
    if not many:
        return None
    named = ", ".join(f"{c} ({n} values)" for c, n in many.items())
    return (
        f"Held equal as a category, each value is a column of its own: {named}. A trial run on it "
        "is slow or runs out of memory. If it is an amount written as text, ask Data to make it a "
        "number before the trial run, all such columns in one request; if it is a code, hold a "
        "coarser grouping of it equal, or leave it out and say so."
    )


def _standardized_mean_difference(a: pd.Series, b: pd.Series) -> tuple[float | None, str, str]:
    """The standardized mean difference of one column between two groups (Austin 2009): of the
    mean for a number; for a category, the largest over its levels' shares."""
    a, b = a.dropna(), b.dropna()
    if len(a) < 2 or len(b) < 2:
        return None, "", ""
    if _categorical(a) or _categorical(b):
        largest, label = 0.0, ("", "")
        for level in pd.unique(pd.concat([a, b])):
            pa, pb = float((a == level).mean()), float((b == level).mean())
            spread = np.sqrt((pa * (1 - pa) + pb * (1 - pb)) / 2)
            value = 0.0 if spread == 0 else (pa - pb) / spread
            if abs(value) >= abs(largest):
                largest, label = value, (f"{level}: {pa:.0%}", f"{level}: {pb:.0%}")
        return round(largest, 4), label[0], label[1]
    not_applicable, nb = (
        pd.to_numeric(a, errors="coerce").dropna(),
        pd.to_numeric(b, errors="coerce").dropna(),
    )
    spread = np.sqrt((not_applicable.var(ddof=1) + nb.var(ddof=1)) / 2)
    value = 0.0 if not spread else (not_applicable.mean() - nb.mean()) / spread
    return (
        round(float(value), 4),
        f"{not_applicable.mean():.3g} (SD {not_applicable.std(ddof=1):.3g})",
        f"{nb.mean():.3g} (SD {nb.std(ddof=1):.3g})",
    )


def _plan_facts(protocol: Protocol, answered, explore, outcome, part: str) -> dict[str, Any]:
    """What the analysis plan reports before any result, never with the outcome beside another
    column: the share missing of each column read (the outcome's on the exploration rows only),
    the balance of the two groups on the adjusted columns, the levels of each categorical
    column a model fits."""
    d = protocol.decisions
    columns = list(dict.fromkeys([*protocol.features, *protocol.adjust_for]))
    columns += [c for c in d.exposed if c not in columns]
    columns = [c for c in columns if c in answered.columns and c != outcome]
    missing = {c: round(float(answered[c].isna().mean()), 4) for c in columns}
    if outcome and outcome in explore.columns:
        missing[outcome] = round(float(explore[outcome].isna().mean()), 4)
    found: dict[str, Any] = {"missing": missing}
    found["levels"] = {
        c: int(answered[c].dropna().nunique())
        for c in protocol.features
        if c in answered.columns and _categorical(answered[c])
    }
    found["held_levels"] = {
        c: int(answered[c].nunique()) for c in protocol.adjust_for
        if c in answered.columns and wordy(answered[c])
    }  # fmt: skip
    # groups cut by the outcome, set beside the columns, would read it before any result
    by_outcome = outcome in d.exposed
    held = [c for c in protocol.adjust_for if c in answered.columns]
    if held and d.exposed and not by_outcome:  # read from the blanks alone
        among = (
            _mask(answered, d.groups.a) | _mask(answered, d.groups.b)
            if d.groups is not None
            else answered[d.exposure.column].notna().to_numpy()
        )
        if among.any():
            found["complete"] = round(
                float(answered.loc[among, held].notna().all(axis=1).mean()), 4
            )
    if protocol.question_type == "compare_groups" and d.groups is not None \
            and protocol.adjust_for and not by_outcome:  # fmt: skip
        a = answered[_mask(answered, d.groups.a)]
        b = answered[_mask(answered, d.groups.b)]
        balance: dict[str, Any] = {}
        for c in protocol.adjust_for:
            if c not in answered.columns or c == outcome:
                continue
            smd, sa, sb = _standardized_mean_difference(a[c], b[c])
            if smd is not None:
                balance[c] = {"smd": smd, "a": sa, "b": sb}
        found["balance"] = balance
    return found


async def ensure(app_state, writes, workspace, design, actor) -> None:
    """Compute the aggregates of the draft's Protocol once for what they depend on, and keep
    them in ``writes``'s transaction. A data host that cannot read the version leaves them out:
    the power step then waits."""
    from logos_design import DesignError

    from management.workspace.data.jobs import KNOWN, jobs_of
    from management.workspace.design import service
    from management.workspace.record import append_record

    try:
        made = service.filled(design)
    except DesignError:
        return
    if made is None:
        return
    key = key_of(made.protocol)
    if key is None or key in design.aggregates:
        return
    try:
        if design.data.publication_id is not None:
            whole, explore = await facts.publication_rows(app_state, writes, design.data)
            found = await run_in_threadpool(_compute, whole, explore, made.protocol)
        else:
            found = await jobs_of(app_state).run(
                app_state,
                UUID(design.data_workspace_id),
                lambda record: compute(record, made.protocol),
                actor,
            )
    except (*KNOWN, ParentUnreadable, APIError):
        return
    await append_record(
        writes,
        workspace.id,
        kind=KIND,
        object_id=design.object_id,
        object_kind="design.protocol",
        payload={
            "summary": "Counted the groups and how widely the values spread.",
            "key": key,
            "aggregates": found,
        },
        actor_kind="platform",
        actor_user_id=actor.user_id,
        actor_label="platform:aggregates",
    )
