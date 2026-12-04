"""The information tier of a table operation, and the rule that keeps the outcome unread before
unseal.

Each operation in ``OPS`` declares the groups of columns it reads jointly (``OP_READS``). The tier
of a call follows from those groups and the column roles:

- I1: no group holds the outcome (exposure, covariates, counts, rates of missing cells);
- I2: the outcome is read alone (its own distribution);
- I3: the outcome is read with other columns, none of them the exposure;
- I4: the outcome is read with the exposure, or with columns that may include it;
- I5: as I4, on rows that include the confirmation part.

A call before unseal may read up to ``MAX_BEFORE_UNSEAL``; after unseal every tier is allowed.
I3 is refused before unseal unless the ask reads a table whose exposure is scrambled
(``TableAsk.scramble_exposure``); I4 and I5 are refused before unseal even then. The one exception
is a call of ``EXPLORATION_READS`` over the exploration rows alone: those rows are set aside to be
read, and no confirmation or reserve row is among them.

Once the run has a split, and until its Lock, a call that reads the values of a column
(``reads_values``) reads the exploration rows and no others, whatever its tier: until the question
names an outcome every column may be one (``logos_tables.firewall.answer_gated``). Counts of empty
cells and of rows, hashes and the draw of the split read the whole table.

A column that only picks or keys rows (``OP_SELECTS``) is not read jointly: a completeness filter
only counts rows, and the unit column of ``unit_icc`` is a key, so the share of the outcome between
units is the structure of the outcome's own variance (I2). Such a column raises the tier when it is
the exposure (I4), and a population filter on any other column raises a read of the outcome over
rows that hold the confirmation part to I3: two such answers subtract into the relation of the
outcome with that column."""

from __future__ import annotations

from collections.abc import Callable
from enum import IntEnum
from typing import Any

from logos_contract.jobs import TableAsk, TableCall

#: A group that reads every other column of the table, so it holds the exposure.
ALL_COLUMNS = "*"

Reads = Callable[[dict[str, Any]], list[list[str]]]

#: What a refused call answers: the reason word (a word of ``TABLE_WORDS``), then a plain text.
OUTCOME_BEFORE_UNSEAL = "outcome_before_unseal"
REFUSED_BEFORE_UNSEAL = (
    f"{OUTCOME_BEFORE_UNSEAL}: this question reads the outcome together with another column, "
    "which is not allowed before the results are unsealed"
)


class InfoTier(IntEnum):
    I0 = 0
    I1 = 1
    I2 = 2
    I3 = 3
    I4 = 4
    I5 = 5


MAX_BEFORE_UNSEAL = InfoTier.I2


def _name(column: Any) -> str:
    """The name of a column given as a name or as an object with a ``name``."""
    return str(column["name"] if isinstance(column, dict) else column)


def _none(args: dict[str, Any]) -> list[list[str]]:
    return []


def _checks(args: dict[str, Any]) -> list[list[str]]:
    return [list(map(str, c.get("columns", []))) for c in args.get("checks", [])]


def _order(args: dict[str, Any]) -> list[list[str]]:
    return [list(map(str, columns)) for columns in args.get("groups", {}).values()]


def _leakage(args: dict[str, Any]) -> list[list[str]]:
    wanted = args.get("columns")
    others = [ALL_COLUMNS] if wanted is None else list(map(str, wanted))
    return [[_name(args["outcome"]), *others]]


def _overlap(args: dict[str, Any]) -> list[list[str]]:
    return [[str(args["column"])]]


def _relations(args: dict[str, Any]) -> list[list[str]]:
    groups = [[_name(c)] for c in args.get("columns", [])]
    if args.get("related"):
        groups.append(list(map(str, args["related"])))
    fit = args.get("exposure_fit")
    if fit:
        groups.append([str(fit["exposure"]), *map(str, fit["covariates"])])
    return groups


def _covariate_screen(args: dict[str, Any]) -> list[list[str]]:
    exposure = _name(args["exposure"])
    return [[exposure, _name(c)] for c in args.get("candidates", [])]


def _lead_scan(args: dict[str, Any]) -> list[list[str]]:
    target = _name(args["target"])
    return [[target, _name(c)] for c in args.get("candidates", [])]


def _collinearity(args: dict[str, Any]) -> list[list[str]]:
    return [[_name(args["exposure"]), *(_name(c) for c in args.get("covariates", []))]]


def _unit_icc(args: dict[str, Any]) -> list[list[str]]:
    return [[_name(args["column"])]]


def _each(args: dict[str, Any]) -> list[list[str]]:
    """Each column of ``columns`` read alone: its own distribution or its own levels."""
    return [[str(c)] for c in args.get("columns", [])]


def _arms(args: dict[str, Any]) -> list[list[str]]:
    """The exposure read with each covariate: their balance or their overlap."""
    exposure = str(args["exposure"])
    return [[exposure, str(c)] for c in args.get("covariates", [])]


def _missing_by(args: dict[str, Any]) -> list[list[str]]:
    """The exposure and the grouping columns; the columns of ``columns`` are read only through
    their empty cells."""
    return [[str(args["exposure"]), *map(str, args.get("by", []))]]


def _items(args: dict[str, Any]) -> list[list[str]]:
    return [list(map(str, args.get("items", [])))]


def _relation_filters(args: dict[str, Any]) -> list[str]:
    return [f["variable"] for key in ("population", "complete_within") for f in args.get(key, [])]


def _population_filters(args: dict[str, Any]) -> list[str]:
    return [f["variable"] for f in args.get("population", [])]


def _unit(args: dict[str, Any]) -> list[str]:
    return [str(args["unit"])]


def _dominance(args: dict[str, Any]) -> list[list[str]]:
    predictors = [_name(c) for block in args.get("blocks", []) for c in block.get("columns", [])]
    return [[_name(args["outcome"]), *predictors]]


def _screening(args: dict[str, Any]) -> list[list[str]]:
    return [[str(outcome)] for outcome in args.get("outcomes", [])]


def _cross_rules(args: dict[str, Any]) -> list[list[str]]:
    """One group of every column whose values are read. A column in ``mask_only`` is read only
    through its empty cells (tier I1), so it is no part of the group; an outcome that the caller
    forgot to put there makes the group hold it, and the call is refused before unseal."""
    blind = {str(c) for c in args.get("mask_only", [])}
    read = {
        str(c)
        for key in ("dates", "numeric", "categorical", "years")
        for c in args.get(key, [])
        if str(c) not in blind
    } | {str(c) for group in args.get("unit_groups", {}).values() for c in group}
    return [sorted(read - blind)]


def _estimate(args: dict[str, Any]) -> list[list[str]]:
    program = args.get("program") or {}
    columns = [
        *program.get("outcome", []),
        *program.get("exposure", []),
        *program.get("covariates", []),
    ]
    return [list(dict.fromkeys(map(str, columns)))]


def _design(args: dict[str, Any]) -> list[list[str]]:
    """The design of the program of ``args``: its exposure and covariates. The outcome is read
    only through its empty cells, so it is no part of the group."""
    program = args.get("program") or {}
    columns = [*program.get("exposure", []), *program.get("covariates", [])]
    return [list(dict.fromkeys(map(str, columns)))]


def _partial(args: dict[str, Any]) -> list[list[str]]:
    return [
        [
            str(args.get("column")),
            *map(str, args.get("anchors", [])),
            *map(str, args.get("given", [])),
        ]
    ]


def _exposure_scan(args: dict[str, Any]) -> list[list[str]]:
    exposures = list(map(str, args.get("exposures", [])))
    return [
        [str(o), *exposures, *map(str, args.get("adjust", {}).get(o, []))]
        for o in args.get("outcomes", [])
    ]


#: The groups of columns each operation of ``OPS`` reads jointly. The operations that give counts,
#: rates of missing cells, hashes or the table as a whole read no group.
OP_READS: dict[str, Reads] = {
    "quality": _none,
    "keys": _none,
    "hash": _none,
    "missingness": _none,
    "text_variants": _none,
    "checks": _checks,
    "order_candidates": _order,
    "recipe": _none,
    "complete": _none,
    "leakage": _leakage,
    "overlap": _overlap,
    "relations": _relations,
    "covariate_screen": _covariate_screen,
    "collinearity": _collinearity,
    "unit_icc": _unit_icc,
    "dominance": _dominance,
    "screening": _screening,
    "cross_rules": _cross_rules,
    "exposure_scan": _exposure_scan,
    "estimate": _estimate,
    "partial_association": _partial,
    "leverage": _design,
    "residuals": _estimate,
    "influence": _estimate,
    "spread": _estimate,
    "form": _estimate,
    "lead_scan": _lead_scan,
    "marginals": _each,
    "balance": _arms,
    "positivity": _arms,
    "sparsity": _each,
    "missing_by": _missing_by,
    "reliability": _items,
}


#: The columns an operation only uses to pick rows or to key them: they are not read jointly with
#: the columns of ``OP_READS``, so a selector raises the tier of an outcome read only when it is the
#: exposure. A population or completeness filter picks rows. The unit column of ``unit_icc`` is a
#: key, and the share of the outcome between units is the structure of the outcome's own variance.
OP_SELECTS: dict[str, Callable[[dict[str, Any]], list[str]]] = {
    "relations": _relation_filters,
    "unit_icc": _unit,
}


#: Operations whose answer is only a flag per column at or above a near-copy threshold: no
#: association, count or direction of the outcome leaves, only which columns copy it. They read the
#: outcome with other columns but give the information of the outcome alone, so they are I2.
FLAG_ONLY = frozenset({"leakage"})

#: Operations that read every column and keep away only the outcomes the call declares: an outcome
#: the call does not declare is read with the other columns.
DECLARES_OUTCOMES = frozenset({"screening"})

#: The operation that reads each outcome it names with each exposure it names.
EXPOSURE_SCAN = "exposure_scan"
#: The operation that runs a program on the exploration rows. It reads no other part, whatever the
#: call or the run says: the rows are the exploration rows of the split it carries, and a call that
#: names another part gets a fixed reason.
ESTIMATE = "estimate"
#: The operations that read an outcome with other columns before unseal when the call names the
#: exploration part and no other: a data check and a lead search answer from the rows set aside to
#: be read, and a call that names any other part is read at the tier of that part.
EXPLORATION_READS = frozenset({EXPOSURE_SCAN, "checks", "lead_scan"})
#: The operation that tests whether a column is related to others given a set of columns, which
#: may hold the outcome and the exposure. Like the scan it is read at I4 on the exploration rows
#: alone and at I5 on any other rows, whatever outcome the run names.
PARTIAL = "partial_association"
#: The operations that read the outcome with the design of a program, as the partial association
#: does: I4 on the exploration rows alone, I5 on any other.
DIAGNOSES = frozenset({"residuals", "influence", "spread", "form"})


#: The operations that are given the exploration rows as their ``rows`` argument rather than as the
#: only rows of the table, because their answer also counts the empty cells of every row.
COUNTS_EVERY_ROW = frozenset({"screening"})


def reads_values(call: TableCall) -> bool:
    """Whether ``call`` reads the values of a column: a group of ``OP_READS`` holds one. Counts of
    rows and of empty cells, hashes and the whole table read no group. A call that draws a split
    itself (its ``split`` argument) reads its rows as it states them."""
    return "split" not in call.args and any(OP_READS[call.op](call.args))


def _scans_exploration(call: TableCall) -> bool:
    """Whether ``call`` reads the exploration rows and no others, as the operations of
    ``EXPLORATION_READS`` do when they name that part alone."""
    parts = (call.args.get("rows") or {}).get("parts")
    # the estimate reads the exploration rows whatever the call names; it refuses another part
    return call.op == ESTIMATE or (
        call.op in (*EXPLORATION_READS, PARTIAL, *DIAGNOSES) and parts == ["exploration"]
    )


def tier_of(call: TableCall, outcome: str | None = None, exposure: str | None = None) -> InfoTier:
    """The tier of ``call``. The outcome and exposure the call names itself win over the given
    ones, which are the roles of the run."""
    args = call.args
    if call.op in (EXPOSURE_SCAN, ESTIMATE, PARTIAL, *DIAGNOSES):
        return InfoTier.I4 if _scans_exploration(call) else InfoTier.I5
    own_outcome = args.get("outcome")
    outcome = _name(own_outcome) if own_outcome is not None else outcome
    own_exposure = args.get("exposure")
    exposure = _name(own_exposure) if own_exposure is not None else exposure
    groups = OP_READS[call.op](args)
    tier = InfoTier.I1
    if call.op in DECLARES_OUTCOMES and outcome is not None and [outcome] not in groups:
        return InfoTier.I4
    if call.op in FLAG_ONLY:
        return InfoTier.I2 if outcome is not None else tier
    selectors = OP_SELECTS[call.op](args) if call.op in OP_SELECTS else []
    parts = (args.get("rows") or {}).get("parts", [])
    # The outcome within a population another column picks, against it within another, is the
    # relation of the outcome with that column: on rows that hold the confirmation part it is I3.
    picked = (
        [c for c in _population_filters(args) if c != outcome] if call.op == "relations" else []
    )
    on_confirmation = not parts or "confirmation" in parts
    for group in groups:
        if outcome is None or outcome not in group:
            continue
        if len(group) == 1:
            if exposure is not None and exposure in selectors:
                found = InfoTier.I4
            elif picked and on_confirmation:
                found = InfoTier.I3
            else:
                found = InfoTier.I2
        elif exposure is not None and exposure not in group and ALL_COLUMNS not in group:
            found = InfoTier.I3
        else:
            found = InfoTier.I4
        tier = max(tier, found)
    if tier == InfoTier.I4 and "confirmation" in parts:
        tier = InfoTier.I5
    return tier


def refused_before_unseal(ask: TableAsk, scrambled: bool = False) -> list[bool]:
    """For each call of ``ask``, whether its tier is not allowed at this point of the run.
    ``scrambled`` says that the calls read a table whose exposure was shuffled: before unseal it
    allows I3 as well, because no relation with the real exposure is left to read."""
    if ask.unsealed:
        return [False] * len(ask.calls)
    ceiling = InfoTier.I3 if scrambled and ask.exposure is not None else MAX_BEFORE_UNSEAL
    # every outcome of the run counts, not only the one the ask names: a sealed analysis of a
    # second outcome is as closed as that of the first
    outcomes = list(dict.fromkeys([*([ask.outcome] if ask.outcome else []), *ask.blind_outcomes]))
    return [
        max(tier_of(c, o, ask.exposure) for o in outcomes or [None]) > ceiling
        and not _scans_exploration(c)
        for c in ask.calls
    ]
