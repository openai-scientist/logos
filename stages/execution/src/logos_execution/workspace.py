"""Typed reads of the workspace objects of a run, the one way to write them, and the cache of the
run's data frames.

Code writes: ``snapshot``, ``plan``, ``lock`` (the inputs as JSON), ``files``, ``limits``,
``lock_check``, ``rehearsal``, ``skipped``, ``dry_runs``, ``drift``, ``envelope`` (receipts
only), ``envelope_log``, ``run_record`` (the start, the runs, their attempts and the environment),
and after the unseal ``unseal``, ``results``, ``verdicts``, ``flags``,
``grades``, ``evalues``, ``replication``, ``replicator`` and ``rival_tests``. The tools write
``redesigns``, ``post_hoc``, ``deviations``, ``claim_acceptances`` (the claims the researcher
accepted) and ``finding_choice`` (the findings chosen to confirm, in an explore round). Every
value is JSON-able. No data row
is ever in one: a frame lives in the cache below, outside the workspace, and the result of a
confirmatory or robustness program is posted to the Platform and kept in the workspace only after
the unseal.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from logos_contract.artifacts import DataCard, IndexedExperiment
from logos_contract.data_content import content_sha256
from logos_contract.handoff import AnalysisPlan, DatasetSnapshot, Lock, SplitKind
from logos_engine import RunContext
from logos_engine.harness import Actor, Workspace
from logos_tables.reading import TableError

from logos_execution import live_events, names
from logos_execution.data import rehearsal, tables
from logos_execution.settings import ExecutionSettings

#: The settings the prelude copies into the workspace, so that a check reads only the workspace.
LIMIT_FIELDS = tuple(ExecutionSettings.model_fields)
_KEPT = 2  # runs whose tables are held in memory at once
_lock = threading.Lock()
_held: OrderedDict[tuple[str, str], Held] = OrderedDict()


class DataUnavailable(Exception):
    """The run cannot read a table; the message says why in plain words."""


@dataclass
class Held:
    """What the run holds in memory about its tables: never part of a workspace object."""

    primary: pd.DataFrame
    labels: np.ndarray
    file_sha256: str
    content_sha256: str | None
    cards: dict[str, DataCard] | None = None
    extended: dict[tuple[str, tuple[str, ...]], DataCard] = field(default_factory=dict)
    validation: dict[str, pd.DataFrame] = field(default_factory=dict)
    #: the wire text of each ``relations`` answer of the primary table, by its arguments
    answers: dict[str, str] = field(default_factory=dict)


def put(ws: Workspace, name: str, value: Any, actor: Actor = Actor.code, **given: Any) -> None:
    """``Workspace.put``; ``given`` is the answer a write as the researcher rests on."""
    ws.put(name, json.loads(json.dumps(value, default=str)), actor, **given)
    live_events.after_put(ws, name)


def _as_stored(ws: Workspace, value: Any) -> Any:
    return value


def _run_record_shown(ws: Workspace, record: Any) -> Any:
    """The run record without the machine it ran on: an agent has no use for the hardware."""
    shown = dict(record)
    shown["environments"] = [
        {k: v for k, v in e.items() if k not in ("hardware", "os")}
        for e in record.get("environments", [])
    ]
    return shown


def _search_shown(ws: Workspace, record: Any) -> Any:
    """The approaches tried as the table code computed, each row from a run result, without the
    code itself, and the limits of the search."""
    from logos_execution import search  # the search reads this module

    return {
        "approaches": search.multiverse(ws),
        "commits": [
            {k: v for k, v in c.items() if k != "code_sha256"}
            for c in (record or {}).get("commits", [])
        ],
        "limits": search.gaps(ws),
        "researcher_approaches": search.researcher_approaches(ws),
    }


def _investigation_shown(ws: Workspace) -> dict[str, Any]:
    from logos_execution import investigation  # noqa: PLC0415  # it imports this module

    return investigation.view(ws)


def _without_sections(ws: Workspace, value: Any) -> Any:
    """The snapshot or the lock as a model reads it: without the package sections it carries,
    which repeat what the rest of the object says."""
    if not isinstance(value, dict):
        return value
    return {k: v for k, v in value.items() if k != "erp_sections"}


#: The one owner of what a model reads of an object of the workspace, by ``read_object``, in a
#: repair task and for the reviewers. An object that has no entry cannot be read. Each holds
#: aggregates, receipts and the words of code, never a data row, so most are shown as stored.
AGENT_VIEWS = {
    **dict.fromkeys(
        (
            "snapshot",
            "plan",
            "lock",
            "files",
            "limits",
            "lock_check",
            "rehearsal",
            "skipped",
            "dry_runs",
            "drift",
            "envelope",
            "envelope_log",
            "unseal",
            "results",
            "verdicts",
            "flags",
            "grades",
            "evalues",
            "replication",
            "replicator",
            "ledger",
            "research_ledger",
            "candidates",
            "post_hoc",
            "rival_tests",
            "deviations",
            "redesigns",
            "interpretation",
            "claim_acceptances",
            "claim_rejections",
            "finding_choice",
            "table_one",
            "exposure_shape",
            "blind_end",
            "blind_fallback",
            "blind_warnings",
            "branches",
            "branch_merges",
            "branch_problems",
            "bundle",
            "result_package_gap",
        ),
        _as_stored,
    ),
    "snapshot": _without_sections,
    "lock": _without_sections,
    "run_record": _run_record_shown,
    "search": _search_shown,
    # computed from the tree and the plan as they stand; the stored value is not read
    "investigation": lambda ws, _stored: _investigation_shown(ws),
}

#: What the independent rewrite of an analysis reads of the locked plan: the claim and its estimand,
#: the direction and metric the decision rule reads, and these fields of the main program. Nothing
#: of a first analysis (its code, its notes, its estimate) and no result is in it.
_SPEC_PROGRAM = (
    "outcome",
    "exposure",
    "reference_level",
    "event_level",
    "covariates",
    "population",
    "transforms",
    "drop_rows",
    "missing_codes",
    "complete_on",
    "family",
    "method",
    "metric",
)
_SPEC_COLUMN = ("column", "label", "type", "measure", "missing_values", "values")


def specification_of(ws: Workspace, hid: str) -> dict[str, Any]:
    """The one view of the second agent of the confirmatory computation of ``hid``: the locked
    analysis as specified and the dictionary of the dataset (the columns, never a row or a
    count)."""
    hypothesis = hypothesis_of(plan_of(ws), hid)
    if hypothesis is None:
        raise KeyError(hid)
    program = hypothesis.get("program") or {}
    rule = hypothesis.get("decision_rule") or {}
    return {
        "hypothesis_id": hid,
        "statement": hypothesis.get("statement"),
        "claim_type": hypothesis.get("claim_type"),
        "estimand": hypothesis.get("estimand") or {},
        "direction": rule.get("direction"),
        "metric": rule.get("metric"),
        "program": {k: program[k] for k in _SPEC_PROGRAM if program.get(k) not in (None, [], "")},
        "dictionary": [
            {k: row[k] for k in _SPEC_COLUMN if k in row} for row in snapshot_of(ws).dictionary
        ],
    }


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def mapping(ws: Workspace, name: str) -> dict[str, Any]:
    return dict(ws.get(name) or {})


def listing(ws: Workspace, name: str) -> list[Any]:
    return list(ws.get(name) or [])


def limits_of(ws: Workspace) -> ExecutionSettings:
    """The settings the prelude copied; a missing one has its default."""
    return ExecutionSettings.model_validate(ws.get("limits") or {})


def upstream_of(ctx: Any, schema: str) -> dict[str, Any] | None:
    """An optional input of the run as JSON: the object the Platform sent under ``schema``, or None
    when it sent none or the file does not read."""
    file = ctx.input(schema) if hasattr(ctx, "input") else None
    if file is None:
        return None
    try:
        found = json.loads(file.path.read_bytes())
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) else None


def snapshot_of(ws: Workspace) -> DatasetSnapshot:
    return DatasetSnapshot.model_validate(ws.get("snapshot"))


def plan_of(ws: Workspace) -> AnalysisPlan:
    return AnalysisPlan.model_validate(ws.get("plan"))


def lock_of(ws: Workspace) -> Lock:
    return Lock.model_validate(ws.get("lock"))


def base_seed(lock: Lock) -> int:
    """The seed every random step of the run counts from: the first eight hex digits of the spec
    hash. Program ``i`` permutes with ``base + i``, a reserve confirmation uses ``base + 2000``, a
    replication ``base + 3000`` and post hoc analysis ``n`` ``base + 4000 + n``."""
    return int(lock.spec_hash[:8], 16)


def sealed(ws: Workspace) -> bool:
    return ws.get("unseal") is None


def all_rows_chosen(ws: Workspace) -> bool:
    """Whether the locked plan records the researcher's choice of every row with no confirmation
    part for every hypothesis: the Platform then holds no confirmatory seal, and code calls the
    unseal itself (the tool still asks the researcher first)."""
    hypotheses = AnalysisPlan.model_validate(ws.get("plan")).hypotheses
    return bool(hypotheses) and all(
        (h.get("split_choice") or {}).get("kind") == SplitKind.exploratory_all for h in hypotheses
    )


def hypothesis_ids(plan: AnalysisPlan) -> list[str]:
    return [h["id"] for h in plan.hypotheses]


def hypothesis_of(plan: AnalysisPlan, hid: str) -> dict[str, Any] | None:
    return next((h for h in plan.hypotheses if h["id"] == hid), None)


def log_event(ws: Workspace, event: dict[str, Any]) -> None:
    """Add one event (a post, a release, the unseal) to the envelope log of the bundle."""
    put(ws, "envelope_log", [*listing(ws, "envelope_log"), event])


# -- the tables ----------------------------------------------------------------------------------


def _source(snapshot: DatasetSnapshot, source_id: str) -> dict[str, Any]:
    found = next((s for s in snapshot.sources if s.get("id") == source_id), None)
    if found is None:
        raise DataUnavailable(f"the snapshot lists no source {source_id}")
    return found


def not_sent(source: dict[str, Any]) -> str:
    return (
        f"the file of source {source.get('id')} (sha {source.get('sha256')}) was not sent; a "
        "source held on the researcher's machine needs the local node"
    )


def input_path(ctx: RunContext, ws: Workspace, source_id: str):
    """The path of the Platform file of a source; ``DataUnavailable`` when it was not sent."""
    source = _source(snapshot_of(ws), source_id)
    sha256 = (mapping(ws, "files").get(source_id) or {}).get("sha256")
    held = next(
        (
            i
            for i in ctx.inputs
            if i.ref.schema_id == names.DATASET_FILE and sha256 and i.ref.sha256 == sha256
        ),
        None,
    )
    if held is None:
        raise DataUnavailable(not_sent(source))
    return held.path, str(source.get("filename") or "dataset")


def held(ctx: RunContext, ws: Workspace) -> Held:
    """The primary table (as the runner reads and cleans it) and its part labels, read once per
    run. ``DataUnavailable`` when the file was not sent or cannot be read."""
    snapshot = snapshot_of(ws)
    try:
        source = tables.primary_source(snapshot)
    except ValueError as error:
        raise DataUnavailable(str(error)) from None
    key = (ctx.run_id, str(source.get("sha256")))
    with _lock:
        if key in _held:
            _held.move_to_end(key)
            return _held[key]
    if not snapshot.split.get("fractions"):
        # A split by row or by unit needs the part sizes. The dataset stage writes none when it
        # ended before it decided one; the rows of each part are then not defined.
        raise DataUnavailable(
            "the dataset snapshot has no split, so the exploration, confirmation and reserve "
            "rows are not defined; the dataset stage ended before it decided one"
        )
    path, filename = input_path(ctx, ws, str(source.get("id")))
    try:
        frame = tables.load_primary(path, filename, snapshot)
        labels = tables.part_labels(frame, snapshot)
    except (TableError, ValueError, KeyError) as error:
        raise DataUnavailable(
            f"the primary file could not be read: the loader raised {type(error).__name__}"
        ) from None
    found = Held(
        frame,
        labels,
        hashlib.sha256(path.read_bytes()).hexdigest(),
        content_sha256(path, filename),
    )
    with _lock:
        _held[key] = found
        while len(_held) > _KEPT:
            _held.popitem(last=False)
    return found


def validation_frame(ctx: RunContext, ws: Workspace, source_id: str) -> pd.DataFrame:
    """The table of a validation source, read once per run."""
    found = held(ctx, ws)
    if source_id not in found.validation:
        path, filename = input_path(ctx, ws, source_id)
        try:
            found.validation[source_id] = tables.load_validation(path, filename)
        except (TableError, ValueError) as error:
            raise DataUnavailable(
                f"the file of source {source_id} could not be read: "
                f"the loader raised {type(error).__name__}"
            ) from None
    return found.validation[source_id]


def cards_of(ctx: RunContext, ws: Workspace) -> dict[str, DataCard]:
    """The card of each hypothesis, rebuilt from its locked release."""
    found = held(ctx, ws)
    if found.cards is None:
        found.cards = rehearsal.cards(
            plan_of(ws), snapshot_of(ws), found.primary, limits_of(ws).min_cell, found.answers
        )
    return found.cards


def card_for(ctx: RunContext, ws: Workspace, hid: str, columns: list[str]) -> DataCard:
    """The card of ``hid`` with ``columns`` described. A column the card lacks is released once
    more (``extend_card``) and the release is logged for the bundle. ``DataUnavailable`` when the
    hypothesis has no card or a column cannot be described."""
    base = cards_of(ctx, ws).get(hid)
    if base is None:
        raise DataUnavailable(f"{hid} has no card: its release cannot be answered again")
    wanted = tuple(sorted({c for c in columns if base.variable(c) is None}))
    if not wanted:
        return base
    found = held(ctx, ws)
    if (hid, wanted) in found.extended:
        return found.extended[hid, wanted]
    card, plan, snapshot = base, plan_of(ws), snapshot_of(ws)
    for column in wanted:
        try:
            card, release = rehearsal.extend_card(
                plan, hid, card, snapshot, found.primary, column, limits_of(ws).min_cell
            )
        except ValueError as error:
            raise DataUnavailable(str(error)) from None
        if release is not None and release not in listing(ws, "envelope_log"):
            log_event(ws, release)
    found.extended[hid, wanted] = card
    return card


def card_for_program(
    ctx: RunContext, ws: Workspace, hid: str, program: IndexedExperiment
) -> DataCard:
    """Extend the rehearsal card with columns that determine the program's model or rows."""
    columns = [*program.covariates, *program.complete_on, *(f.variable for f in program.population)]
    return card_for(ctx, ws, hid, columns)
