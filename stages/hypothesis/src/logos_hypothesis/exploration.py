"""The exploration of the table: code reads the outcome relations of the rows the dataset stage set
aside for exploration, once, and stores the pairs that clear it after the agent has proposed, on
the pairs no hypothesis claims yet.

Which rows. The ``rows`` argument of a scan is built here and always names the exploration part, so
this stage has no way to ask for a confirmation or a reserve row; the table operation refuses any
other rows besides.

What is kept. Every read is logged before it is made, with the digest of its arguments, and the
log keeps every pair it tested, whether or not the pair clears the false discovery rate. The
Benjamini-Hochberg step-up runs over all the tests of the scan. The estimates stay in the log: a
model reads only the rank and the direction of a pair, and no estimate of the exploration rows
enters a hypothesis, a prior effect range or a smallest effect of interest."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from logos_contract import PLATFORM_DATASET, JobRequest, TableAsk, TableCall, TableRecipe
from logos_contract.actions import ActionGroup, ActionType
from logos_contract.artifacts.evidence import claim_key, pair_key
from logos_contract.handoff import ContributionType, HypothesisBasis
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, current_workspace
from logos_tables.firewall import answer_screened
from logos_tables.masks import as_missing
from logos_tables.ops import stored
from logos_tables.reading import TableError, read_dataset
from logos_tables.recipe import kept_words
from pydantic import BaseModel
from scipy import stats

from logos_hypothesis import exposure_listing, snapshot_view
from logos_hypothesis.evidence.evidence_map import cell_for_columns, contribution_type
from logos_hypothesis.evidence.models import Protocol
from logos_hypothesis.falsification import falsification, sesoi_suggestion
from logos_hypothesis.hypotheses import (
    _WRITTEN_BY_CODE,
    DATA,
    EXPLORATION_SCANS,
    SELECT_SET,
    _cell,
    _column_risks,
    _distinct_key,
    _hypotheses,
    known_gaps,
    question_columns,
)
from logos_hypothesis.student_claim import _cell_keys

OP = "exposure_scan"
PART = "exploration"
#: Why no scan could be read; empty when the run has no exploration rows, which the dataset stage
#: decides and states.
EXPLORATION_GAP = "exploration_gap"
#: The keys of a data check a cleaning step may cite.
_CHECK_KEYS = ("id", "kind", "columns", "params", "source_mark")


class _NoAnswer(Exception):
    """The data host gave no answer to the scan; the message says why."""


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _primary(snapshot: dict[str, Any]) -> dict[str, Any]:
    return next((s for s in snapshot.get("sources", []) if s.get("role") == "primary"), {})


def rows_arg(snapshot: dict[str, Any]) -> dict[str, Any] | None:
    """The ``rows`` of a scan: the exploration part of the split of the primary file, whose sha256
    is the seed the dataset stage split with. A split by unit names the unit it kept whole, and the
    outcomes it left out when it told the copies come too, so these are the rows it drew. ``None``
    when the split has no exploration part."""
    split = snapshot.get("split") or {}
    fractions = split.get("fractions") or {}
    seed = _primary(snapshot).get("sha256")
    if not fractions.get(PART) or not seed:
        return None
    unit = split.get("unit_column") if split.get("method") == "by_unit" else None
    return {
        "seed_sha256": seed,
        "fractions": dict(fractions),
        "parts": [PART],
        **({"unit_column": unit} if unit else {}),
        **({"outcomes": list(split["outcomes"])} if split.get("outcomes") else {}),
    }


def scan_args(ws: Workspace, settings: Any) -> dict[str, Any] | None:
    """The arguments of the scan: every outcome column by every column that could be an exposure,
    with no adjustment. ``None`` when the run has no exploration rows or no such pair."""
    snapshot = ws.get("snapshot") or {}
    rows = rows_arg(snapshot)
    dictionary = snapshot_view.dictionary(snapshot)
    named = question_columns(ws)["outcome"]
    outcomes = [c for c, r in dictionary.items() if r.get("role") == "outcome" or c in named]
    exposures = [
        e["column"]
        for e in exposure_listing.build(snapshot, [], outcomes)
        if e["state"] == exposure_listing.CANDIDATE and e["column"] not in outcomes
    ]
    if rows is None or not outcomes or not exposures:
        return None
    return {
        "outcomes": outcomes,
        "exposures": exposures,
        "adjust": {},
        "cluster": rows.get("unit_column"),
        "min_rows": settings.exploration_min_rows,
        "min_cell": settings.exploration_min_cell,
        "rows": rows,
    }


def _recipe(snapshot: dict[str, Any]) -> TableRecipe | None:
    steps = list((snapshot.get("cleaning_recipe") or {}).get("steps") or [])
    if not steps:
        return None
    checks = [
        {k: c[k] for k in _CHECK_KEYS if k in c}
        for c in snapshot.get("data_checks", [])
        if "origin" in c
    ]
    return TableRecipe(steps=steps, checks=checks)


def _answer(ctx: RunContext, snapshot: dict[str, Any], args: dict[str, Any]) -> dict[str, Any]:
    """The answer to the scan: in the engine for a file the Platform sent, otherwise from the
    researcher's runner. Either way the output firewall has checked it."""
    primary = _primary(snapshot)
    info = dict(ctx.params.get("dataset") or {})
    sha256 = info.get("sha256") or primary.get("sha256")
    ask = TableAsk(
        filename=info.get("original_filename") or primary.get("filename") or "dataset",
        recipe=_recipe(snapshot),
        calls=[TableCall(op=OP, args=args)],
    )
    held = next(
        (i for i in ctx.inputs if i.ref.schema_id == PLATFORM_DATASET and i.ref.sha256 == sha256),
        None,
    )
    if held is not None:
        frame = read_dataset(held.path, ask.filename, ask.max_unpacked_bytes).frame
        kept = kept_words(ask.recipe.steps) if ask.recipe is not None else None
        return answer_screened(as_missing(stored(frame), kept), ask)[0]
    if info.get("storage") == "platform":
        raise _NoAnswer("the Platform did not send the file of this dataset version")
    version = info.get("dataset_version_id") or primary.get("dataset_version_id")
    if not version or not sha256:
        raise _NoAnswer("the run names no dataset version")
    result = ctx.run_job_blocking(
        JobRequest(kind="table", dataset_version_id=version, snapshot_sha256=sha256, table=ask),
        timeout_seconds=int(ctx.settings.exploration_job_timeout_seconds),
    )
    if result.status != "done" or not result.table:
        raise _NoAnswer(result.error or f"the data host answered {result.status}")
    return result.table[0]


def adjusted(p_values: list[float]) -> list[float]:
    """The Benjamini-Hochberg adjusted p of each test, over all the tests given."""
    return [float(q) for q in stats.false_discovery_control(p_values, method="bh")]


def _read(answer: dict[str, Any], level: float) -> dict[str, Any]:
    """What the log keeps of an answer: every test, ranked by its p, with its adjusted p."""
    if "error" in answer:
        raise _NoAnswer(str(answer["error"]))
    found = answer["exposure_scan"]
    if "reason" in found:
        raise _NoAnswer(str(found["reason"]))
    tests = found["tests"]
    q_values = adjusted([t["p_value"] for t in tests]) if tests else []
    paired = sorted(
        zip(tests, q_values, strict=True),
        key=lambda pair: (pair[0]["p_value"], pair[0]["exposure"], pair[0]["outcome"]),
    )
    return {
        "status": "answered",
        "level": level,
        "rows": found["n_rows"],
        "pairs_tested": len(tests),
        "skipped": found["skipped"],
        "tests": [
            {**test, "q_value": q, "rank": rank} for rank, (test, q) in enumerate(paired, start=1)
        ],
    }


def exploration_scan(ctx: RunContext, ws: Workspace) -> None:
    """Scan the exploration rows and log the read. It runs in the prelude; a scan that cannot be
    read is recorded as a gap of the stage and never fails the run."""
    args = scan_args(ws, ctx.settings)
    if args is None:
        return
    reads: list[dict[str, Any]] = ws.get(EXPLORATION_SCANS) or []
    entry = {
        "scan_id": f"scan-{len(reads) + 1}",
        "op": OP,
        "args_digest": _digest(args),
        "part": PART,
        "status": "asked",
    }
    ws.put(EXPLORATION_SCANS, [*reads, entry], Actor.code)
    try:
        answer = _answer(ctx, ws.get("snapshot"), args)
        read = _read(answer, ctx.settings.exploration_fdr)
    except (_NoAnswer, TableError) as exc:
        read = {"status": "failed", "reason": str(exc)}
        ws.put(EXPLORATION_GAP, f"The exploration scan could not be read: {exc}.", Actor.code)
    ws.put(EXPLORATION_SCANS, [*reads, {**entry, **read}], Actor.code)


#: The purpose of a scan that tells a rival from a hypothesis; it proposes no hypothesis.
RIVAL_CHECK = "rival_check"


def adjusted_scan(
    ctx: RunContext, ws: Workspace, exposure: str, outcome: str, adjust: list[str]
) -> dict[str, Any] | None:
    """The check that tells a rival from a hypothesis: the pair on the exploration rows, adjusted
    for the columns the rival names. It is logged like the first scan, before it is read, so the
    project record counts it among the tests tried on those rows. ``None`` when the run has no
    exploration rows; a check that cannot be read is logged as failed and fails nothing."""
    snapshot = ws.get("snapshot") or {}
    rows = rows_arg(snapshot)
    if rows is None:
        return None
    settings = ctx.settings
    args = {
        "outcomes": [outcome],
        "exposures": [exposure],
        "adjust": {outcome: list(adjust)},
        "cluster": rows.get("unit_column"),
        "min_rows": settings.exploration_min_rows,
        "min_cell": settings.exploration_min_cell,
        "rows": rows,
    }
    reads: list[dict[str, Any]] = ws.get(EXPLORATION_SCANS) or []
    entry = {
        "scan_id": f"scan-{len(reads) + 1}",
        "op": OP,
        "args_digest": _digest(args),
        "part": PART,
        "status": "asked",
        "purpose": RIVAL_CHECK,
    }
    ws.put(EXPLORATION_SCANS, [*reads, entry], Actor.code)
    try:
        read = _read(_answer(ctx, snapshot, args), settings.exploration_fdr)
    except (_NoAnswer, TableError) as exc:
        read = {"status": "failed", "reason": str(exc)}
    done = {**entry, **read}
    ws.put(EXPLORATION_SCANS, [*reads, done], Actor.code)
    return done


def candidates(scan: dict[str, Any]) -> list[dict[str, Any]]:
    """The tests of an answered scan whose adjusted p is at most its level, best rank first."""
    return [t for t in scan.get("tests") or [] if t["q_value"] <= scan["level"]]


def direction(test: dict[str, Any]) -> str:
    """The predicted direction of a pair; a test of the levels of labels has none: ``!= 0``."""
    if test.get("estimate") is None:
        return "!= 0"
    return "< 0" if test["estimate"]["negative"] else "> 0"


def agent_view(_ws: Workspace, scans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The scans as a model reads them: what was read and which pairs cleared the rate, with their
    rank and direction. No estimate, standard error, p or size leaves the log."""
    fields = ("scan_id", "op", "part", "status", "level", "rows", "pairs_tested", "skipped")
    return [
        {
            **{k: scan[k] for k in fields if k in scan},
            "candidates": [
                {
                    "exposure": t["exposure"],
                    "outcome": t["outcome"],
                    "direction": direction(t),
                    "rank": t["rank"],
                }
                for t in candidates(scan)
                if scan.get("purpose") != RIVAL_CHECK
            ],
        }
        for scan in scans
    ]


def scan_gaps(ws: Workspace) -> list[str]:
    """The gap of a scan that could not be read."""
    gap = ws.get(EXPLORATION_GAP)
    return [gap] if gap else []


# -- the hypotheses from the scan ---------------------------------------------------------------

RECORD_DATA = ActionType(name="hypothesis.record_data_hypotheses", group=ActionGroup.read_compute)
RECORD_TOOL = "record_data_hypotheses"
#: What the call stored: the ids, and the pairs a hypothesis already claimed.
RECORDED = "exploration_recorded"


def _answered(ws: Workspace) -> dict[str, Any] | None:
    """The last scan of the log that was answered, other than a check of a rival."""
    scans = reversed(ws.get(EXPLORATION_SCANS) or [])
    return next((s for s in scans if "tests" in s and s.get("purpose") != RIVAL_CHECK), None)


def _named(protocol: Protocol | None, key: str, column: str) -> str:
    """The label of the concept ``key`` with its column, in running text; the column alone when
    no concept of the protocol has that key."""
    concepts = [*protocol.exposures, *protocol.outcomes] if protocol else []
    label = next((c.label for c in concepts if c.key == key), None)
    if label is None:
        return column
    if label[:1].isupper() and label[1:2].islower():  # "Job satisfaction", not "AI use"
        label = label[0].lower() + label[1:]
    return f"{label} ({column})"


def statement(
    protocol: Protocol | None,
    exposure: tuple[str, str],
    outcome: tuple[str, str],
    prediction: str,
) -> str:
    """The sentence of a hypothesis from the scan, in the shape an agent writes: the population of
    the protocol, the concepts by their labels and the predicted direction. ``exposure`` and
    ``outcome`` are each a concept key and its column. Where it comes from lives in its basis and
    origin, not in the sentence."""
    population = protocol.peco.population.strip() if protocol else ""
    among = f"Among {population}, " if population else ""
    x, y = _named(protocol, *exposure), _named(protocol, *outcome)
    if prediction == "!= 0":
        text = f"{y} differs across the levels of {x}."
    else:
        more = "higher" if prediction == "> 0" else "lower"
        text = f"greater {x} goes with {more} {y}."
    return among + text if among else text[0].upper() + text[1:]


def data_hypothesis(ws: Workspace, scan: dict[str, Any], test: dict[str, Any]) -> dict[str, Any]:
    """The hypothesis from one pair of a scan. Code writes every field. The direction is the only
    thing it takes from the rows: no estimate enters it, so the prior effect range and the smallest
    effect of interest stay empty. What the literature says of the pair is its contribution type,
    a label that never drops it. It cites no card, which stays a known gap; its confounders are
    the measured columns of its confounder rivals, once code writes them."""
    exposure, outcome, prediction = test["exposure"], test["outcome"], direction(test)
    raw = ws.get("protocol")
    protocol = Protocol.model_validate(raw) if raw else None
    exposure_key, outcome_key = _cell_keys(ws, protocol, exposure, outcome) or (exposure, outcome)
    variables = {"exposure": [exposure], "outcome": [outcome], "covariates": []}
    cell = _cell(ws, exposure_key, outcome_key)
    label = (
        contribution_type(cell_for_columns(cell, variables))
        if cell is not None
        else ContributionType.search_limited
    )
    stored: dict[str, Any] = {
        "id": f"H{len(_hypotheses(ws)) + 1}",
        "origin": DATA,
        "basis": HypothesisBasis.data.value,
        "statement": statement(
            protocol, (exposure_key, exposure), (outcome_key, outcome), prediction
        ),
        "claim_type": "association",
        "exposure": exposure_key,
        "outcome": outcome_key,
        "card_ids": [],
        "variables": variables,
        "draft_estimand": {
            "population": protocol.peco.population if protocol else "",
            "exposure_contrast": f"a difference in {exposure}",
            "outcome": outcome,
            "summary_measure": "set in the design stage",
        },
        "prediction": prediction,
        "falsify": falsification(prediction, [exposure], [outcome]),
        "confounders": [],
        "constructs": [],
        "contribution_type": label.value,
        "claim_key": claim_key([exposure_key], [outcome_key], prediction),
        "pair_key": pair_key([exposure], [outcome]),
        "prior_effect_range": None,
        "sesoi_suggestion": sesoi_suggestion(None),
        "evidence_trail": [
            {"cell": {"exposure": exposure_key, "outcome": outcome_key}, "card_ids": []}
        ],
        "prior_art": None,
        "exploration": {
            "scan_id": scan["scan_id"],
            "op": scan["op"],
            "args_digest": scan["args_digest"],
            "part": scan["part"],
            "rows": scan["rows"],
            "pairs_tested": scan["pairs_tested"],
            "rank": test["rank"],
        },
    }
    _column_risks(ws, stored, user=True)  # code wrote it, so it is not sent back; the risks show
    return stored


class _NoArgs(BaseModel):
    pass


def data_call(ws: Workspace) -> tuple[str, BaseModel] | None:
    """The call that stores the hypotheses from the scan, once the agent has proposed one of its
    own; it runs once and fills only the pairs no hypothesis claims yet, so a pair the literature
    covers keeps the agent's hypothesis with its cards."""
    if ws.get("evidence_map") is None or ws.get(RECORDED) is not None:
        return None
    if not any(h.get("origin") not in _WRITTEN_BY_CODE for h in _hypotheses(ws)):
        return None
    scan = _answered(ws)
    return (RECORD_TOOL, _NoArgs()) if scan is not None and candidates(scan) else None


def select_after_data(action: ActionType, args: dict[str, Any]) -> str | None:
    """A selection while the scan's hypotheses still wait to be stored is refused: it would ask the
    researcher about a set that leaves out pairs code is about to store."""
    if action.name != SELECT_SET or data_call(current_workspace()) is None:
        return None
    return (
        "code has not yet stored the hypotheses from the exploration scan; select the set after "
        "they are stored"
    )


def _record(ctx: RunContext, args: _NoArgs) -> dict[str, Any]:
    ws = current_workspace()
    scan = _answered(ws)
    if scan is None or ws.get(RECORDED) is not None:
        return {"error": "no scan is waiting to be recorded"}
    ids: list[str] = []
    claimed: list[str] = []
    for test in candidates(scan):
        if len(ids) == ctx.settings.exploration_max_hypotheses:
            break
        stored = data_hypothesis(ws, scan, test)
        if stored["pair_key"] in {_distinct_key(h) for h in _hypotheses(ws)}:
            claimed.append(stored["pair_key"])
            continue
        ws.put("hypotheses", [*_hypotheses(ws), stored], Actor.code)
        ids.append(stored["id"])
    known_gaps(ws)
    ws.put(RECORDED, {"ids": ids, "already_claimed": claimed}, Actor.code)
    return {"ids": ids}


def data_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                RECORD_TOOL,
                "Store the pairs the exploration scan found as hypotheses with basis data. Code "
                "calls it; you do not.",
                _NoArgs,
                _record,
                mutates=True,
            ),
            RECORD_DATA.name,
        )
    ]
