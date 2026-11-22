"""The exploration of the table: code reads the outcome relations of the rows the dataset stage set
aside for exploration, once, and logs every pair it tested. The pairs that clear the false
discovery rate are candidates. Code stores no hypothesis from them: the agent reads them and may
propose one with its rank (``scan_rank``), and the question that asks for the set lists the ones
nobody proposed. Choosing what the review studies is the researcher's.

Which rows. The ``rows`` argument of a scan is built here and always names the exploration part, so
this stage has no way to ask for a confirmation or a reserve row; the table operation refuses any
other rows besides.

What is kept. Every read is logged before it is made, with the digest of its arguments, and the
log keeps every pair it tested, whether or not the pair clears the false discovery rate. The
Benjamini-Hochberg step-up runs over all the tests of the scan. The estimates stay in the log: a
model reads only the rank and the direction of a pair here. The object ``adjustment_evidence`` (see
``adjustment_evidence.py``) is the one place a model reads exploration estimates, to argue the
confounders of a claim; no estimate of the exploration rows enters a prior effect range or a
smallest effect of interest."""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable, Iterable
from itertools import batched
from typing import Any

from logos_contract import PLATFORM_DATASET, JobRequest, TableAsk, TableCall, TableRecipe
from logos_contract.jobs import (
    EXPOSURE_SCAN_NODE_FAMILY,
    MAX_EXPOSURE_CALLS,
    MAX_EXPOSURE_PAIRS,
    MAX_SCAN_OUTCOMES,
    ExposureScanArgs,
)
from logos_engine.context import RunContext
from logos_engine.harness import Actor, Workspace
from logos_engine.publish import PlatformClosed, PlatformError
from logos_tables.firewall import answer_screened
from logos_tables.masks import as_missing
from logos_tables.ops import stored
from logos_tables.reading import TableError, read_dataset
from logos_tables.recipe import kept_words
from pydantic import ValidationError
from scipy import stats

from logos_hypothesis import exposure_listing, ledger, snapshot_view
from logos_hypothesis.hypotheses import (
    DIRECTION_WORDS,
    EXPLORATION_SCANS,
    _hypotheses,
    _pair,
    question_columns,
)

OP = "exposure_scan"
PART = "exploration"
#: Why no scan could be read; empty when the run has no exploration rows, which the dataset stage
#: decides and states.
EXPLORATION_GAP = "exploration_gap"
#: The gap of a snapshot that states no split: the table has no exploration part, so the review
#: explores nothing in the rows and the confirmation reads every row.
NO_EXPLORATION_GAP = (
    "no_exploration_rows: the dataset snapshot states no split, so no rows were set aside for "
    "exploration and the scan of the table did not run."
)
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


def _node_scan_batches(
    ask: TableAsk,
    info: dict[str, Any],
    snapshot: dict[str, Any],
) -> list[list[tuple[int, TableCall]]]:
    caps = info.get("runner_capabilities") or {}
    capability = next(
        (
            f
            for f in caps.get("families", [])
            if (
                f.get("family") == EXPOSURE_SCAN_NODE_FAMILY
                and f.get("kind") == "table"
                and f.get("op") == OP
                and f.get("scopes") == [PART]
            )
        ),
        None,
    )
    if not capability or not caps.get("runtime_pin_sha256"):
        raise _NoAnswer(
            "update the Local Node and its protected runtime to run the exploration scan"
        )
    call_limit = min(MAX_EXPOSURE_CALLS, capability.get("max_calls", 1))
    digest = (snapshot.get("split") or {}).get("mask_sha256")
    batches: list[list[tuple[int, TableCall]]] = []
    batch: list[tuple[int, TableCall]] = []
    used = 0
    try:
        for index, call in enumerate(ask.calls):
            args = call.args
            for outcomes in batched(args["outcomes"], MAX_SCAN_OUTCOMES):
                exposures = list(batched(args["exposures"], MAX_EXPOSURE_PAIRS // len(outcomes)))
                for columns in exposures or [()]:
                    parsed = ExposureScanArgs.model_validate(
                        {
                            **args,
                            "outcomes": list(outcomes),
                            "exposures": list(columns),
                            "adjust": {
                                o: v for o, v in args.get("adjust", {}).items() if o in outcomes
                            },
                            "mask_digest": digest,
                        }
                    )
                    pairs = len(parsed.pairs())
                    if batch and (len(batch) == call_limit or used + pairs > MAX_EXPOSURE_PAIRS):
                        batches.append(batch)
                        batch, used = [], 0
                    batch.append((index, TableCall(op=OP, args=parsed.model_dump(mode="json"))))
                    used += pairs
    except ValidationError as exc:
        raise _NoAnswer(
            "the Local Node scan needs a valid split and bounded call arguments"
        ) from exc
    if batch:
        batches.append(batch)
    return batches


def _node_scan_answers(
    ask: TableAsk,
    info: dict[str, Any],
    snapshot: dict[str, Any],
    run: Callable[[TableAsk], list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    results: list[list[dict[str, Any]]] = [[] for _ in ask.calls]
    for batch in _node_scan_batches(ask, info, snapshot):
        indexes, calls = zip(*batch, strict=True)
        for index, answer in zip(
            indexes, run(ask.model_copy(update={"calls": list(calls)})), strict=True
        ):
            results[index].append(found_scan(answer))
    answers = []
    for call, parts in zip(ask.calls, results, strict=True):
        if not parts or any(p["n_rows"] != parts[0]["n_rows"] for p in parts):
            raise _NoAnswer("the Local Node did not return a consistent exploration scan")
        outcomes = {name: i for i, name in enumerate(call.args["outcomes"])}
        exposures = {name: i for i, name in enumerate(call.args["exposures"])}
        tests = sorted(
            (t for part in parts for t in part["tests"]),
            key=lambda t: (outcomes[t["outcome"]], exposures[t["exposure"]]),
        )
        answers.append(
            {
                "exposure_scan": {
                    "n_rows": parts[0]["n_rows"],
                    "tests": tests,
                    "skipped": sum(part["skipped"] for part in parts),
                }
            }
        )
    return answers


def _answers(
    ctx: RunContext, snapshot: dict[str, Any], argses: list[dict[str, Any]], op: str = OP
) -> list[dict[str, Any]]:
    """One answer per call of ``op`` (the scan unless named) with each of ``argses``, asked
    together: in the engine for a file the Platform sent, otherwise from the researcher's runner.
    Either way the output firewall has checked them."""
    primary = _primary(snapshot)
    info = dict(ctx.params.get("dataset") or {})
    sha256 = info.get("sha256") or primary.get("sha256")
    ask = TableAsk(
        filename=info.get("original_filename") or primary.get("filename") or "dataset",
        recipe=_recipe(snapshot),
        calls=[TableCall(op=op, args=args) for args in argses],  # type: ignore[arg-type]
    )
    held = next(
        (i for i in ctx.inputs if i.ref.schema_id == PLATFORM_DATASET and i.ref.sha256 == sha256),
        None,
    )
    if held is not None:
        frame = read_dataset(held.path, ask.filename, ask.max_unpacked_bytes).frame
        kept = kept_words(ask.recipe.steps) if ask.recipe is not None else None
        return answer_screened(as_missing(stored(frame), kept), ask)
    if info.get("storage") == "platform":
        raise _NoAnswer("the Platform did not send the file of this dataset version")
    version = info.get("dataset_version_id") or primary.get("dataset_version_id")
    if not version or not sha256:
        raise _NoAnswer("the run names no dataset version")

    def run(batch: TableAsk) -> list[dict[str, Any]]:
        return _run_scan_job(ctx, version, sha256, batch)

    if op == OP and (info.get("signed_local_node") or info.get("runner_capabilities")):
        return _node_scan_answers(ask, info, snapshot, run)
    return run(ask)


def _run_scan_job(
    ctx: RunContext,
    version: str,
    sha256: str,
    ask: TableAsk,
) -> list[dict[str, Any]]:
    try:
        result = ctx.run_job_blocking(
            JobRequest(kind="table", dataset_version_id=version, snapshot_sha256=sha256, table=ask),
            timeout_seconds=int(ctx.settings.exploration_job_timeout_seconds),
        )
    except PlatformClosed:
        raise
    except PlatformError as exc:
        # a refusal the Platform names (its scan rules, a dataset it does not hold) means the read
        # could not be made; an unreachable Platform names none and still stops the step
        if exc.code is None:
            raise
        raise _NoAnswer(str(exc)) from exc
    if result.status != "done" or not result.table or len(result.table) != len(ask.calls):
        raise _NoAnswer(result.error or f"the data host answered {result.status}")
    return result.table


def _answer(ctx: RunContext, snapshot: dict[str, Any], args: dict[str, Any]) -> dict[str, Any]:
    """The answer to one scan."""
    return _answers(ctx, snapshot, [args])[0]


def adjusted(p_values: list[float]) -> list[float]:
    """The Benjamini-Hochberg adjusted p of each test, over all the tests given."""
    return [float(q) for q in stats.false_discovery_control(p_values, method="bh")]


def found_scan(answer: dict[str, Any]) -> dict[str, Any]:
    """The scan an answer holds; ``_NoAnswer`` when the host answered an error or a reason."""
    if "error" in answer:
        raise _NoAnswer(str(answer["error"]))
    found = answer["exposure_scan"]
    if "reason" in found:
        raise _NoAnswer(str(found["reason"]))
    return found


def _read(answer: dict[str, Any], level: float) -> dict[str, Any]:
    """What the log keeps of an answer: every test, ranked by its p, with its adjusted p."""
    found = found_scan(answer)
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
    snapshot = ws.get("snapshot")
    if snapshot is not None and not snapshot.get("split") and ws.get(EXPLORATION_GAP) is None:
        # The table is read as one with no exploration part: no row is scanned, and the run says so.
        ws.put(EXPLORATION_GAP, NO_EXPLORATION_GAP, Actor.code)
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


#: The purpose of the reads that give the agent the adjustment evidence; they propose no hypothesis.
ADJUSTMENT_EVIDENCE_CHECK = "adjustment_evidence"
#: The purpose of the reads that test what a stated role implies (``logos_engine.refute``).
IMPLICATION_CHECK = "implication_check"
#: The purposes of a logged read whose pairs are no candidates of the scan.
_NOT_CANDIDATES = (RIVAL_CHECK, ADJUSTMENT_EVIDENCE_CHECK, IMPLICATION_CHECK)


def scan_base(ws: Workspace, settings: Any) -> dict[str, Any] | None:
    """The arguments every scan of the exploration rows shares, without its columns: the rows (the
    exploration part and no other), the cluster and the limits. ``None`` when the run has no
    exploration rows."""
    rows = rows_arg(ws.get("snapshot") or {})
    if rows is None:
        return None
    return {
        "cluster": rows.get("unit_column"),
        "min_rows": settings.exploration_min_rows,
        "min_cell": settings.exploration_min_cell,
        "rows": rows,
    }


def logged_scans(
    ctx: RunContext, ws: Workspace, argses: list[dict[str, Any]], purpose: str
) -> list[dict[str, Any]] | str:
    """The scans of ``argses`` on the exploration rows, asked together and logged as one read
    before it is made, so the project record counts every test among those tried on those rows.
    Returns the ``exposure_scan`` of each answer, or the reason when the read could not be made."""
    snapshot = ws.get("snapshot") or {}
    reads: list[dict[str, Any]] = ws.get(EXPLORATION_SCANS) or []
    entry = {
        "scan_id": f"scan-{len(reads) + 1}",
        "op": OP,
        "args_digest": _digest(argses),
        "part": PART,
        "status": "asked",
        "purpose": purpose,
    }
    ws.put(EXPLORATION_SCANS, [*reads, entry], Actor.code)
    try:
        found = [found_scan(a) for a in _answers(ctx, snapshot, argses)]
    except (_NoAnswer, TableError) as exc:
        failed = {**entry, "status": "failed", "reason": str(exc)}
        ws.put(EXPLORATION_SCANS, [*reads, failed], Actor.code)
        return str(exc)
    done = {
        **entry,
        "status": "answered",
        "level": ctx.settings.exploration_fdr,
        "rows": found[0]["n_rows"],
        "pairs_tested": sum(len(f["tests"]) for f in found),
        "skipped": sum(f["skipped"] for f in found),
    }
    ws.put(EXPLORATION_SCANS, [*reads, done], Actor.code)
    return found


def logged_answers(
    ctx: RunContext, ws: Workspace, op: str, argses: list[dict[str, Any]], purpose: str
) -> list[dict[str, Any]] | str:
    """The answers of the calls of ``op`` with ``argses`` on the exploration rows (each call's
    ``rows`` names that part alone), asked together and logged as one read before it is made, as
    ``logged_scans`` logs a scan; or the reason the read could not be made."""
    snapshot = ws.get("snapshot") or {}
    reads: list[dict[str, Any]] = ws.get(EXPLORATION_SCANS) or []
    entry = {
        "scan_id": f"scan-{len(reads) + 1}",
        "op": op,
        "args_digest": _digest(argses),
        "part": PART,
        "status": "asked",
        "purpose": purpose,
    }
    ws.put(EXPLORATION_SCANS, [*reads, entry], Actor.code)
    try:
        found = _answers(ctx, snapshot, argses, op)
    except (_NoAnswer, TableError) as exc:
        failed = {**entry, "status": "failed", "reason": str(exc)}
        ws.put(EXPLORATION_SCANS, [*reads, failed], Actor.code)
        return str(exc)
    answered = [a.get(op) or {} for a in found]
    done = {
        **entry,
        "status": "answered",
        "rows": max((int(a.get("n_rows") or 0) for a in answered), default=0),
        "pairs_tested": sum(len(a.get("tests") or []) for a in answered),
    }
    ws.put(EXPLORATION_SCANS, [*reads, done], Actor.code)
    return found


def candidates(scan: dict[str, Any]) -> list[dict[str, Any]]:
    """The tests of an answered scan whose adjusted p is at most its level, best rank first."""
    return [t for t in scan.get("tests") or [] if t["q_value"] <= scan["level"]]


def direction(test: dict[str, Any]) -> str:
    """The predicted direction of a pair; a test of the levels of labels has none: ``!= 0``."""
    if test.get("estimate") is None:
        return "!= 0"
    return "< 0" if test["estimate"]["negative"] else "> 0"


_READS_LOCK = threading.Lock()


def log_reads(ws: Workspace, source: str, pairs: Iterable[tuple[str, str]]) -> None:
    """Add each pair of ``source`` not yet in the log of served exploration reads
    (``ledger.EXPLORATION_READS``). Two looks may run at once, so the log is written under a
    lock."""
    with _READS_LOCK:
        held = list(ws.get(ledger.EXPLORATION_READS) or [])
        seen = {(r.get("source"), r.get("exposure"), r.get("outcome")) for r in held}
        new = [
            {"source": source, "exposure": e, "outcome": o}
            for e, o in dict.fromkeys(pairs)
            if (source, e, o) not in seen
        ]
        if new:
            ws.put(ledger.EXPLORATION_READS, [*held, *new], Actor.code)


def served(
    source: str,
    view: Callable[[Workspace, Any], Any],
    pairs_of: Callable[[Any], Iterable[tuple[str, str]]],
) -> Callable[[Workspace, Any], Any]:
    """``view`` as an agent view that logs, each time it serves the object, the pairs whose
    exploration estimates the served value holds (``pairs_of``). Every look and every
    ``read_object`` goes through the agent view, so a model never reads the object unlogged."""

    def serve(ws: Workspace, value: Any) -> Any:
        shown = view(ws, value)
        log_reads(ws, source, pairs_of(shown))
        return shown

    return serve


def scan_pairs(shown: Any) -> list[tuple[str, str]]:
    """The pairs of the scans as the agent reads them: each candidate shows its direction."""
    return [
        (str(c["exposure"]), str(c["outcome"]))
        for scan in shown or []
        for c in scan.get("candidates") or []
    ]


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
                if scan.get("purpose") not in _NOT_CANDIDATES
            ],
        }
        for scan in scans
    ]


def scan_gaps(ws: Workspace) -> list[str]:
    """The gap of a scan that could not be read."""
    gap = ws.get(EXPLORATION_GAP)
    return [gap] if gap else []


# -- the candidates of the scan ------------------------------------------------------------------
#
# Code stores no hypothesis from a scan: choosing what the review studies is the researcher's, and
# the agent proposes. The pairs that clear the rate are candidates, shown to the agent in the scan
# and to the researcher in the question that asks for the set.

#: The most candidates the question that asks for the set names.
_CANDIDATES_SHOWN = 3


def _answered(ws: Workspace) -> dict[str, Any] | None:
    """The last scan of the log that was answered, other than a check of a rival."""
    scans = reversed(ws.get(EXPLORATION_SCANS) or [])
    return next(
        (s for s in scans if "tests" in s and s.get("purpose") not in _NOT_CANDIDATES), None
    )


def candidate_trace(
    ws: Workspace, rank: int, exposure: list[str], outcome: list[str]
) -> dict[str, Any] | str:
    """The trace a hypothesis on the candidate of ``rank`` carries, or the plain reason the
    proposal is refused: no candidate of that rank, or columns that are not the pair of that
    rank."""
    scan = _answered(ws)
    if scan is None:
        return "there is no exploration scan to propose from; leave scan_rank out"
    found = {t["rank"]: t for t in candidates(scan)}
    test = found.get(rank)
    if test is None:
        return (
            f"rank {rank} is no candidate of the exploration scan (the ranks that cleared the "
            f"false discovery rate are {sorted(found)}); leave scan_rank out for any other "
            "hypothesis"
        )
    if exposure != [test["exposure"]] or outcome != [test["outcome"]]:
        return (
            f"rank {rank} of the exploration scan is {test['exposure']} -> {test['outcome']}; a "
            f"hypothesis with scan_rank {rank} lists exactly these columns"
        )
    return {
        "scan_id": scan["scan_id"],
        "op": scan["op"],
        "args_digest": scan["args_digest"],
        "part": scan["part"],
        "rows": scan["rows"],
        "pairs_tested": scan["pairs_tested"],
        "rank": rank,
    }


def question_lines(ws: Workspace, ids: list[str]) -> list[str]:
    """What the question that asks for the set says of the scan: the candidates no selected
    hypothesis tests, each with its rank and direction and the label data, so the researcher sees
    what the exploration rows flagged even when no one proposed it. No estimate leaves the log."""
    scan = _answered(ws)
    if scan is None:
        return []
    held = {_pair(h) for h in _hypotheses(ws) if h["id"] in ids}
    left = [t for t in candidates(scan) if ((t["exposure"],), (t["outcome"],)) not in held]
    if not left:
        return []
    rows = [
        f"- data candidate, rank {t['rank']}: {t['exposure']} -> {t['outcome']}; "
        f"{DIRECTION_WORDS[direction(t)]}."
        for t in left[:_CANDIDATES_SHOWN]
    ]
    if more := len(left) - len(rows):
        rows.append(f"- and {more} more data candidates, not shown here")
    return [
        "From exploration data, not a hypothesis yet (pairs that cleared the false discovery rate "
        "on the rows set aside for exploration; type a request to add one):",
        *rows,
    ]
