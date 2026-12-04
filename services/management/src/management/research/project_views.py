"""The project views: pure functions over the project records.

The same records always give the same views, byte for byte. Nothing here reads the clock, the
database or a file.

`record_view` is the one place that decides what a stage may see of a record. It copies named
fields only. A record's payload may hold anything the Platform keeps, but no key of an estimate, an
interval or a p value is on either list below, so no view can show one. A verdict word and a grade
are on the second list: they are shown only for a record made on another dataset snapshot than the
viewing run's, because a stage that read a result for rows a later run will test would no longer
test them."""

from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any, NamedTuple, get_args

from logos_contract.artifacts import (
    ClaimVerdict,
    ClaimView,
    EarlierAnswer,
    ObjectPin,
    ProjectRecordView,
    ProjectViews,
    RivalView,
    SettledPremise,
    TriedCount,
    carried_ref,
)
from logos_contract.artifacts.project import RequestKind, RequestState, RequestTarget
from logos_contract.handoff_decisions import (
    ADJUSTMENT_SET,
    ASSIGNMENT,
    CHOSEN_EXPLORATION_ONLY,
    CODE_ADDED_SUFFIX,
    COLUMN_MEANING,
    COLUMN_MEASURE,
    COLUMN_TIME,
    COLUMN_UNIT,
    COVARIATE_ROLE,
    EXPOSURE_FORM,
    MARGIN,
    ORIGIN_PART,
    QUESTION_COLUMN,
    SEALED_KINDS,
    STUDENT_FORECAST,
    UNMEASURED_CAUSE,
    Decision,
    LedgerEntry,
)
from pydantic import ValidationError

#: Payload keys a view shows of every record.
ALWAYS_SHOWN = (
    "stage_key",
    "status",
    "test_kind",
    "subgroups",
    "count",
    "gaps",
    "text",
    "topic",
    "column",
    "word",
    "columns",
    "schema_id",
    "artifact_id",
    "sha256",
    "from_scope",
    "to",
    "request_kind",
    "reasons",
    "evidence_refs",
    "request_state",
)
#: The values a request field may hold; a record with another value shows nothing of that field.
_REQUEST_VALUES = {
    "to": get_args(RequestTarget),
    "request_kind": get_args(RequestKind),
    "request_state": get_args(RequestState),
}
#: Payload keys a view shows only when the record's snapshot differs from the viewing run's.
OTHER_SNAPSHOT_ONLY = ("verdict", "grade")

#: The test kind of a scan for subgroups: the procedure whose bar later runs raise.
SUBGROUP_SCAN = "subgroup_scan"
#: The test kind of a screen of every exposure, counted per test, and the diagnostic that holds it.
EXPOSURE_SCAN = "exposure_scan"
EXPOSURE_SCREEN = "exposure_screen"
#: The topic of the answers that say, column by column, what the exposure could have changed.
TIMING = "timing"
#: The kinds of a researcher's record a later run on the same file takes as its own: the facts of
#: the file (when a column was recorded, what it means, its unit and its measure) and the answers
#: to the questions of a design (the margin, the student's forecast, whom to compare, the role of
#: a column, the way the exposure was assigned, a cause no column measures). A later run asks none
#: of them again; the researcher can still change one. Where the data came from (each part with
#: the quote of their words) and the columns they confirmed for the question (the exposure, the
#: outcome, who the question is about) are theirs too.
SETTLED_KINDS = (
    COLUMN_TIME,
    COLUMN_MEANING,
    COLUMN_UNIT,
    COLUMN_MEASURE,
    ORIGIN_PART,
    QUESTION_COLUMN,
    MARGIN,
    STUDENT_FORECAST,
    EXPOSURE_FORM,
    COVARIATE_ROLE,
    ASSIGNMENT,
    UNMEASURED_CAUSE,
    ADJUSTMENT_SET,
    CHOSEN_EXPLORATION_ONLY,
)
#: Stage outcomes that end a line of work without a result.
DEAD_END_STATUSES = ("FAILED", "STOPPED")

CLAIM_ORDER = ("contested", "supported", "unresolved", "not_supported")
_POINTER_LIMIT = 5
_SHORT = 8
_PROBLEM_CHARS = 200


def _short(value: Any) -> str:
    return str(value)[:_SHORT]


def made_on_this_snapshot(record: Any, viewer_snapshot: str | None) -> bool:
    """True when the record may not show a verdict word to the viewing run: it was made on the
    same snapshot, or one of the two snapshots is not known."""
    return (
        viewer_snapshot is None
        or record.snapshot_sha256 is None
        or record.snapshot_sha256 == viewer_snapshot
    )


def _clean(key: str, value: Any) -> bool:
    """Whether a payload value has the type its key allows (words, a count, lists of words)."""
    if key in ("subgroups", "gaps", "columns", "reasons", "evidence_refs"):
        return isinstance(value, list) and all(isinstance(item, str) for item in value)
    if key in _REQUEST_VALUES:
        return value in _REQUEST_VALUES[key]
    if key == "count":
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, str)


def record_view(record: Any, viewer_snapshot: str | None) -> ProjectRecordView:
    """What the viewing run may see of one record."""
    hidden = made_on_this_snapshot(record, viewer_snapshot)
    keys = ALWAYS_SHOWN if hidden else (*ALWAYS_SHOWN, *OTHER_SNAPSHOT_ONLY)
    payload = record.payload or {}
    shown = {key: payload[key] for key in keys if key in payload and _clean(key, payload[key])}
    pins = []
    for raw in payload.get("pins") or []:
        try:
            pins.append(ObjectPin.model_validate(raw))
        except ValidationError:
            continue
    return ProjectRecordView(
        pins=pins,
        record_id=str(record.id),
        kind=record.kind,
        run_id=str(record.run_id),
        stage_run_id=None if record.stage_run_id is None else str(record.stage_run_id),
        claim_key=record.claim_key,
        claim_scope=record.claim_scope,
        hypothesis_ids=list(record.hypothesis_ids or []),
        snapshot_sha256=record.snapshot_sha256,
        rows=record.rows,
        recorded_at=record.recorded_at.isoformat(),
        source=record.source,
        **shown,
    )


def ordered(records: Iterable[Any]) -> list[Any]:
    """Oldest first, with the id as the tie break, so a replay lists them the same way."""
    return sorted(records, key=lambda r: (r.observed_at, r.recorded_at, str(r.id)))


def _claim_status(verdicts: Sequence[ClaimVerdict]) -> str:
    words = {v.verdict for v in verdicts}
    if {"supported", "not_supported"} <= words:
        return "contested"
    if "supported" in words:
        return "supported"
    if "not_supported" in words:
        return "not_supported"
    return "unresolved"


def claim_views(records: Sequence[Any], viewer_snapshot: str | None) -> list[ClaimView]:
    """Per claim key and scope: the tests, the runs and, for records made on other snapshots, the
    verdict words and the status they give."""
    groups: dict[tuple[str, str | None], list[Any]] = defaultdict(list)
    for r in records:
        if r.kind == "test" and r.claim_key:
            groups[(r.claim_key, r.claim_scope)].append(r)
    views = []
    for (key, scope), found in sorted(groups.items(), key=lambda g: (g[0][0], g[0][1] or "")):
        verdicts = [
            ClaimVerdict(
                run_id=str(r.run_id),
                verdict=r.payload["verdict"],
                grade=r.payload.get("grade") if isinstance(r.payload.get("grade"), str) else None,
            )
            for r in found
            if not made_on_this_snapshot(r, viewer_snapshot)
            and isinstance(r.payload.get("verdict"), str)
        ]
        views.append(
            ClaimView(
                claim_key=key,
                claim_scope=scope,
                status=_claim_status(verdicts),
                tests=len(found),
                run_ids=sorted({str(r.run_id) for r in found}),
                hypothesis_ids=sorted({h for r in found for h in r.hypothesis_ids or []}),
                verdicts=verdicts,
            )
        )
    return views


def tried_counts(records: Sequence[Any]) -> list[TriedCount]:
    """The project tried ledger: how often each procedure was tried on the same snapshot and
    rows, in two units. ``count`` adds up the tests (a screen of 46 pairs is 46); ``procedures``
    counts each screen or scan once. Every run counts, the viewing one too: a scan of an earlier
    stage of the same run was tried on the same rows. It is a public count, not a guarantee."""
    groups: dict[tuple[str, str | None, str], list[Any]] = defaultdict(list)
    for r in records:
        kind = (r.payload or {}).get("test_kind")
        if r.kind == "test" and r.snapshot_sha256 and isinstance(kind, str):
            groups[(r.snapshot_sha256, r.rows, kind)].append(r)
    return [
        TriedCount(
            snapshot_sha256=snapshot,
            rows=rows,
            procedure=kind,
            count=sum(r.payload.get("count", 1) for r in found),
            procedures=len(found),
            run_ids=sorted({str(r.run_id) for r in found}),
        )
        for (snapshot, rows, kind), found in sorted(
            groups.items(), key=lambda g: (g[0][0], g[0][1] or "", g[0][2])
        )
    ]


def next_research(records: Sequence[Any]) -> list[str]:
    """The proposals of the newest run close, in code order, each with what code built it from.
    They are proposals for the researcher to pick from, never the researcher's question."""
    found = [
        r
        for r in records
        if r.kind == "proposal" and isinstance((r.payload or {}).get("text"), str)
    ]
    if not found:
        return []
    closing = found[-1].stage_run_id
    newest = sorted(
        (r for r in found if r.stage_run_id == closing), key=lambda r: r.payload.get("index", 0)
    )
    return [
        f"next research, proposed from {r.payload.get('proposal_source') or 'the run'} (the "
        f"researcher picks): {r.payload['text']}"
        for r in newest
    ]


def open_work(records: Sequence[Any], claims: Sequence[ClaimView]) -> list[str]:
    """The gaps of the newest outcome of each stage that a later outcome did not close, the
    claims that no test settled, and the next research proposals of the newest run close."""
    newest: dict[str, Any] = {}
    for r in records:
        if r.kind == "stage_outcome":
            newest[(r.payload or {}).get("stage_key") or ""] = r
    lines = [
        f"{stage}: {gap}"
        for stage, r in sorted(newest.items())
        for gap in (r.payload or {}).get("gaps") or []
    ]
    lines += [
        f"claim {c.claim_key}: {c.status}"
        for c in claims
        if c.status in ("contested", "unresolved")
    ]
    return lines + next_research(records)


def lessons(records: Sequence[Any], min_runs: int) -> list[str]:
    """Finding kinds that recur in at least `min_runs` stage runs. Facts only; they change no
    prompt."""
    seen: dict[str, set[str]] = defaultdict(set)
    for r in records:
        kind = (r.payload or {}).get("finding_kind")
        if r.kind == "finding" and isinstance(kind, str) and r.stage_run_id is not None:
            seen[kind].add(str(r.stage_run_id))
    return [
        f"review finding '{kind}' recurred in {len(runs)} stage runs"
        for kind, runs in sorted(seen.items())
        if len(runs) >= min_runs
    ]


def _dead_ends(records: Sequence[Any]) -> list[tuple[Any, str]]:
    found = []
    for r in records:
        payload = r.payload or {}
        if r.kind == "stage_outcome" and payload.get("status") in DEAD_END_STATUSES:
            why = f": {payload['text']}" if isinstance(payload.get("text"), str) else ""
            found.append(
                (
                    r,
                    f"{payload.get('stage_key')} {str(payload['status']).lower()} in run "
                    f"{_short(r.run_id)}{why} (record {_short(r.id)})",
                )
            )
    return found


def decisions_of(records: Sequence[Any]) -> list[str]:
    """What the researcher decided and answered, each with the question when the gate had one."""
    return [
        f"{(r.payload or {}).get('stage_key')}: {(r.payload or {})['text']}"
        for r in records
        if r.kind in ("decision", "answer")
        and r.source == "researcher"
        and isinstance((r.payload or {}).get("text"), str)
        # an answer about one column repeats its whole answer; the earlier answers list it
        and "column" not in (r.payload or {})
    ]


def file_of(record: Any, run_files: Mapping[str, str]) -> str | None:
    """The dataset file a record was made on: its snapshot, else the file its run was started
    on. A record made before the dataset stage was accepted names no snapshot, though its run
    read one file from the start."""
    return record.snapshot_sha256 or run_files.get(str(record.run_id))


def earlier_answers(
    records: Sequence[Any],
    viewer_snapshot: str | None,
    run_id: str,
    run_files: Mapping[str, str] | None = None,
) -> list[EarlierAnswer]:
    """The researcher's newest answer per topic and column in the project on the viewing run's
    dataset file, with the different words given before it. The answers of the viewing run itself
    count too: a stage run that starts again inside the run gets the answers an earlier stage run
    of the run was given. A timing answer of another run is not here: what it settled reaches the
    run as a premise (``settled_premises``). An answer made on another file, or with no file
    known, is never offered: the same column name may hold other data. ``run_files`` names the
    file each run was started on, for the records made before a snapshot was known."""
    files = run_files or {}
    viewer = viewer_snapshot or files.get(run_id)
    if viewer is None:
        return []
    groups: dict[tuple[str, str], list[Any]] = defaultdict(list)
    for r in records:
        payload = r.payload or {}
        topic, column, word = payload.get("topic"), payload.get("column"), payload.get("word")
        if (
            r.kind == "answer"
            and r.source == "researcher"
            and file_of(r, files) == viewer
            and all(isinstance(v, str) and v for v in (topic, column, word))
            and (topic != TIMING or str(r.run_id) == run_id)
        ):
            groups[(topic, column)].append(r)
    found = []
    for (topic, column), rows in sorted(groups.items()):
        newest = rows[-1]
        word = newest.payload["word"]
        question = newest.payload.get("text")
        found.append(
            EarlierAnswer(
                topic=topic,
                column=column,
                word=word,
                run_id=str(newest.run_id),
                record_id=str(newest.id),
                claim_key=newest.claim_key,
                question=question if isinstance(question, str) else None,
                earlier_words=list(
                    dict.fromkeys(r.payload["word"] for r in rows if r.payload["word"] != word)
                ),
            )
        )
    return found


def premise_of(record: Any) -> Decision | None:
    """The researcher's decision a ``premise`` record holds, when it is one a later run may take:
    confirmed by the researcher, of a kind in ``SETTLED_KINDS``."""
    if record.kind != "premise" or record.source != "researcher":
        return None
    try:
        decision = Decision.model_validate((record.payload or {}).get("decision"))
    except ValidationError:
        return None
    settled = decision.by == "researcher" and decision.status == "confirmed"
    if settled and decision.kind in SETTLED_KINDS:
        return decision
    return decision if is_standing_covariate(decision) or is_code_added_set(decision) else None


def is_code_added_set(decision: Decision) -> bool:
    """The columns code added to the set the researcher approved. It stays code's: a later run
    takes it as code's earlier choice, never as the researcher's."""
    return (
        decision.kind == ADJUSTMENT_SET
        and decision.by == "code"
        and decision.subject.endswith(CODE_ADDED_SUFFIX)
        and isinstance(decision.value, list)
    )


def is_standing_covariate(decision: Decision) -> bool:
    """A covariate the agent put in a question map and that stood in it (``project_record`` takes
    it only from a map whose exposure and outcome the researcher confirmed). It stays the
    agent's: a later run takes it as the agent's earlier choice, never as the researcher's."""
    return (
        decision.kind == QUESTION_COLUMN
        and decision.by == "agent"
        and decision.status == "standing"
        and decision.subject.startswith("covariate:")
        and decision.value is not None
    )


def exposure_of(record: Any) -> list[str]:
    """The exposure columns a premise record's order was settled against, sorted."""
    found = (record.payload or {}).get("exposure")
    return sorted(e for e in found if isinstance(e, str)) if isinstance(found, list) else []


def settled_premises(
    records: Sequence[Any],
    viewer_file: str | None,
    owner: str | None,
    other_than: str | None = None,
    own_stage_runs: Collection[str] = (),
) -> list[SettledPremise]:
    """The newest premise per kind, subject and exposure that the researcher ``owner`` settled
    on the dataset file ``viewer_file`` in the runs of the project (but the run ``other_than``,
    except what its stage runs ``own_stage_runs`` settled: the earlier stage runs of the viewing
    stage in that run, which ended without the viewing one), each as the record a later run
    takes: confirmed, by the researcher, citing the run and the project record it came from. An
    order keeps the exposure it was settled against; one with no exposure is never here. A
    premise of another owner, of another file or of no known file is never here, nor anything an
    agent or code wrote, but the covariates of a question map the researcher confirmed (the
    agent's, and shown as its)."""
    if viewer_file is None or owner is None:
        return []
    newest: dict[tuple[str, str, tuple[str, ...]], tuple[Any, Decision]] = {}
    for r in ordered(records):
        decision = premise_of(r)
        exposure = tuple(exposure_of(r))
        if (
            decision is None
            or (str(r.run_id) == other_than and str(r.stage_run_id) not in own_stage_runs)
            or r.snapshot_sha256 != viewer_file
            or (r.payload or {}).get("owner") != owner
            or (decision.kind == COLUMN_TIME) != bool(exposure)
        ):
            continue
        newest[(decision.kind, decision.subject, exposure)] = (r, decision)
    found = []
    for (_kind, _subject, exposure), (r, decision) in sorted(newest.items()):
        question = (r.payload or {}).get("question")
        found.append(
            SettledPremise(
                exposure=list(exposure),
                record=decision.model_copy(
                    update={
                        "id": f"{decision.id}@{_short(r.id)}",
                        "evidence_refs": [
                            carried_ref(str(r.run_id), str(r.id)),
                            *decision.evidence_refs,
                        ],
                    }
                ),
                run_id=str(r.run_id),
                record_id=str(r.id),
                question=question if isinstance(question, str) else None,
                settled_at=r.observed_at.isoformat(),
            )
        )
    return found


class EarlierTry(NamedTuple):
    """An earlier try of the viewing stage in this run: its iteration, the research ledger its
    plan published, and the send-back note or finding that ended it (None when none did)."""

    iteration: int
    ledger: Sequence[Any]
    sent_back: str | None
    #: The engine of the stage that ran the try (its entries carry this as their ``stage``).
    engine: str = ""


def earlier_entries(tries: Iterable[EarlierTry], stage: str | None = None) -> list[LedgerEntry]:
    """The agent's own entries of ``stage`` (default: the stage of each try) in the ledgers of its
    earlier tries, oldest try first,
    each marked with its try's iteration and send-back, and an id that names the try (the ids of
    one try repeat in the next). S2: an entry that rests on a confirmatory result (``SEALED_KINDS``)
    is never here. An entry an earlier try itself took from a still earlier one stays with that
    one."""
    found: list[LedgerEntry] = []
    for earlier in sorted(tries, key=lambda t: t.iteration):
        prefix = f"i{earlier.iteration}:"
        for raw in earlier.ledger:
            try:
                e = LedgerEntry.model_validate(raw)
            except ValidationError:
                continue
            if e.by != "agent" or e.stage != (stage or earlier.engine) or e.iteration is not None:
                continue
            if e.subject.partition(":")[0] in SEALED_KINDS:
                continue
            found.append(
                e.model_copy(
                    update={
                        "id": prefix + e.id,
                        "supersedes": prefix + e.supersedes if e.supersedes else None,
                        "iteration": earlier.iteration,
                        "sent_back": earlier.sent_back,
                    }
                )
            )
    return found


def rival_views(records: Sequence[Any], run_id: str) -> list[RivalView]:
    """The rival explanations the accepted plans of the other runs named, on any file: one per
    pair of columns, kind and named columns, with the state the newest plan gave it. A rival is an
    idea about the question, not a result, so it carries across files."""
    groups: dict[tuple[str, str, tuple[str, ...]], list[Any]] = defaultdict(list)
    for r in records:
        payload = r.payload or {}
        if r.kind != "rival" or str(r.run_id) == run_id or not isinstance(payload.get("text"), str):
            continue
        columns = tuple(sorted(c for c in payload.get("columns") or [] if isinstance(c, str)))
        pair = payload.get("column") if isinstance(payload.get("column"), str) else ""
        groups[(pair, str(payload.get("topic") or "rival"), columns)].append(r)
    return [
        RivalView(
            claim_key=rows[-1].claim_key,
            pair=pair or None,
            topic=topic,
            statement=rows[-1].payload["text"],
            columns=list(columns),
            status="handled" if rows[-1].payload.get("status") == "handled" else "open",
            run_ids=sorted({str(r.run_id) for r in rows}),
        )
        for (pair, topic, columns), rows in sorted(groups.items())
    ]


def rival_lines(rivals: Sequence[RivalView]) -> list[str]:
    return [
        f"[{r.status}] {r.topic}"
        + (f" ({', '.join(r.columns)})" if r.columns else "")
        + (f" against {r.pair}" if r.pair else "")
        + f": {r.statement} (runs {', '.join(_short(x) for x in r.run_ids[:_POINTER_LIMIT])})"
        for r in sorted(rivals, key=lambda r: (r.status != "open", r.pair or "", r.topic))
    ]


def _render(header: list[str], sections: list[tuple[str, list[str]]], cut: int) -> str:
    lines = list(header)
    for title, items in sections:
        if items:
            lines.append(f"{title}:")
            lines += [f"- {item}" for item in items]
    if cut:
        lines.append(f"({cut} older items cut; project_records has them.)")
    return "\n".join(lines)


def render_brief(
    *,
    problem: str | None,
    claims: Sequence[ClaimView],
    tried: Sequence[TriedCount],
    work: Sequence[str],
    dead_ends: Sequence[tuple[Any, str]],
    found_lessons: Sequence[str],
    decisions: Sequence[str],
    rivals: Sequence[str] = (),
    tokens_used: int,
    token_budget: int,
    snapshot_sha256: str | None,
    cap: int,
) -> tuple[str, int]:
    """The brief and the number of items cut to keep it within `cap` characters.

    The order is fixed: the pinned research case; claims by status; open work; dead ends; what
    earlier runs tried on this snapshot; lessons; the decisions of the researcher; budget used.
    When the text is over the cap the oldest detail goes first. Claims are ranked by the age of
    their newest run, work and lessons by their order, dead ends by their record."""
    header = [
        "Research case: " + ((problem or "not settled yet")[:_PROBLEM_CHARS]),
        f"Budget used: {tokens_used} of {token_budget} tokens in this run.",
    ]
    # Each item is (age, section index, line); a lower age is older and is cut first.
    ranked: list[tuple[int, int, str]] = []
    age = 0
    ordered_claims = sorted(claims, key=lambda c: CLAIM_ORDER.index(c.status))
    for c in ordered_claims:
        scope = f" @{c.claim_scope}" if c.claim_scope else ""
        runs = ", ".join(_short(r) for r in c.run_ids[:_POINTER_LIMIT])
        ranked.append(
            (age, 0, f"{c.claim_key}{scope} is {c.status}: {c.tests} tests in runs {runs}")
        )
        age += 1
    for line in work:
        ranked.append((age, 1, line))
        age += 1
    for _record, line in dead_ends:
        ranked.append((age, 2, line))
        age += 1
    for t in tried:
        if t.snapshot_sha256 == snapshot_sha256:
            ranked.append(
                (
                    age,
                    3,
                    f"{t.count} {t.procedure} tests in {t.procedures} procedures already tried "
                    "on these rows",
                )
            )
            age += 1
    for line in found_lessons:
        ranked.append((age, 4, line))
        age += 1
    for line in decisions:
        ranked.append((age, 5, line))
        age += 1
    # the rivals carried to this run are its newest facts: they are cut last
    for line in rivals:
        ranked.append((age, 6, line))
        age += 1
    titles = [
        "Claims by status",
        "Open work",
        f"Dead ends ({len(dead_ends)})",
        "Tried before",
        "Lessons",
        "Decisions of the researcher",
        "Rival explanations earlier plans named",
    ]

    def text(items: list[tuple[int, int, str]], cut: int) -> str:
        by_section = [[line for _, s, line in items if s == i] for i in range(len(titles))]
        return _render(header, list(zip(titles, by_section, strict=True)), cut)

    kept = list(ranked)
    cut = 0
    rendered = text(kept, cut)
    # Cut by age, oldest first.
    drop_order = sorted(range(len(kept)), key=lambda i: kept[i][0])
    for index in drop_order:
        if len(rendered) <= cap:
            break
        kept[index] = (-1, -1, "")
        cut += 1
        rendered = text([k for k in kept if k[1] >= 0], cut)
    if len(rendered) > cap:  # the fixed lines alone do not fit: keep their start
        rendered = rendered[: cap - 1] + "."
    return rendered, cut


def open_requests(records: Iterable[Any], scope: str | None) -> list[Any]:
    """The requests addressed to ``scope`` that no later record has replaced and that are still
    open, oldest first. Without a scope, every open request."""
    every = ordered(records)
    replaced = {r.supersedes for r in every if r.supersedes is not None}
    return [
        r
        for r in every
        if r.kind == "request"
        and r.id not in replaced
        and (r.payload or {}).get("request_state") == "open"
        and (scope is None or (r.payload or {}).get("to") == scope)
    ]


class LineageStep(NamedTuple):
    """One pinned object on the way from a result back to the data."""

    record_id: str
    schema_id: str
    artifact_id: str
    sha256: str
    stage_key: str | None
    run_id: str


class Lineage(NamedTuple):
    """The objects a record was built on, nearest first, the pins that name no object record
    (``unresolved``: an artifact no stage published, or one whose hash differs from the pin) and
    the dataset snapshot of the starting record."""

    steps: list[LineageStep]
    unresolved: list[ObjectPin]
    snapshot_sha256: str | None


def lineage(records: Iterable[Any], record_id: str) -> Lineage | None:
    """The chain of pinned objects behind a record (a finding, a test verdict, an object): the
    objects its stage run published, then those each was built on, down to the first stage that
    took no input. None when no record has this id. A pure function of the records."""
    every = ordered(records)
    start = next((r for r in every if str(r.id) == record_id), None)
    if start is None:
        return None
    objects = [r for r in every if r.kind == "object"]
    by_artifact = {(r.payload or {}).get("artifact_id"): r for r in objects}
    if start.kind == "object":
        queue = [start]
    else:
        queue = [r for r in objects if r.stage_run_id and r.stage_run_id == start.stage_run_id]
    steps: list[LineageStep] = []
    unresolved: list[ObjectPin] = []
    seen: set[str] = set()
    while queue:
        record = queue.pop(0)
        payload = record.payload or {}
        artifact_id = payload.get("artifact_id")
        if artifact_id in seen:
            continue
        seen.add(artifact_id)
        steps.append(
            LineageStep(
                str(record.id),
                payload.get("schema_id", ""),
                artifact_id,
                payload.get("sha256", ""),
                payload.get("stage_key"),
                str(record.run_id),
            )
        )
        for raw in payload.get("pins") or []:
            try:
                pin = ObjectPin.model_validate(raw)
            except ValidationError:
                continue
            found = by_artifact.get(pin.artifact_id)
            if found is None or (found.payload or {}).get("sha256") != pin.sha256.lower():
                unresolved.append(pin)
            else:
                queue.append(found)
    return Lineage(steps, unresolved, start.snapshot_sha256)


def build_views(
    records: Iterable[Any],
    *,
    run_id: str,
    viewer_snapshot: str | None,
    problem: str | None,
    tokens_used: int,
    token_budget: int,
    brief_chars: int,
    lesson_min_runs: int,
    run_files: Mapping[str, str] | None = None,
    owner: str | None = None,
    own_stage_runs: Collection[str] = (),
    scope: str | None = None,
) -> ProjectViews:
    """All the views of one project for one run, from its records. ``run_files`` names the
    dataset file each run of the project was started on (``earlier_answers``); ``owner`` is the
    user who started the viewing run, whose settled premises it takes (``settled_premises``);
    ``own_stage_runs`` are the earlier stage runs of the viewing stage in this run, whose
    premises it takes as well. ``scope`` is the stage the views are for: it sees the open requests
    addressed to it."""
    every = ordered(records)
    # a premise reaches the run as a record it takes, never as a line of the records view
    # and the partition ledger reaches it as `partitions`, spanning projects
    rows = [r for r in every if r.kind not in ("premise", "partition")]
    claims = claim_views(rows, viewer_snapshot)
    tried = tried_counts(rows)
    work = open_work(rows, claims)
    found = lessons(rows, lesson_min_runs)
    answers = earlier_answers(rows, viewer_snapshot, run_id, run_files)
    rivals = rival_views(rows, run_id)
    brief, cut = render_brief(
        problem=problem,
        claims=claims,
        tried=tried,
        work=work,
        dead_ends=_dead_ends(rows),
        found_lessons=found,
        decisions=decisions_of(rows),
        rivals=rival_lines(rivals),
        tokens_used=tokens_used,
        token_budget=token_budget,
        snapshot_sha256=viewer_snapshot,
        cap=brief_chars,
    )
    return ProjectViews(
        run_id=run_id,
        snapshot_sha256=viewer_snapshot,
        brief=brief,
        brief_cut=cut,
        claims=claims,
        tried=tried,
        open_work=work,
        lessons=found,
        records=[record_view(r, viewer_snapshot) for r in rows],
        requests=[record_view(r, viewer_snapshot) for r in open_requests(rows, scope)]
        if scope
        else [],
        earlier_answers=answers,
        rivals=rivals,
        premises=settled_premises(
            every,
            viewer_snapshot or (run_files or {}).get(run_id),
            owner,
            other_than=run_id,
            own_stage_runs=own_stage_runs,
        ),
    )
