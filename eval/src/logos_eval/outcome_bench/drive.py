"""Run one generated table through the Platform with the simulated researcher, to the lock or
through Execution, the way the end-to-end driver does, and save what the scorer reads.

Every request to the Platform passes a guard that refuses one carrying a field of the truth. The
model keys go to the Platform as the end-to-end driver sends them; nothing here writes them.
"""

from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path
from typing import Any

import httpx
from logos_dataset.documents import text_of

from logos_eval.e2e import (
    AWAITING_RESEARCHER,
    FINISHED,
    NEXT_INPUT_MISSING,
    PI_NOT_DONE,
    RESEARCH_PIPELINE,
    TRANSIENT_POLLS,
    Config,
    Platform,
    PlatformError,
    Record,
    offered_ids,
    save_objects,
    send_back_missing,
    start,
    told_missing,
    write_run_files,
)
from logos_eval.env import RunEnv
from logos_eval.outcome_bench import world
from logos_eval.outcome_bench.researcher import Researcher

DESIGN, EXECUTION = "experiment_design", "execution"
#: The smallest honest literature review: one search round on one source, fewer records per
#: query and per round. It still screens, fills cards and checks their quotes, and the review
#: states the stopping rule it did not meet.
CHEAP_HYPOTHESIS = {
    "max_search_rounds": 1,
    "brief_search_rounds": 1,
    "literature_sources": ["openalex"],
    "literature_max_results_per_query": 10,
    "max_screened_per_round": 40,
}


class TruthLeak(RuntimeError):
    """A request to the Platform carried a field of the truth."""


def markers(truth: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Strings of the truth that no request may carry: everywhere, and outside the uploaded table
    (a number of the truth can occur in a data cell by chance). A round value such as 3 is too
    common to check by its string, so only values with four significant characters count."""
    estimand = truth["estimand"]
    anywhere = [
        truth["table_id"],
        truth["structure"]["name"],
        estimand["function"]["formula"],
        "mediated_per_unit",
    ]
    numbers = []
    for value in (estimand["value"], estimand["crude"], estimand.get("whole_table")):
        if value is None:
            continue
        text = f"{value:.4g}"
        if len(text.lstrip("-").replace(".", "")) >= 4:
            numbers.append(text)
    return anywhere, numbers


class TruthGuard(httpx.BaseTransport):
    """The transport of the bench's Platform client: it checks each request before it leaves
    against the truth of the table being run (``watch``) and of every table run before it."""

    def __init__(self, inner: httpx.BaseTransport | None = None) -> None:
        self.anywhere: list[str] = []
        self.numbers: list[str] = []
        self.declared: list[bytes] = []
        self.inner = inner or httpx.HTTPTransport()
        self.checked = 0

    def watch(self, truth: dict[str, Any]) -> None:
        anywhere, numbers = markers(truth)
        self.anywhere += anywhere
        self.numbers += numbers

    def declare(self, document: bytes) -> None:
        """Name a file that may be uploaded besides the table: the data dictionary ``world``
        wrote. A request that carries any other PDF is refused."""
        self.declared.append(document)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        raw = request.read()
        body = raw.decode("utf-8", "replace")
        text = f"{request.url}\n{body}"
        found = [m for m in self.anywhere if m in text]
        if b"%PDF-" in raw and not any(document in raw for document in self.declared):
            found.append("a PDF that is not the declared data dictionary")
        if not request.headers.get("content-type", "").startswith("multipart/"):
            found += [m for m in self.numbers if m in text]
        if found:
            raise TruthLeak(f"a request to {request.url.path} carries the truth: {found}")
        self.checked += 1
        return self.inner.handle_request(request)

    def close(self) -> None:
        self.inner.close()


def check_table(path: Path, truth: dict[str, Any]) -> None:
    """The uploaded table holds only the columns of the truth's table, under a neutral name."""
    header = path.read_text(encoding="utf-8").split("\n", 1)[0].strip().split(",")
    if set(header) != set(truth["columns"]) or path.stem != "table":
        raise TruthLeak(f"the upload {path.name} is not the bare table: {header}")


def _plain(text: str) -> str:
    """Text as a reader of a PDF may return it: one space between words, one kind of quote."""
    return " ".join(text.translate(str.maketrans({"‘": "'", "’": "'"})).split())


def check_codebook(path: Path, truth: dict[str, Any]) -> None:
    """The uploaded data dictionary holds only the text ``world`` generated for the table: no
    word of a role, and nothing of the text added or left out."""
    book = truth["codebook"]
    if book["setting"] == "none" or path.name != "codebook.pdf":
        raise TruthLeak(f"the upload {path.name} is not a declared data dictionary")
    text = _plain(text_of(path.name, path.read_bytes()))
    said = [w for w in world.FORBIDDEN_WORDS if w in text.lower()]
    if said:
        raise TruthLeak(f"the data dictionary uses role words: {said}")
    if text != _plain(book["text"]):
        raise TruthLeak("the data dictionary holds a passage that world did not generate")


def drive(
    platform: Platform,
    record: Record,
    researcher: Researcher,
    out: Path,
    *,
    through_execution: bool,
    limit_seconds: float,
    poll_seconds: float = 10.0,
    pi_seconds: float = 600.0,
) -> str:
    """Answer the gates and accept the stages until the last wanted stage completes, the run ends,
    a stage fails or the limit passes. Returns how far the run got."""
    assert record.project_id and record.run_id
    project_id, run_id = record.project_id, record.run_id
    last = EXECUTION if through_execution else DESIGN
    deadline = time.monotonic() + limit_seconds
    answered: set[tuple[str, str]] = set()
    accepted: set[str] = set()
    sent_back: set[str] = set()
    endorsed: set[str] = set()
    held: dict[str, float] = {}
    selections: dict[str, dict[str, Any]] = {}
    seq, bad_polls = 0, 0
    while True:
        try:
            # the stages first: every event behind a stage state read here is then in ``new``
            run = platform.run(project_id, run_id)
            record.stages = platform.stages(project_id, run_id)
            new = platform.events(project_id, run_id, seq)
            bad_polls = 0
        except PlatformError as exc:
            bad_polls += 1
            if not (exc.status == 0 or exc.status >= 500) or bad_polls > TRANSIENT_POLLS:
                raise
            time.sleep(poll_seconds)
            continue
        record.events.extend(new)
        seq = new[-1]["seq"] if new else seq
        for event in new:
            payload = event.get("payload") or {}
            if event.get("type") in ("run.gate_opened", "run.published") and payload.get(
                "selection"
            ):
                selections[event.get("stage_run_id") or ""] = payload["selection"]
        rows = platform.open_consultations(project_id, run_id)
        thinking = {r.get("stage_key") for r in rows if r["status"] in PI_NOT_DONE}
        for row in rows:
            if row["status"] == AWAITING_RESEARCHER and row["id"] not in endorsed:
                platform.endorse(project_id, run_id, row["id"])
                endorsed.add(row["id"])
        healing = (run.get("recovery") or {}).get("state") == "healing"
        for stage in record.stages:
            if stage["status"] == "FAILED" and not healing:
                failure = stage.get("failure") or {}
                record.fail(
                    stage["stage_key"], str(failure.get("code")), str(failure.get("message"))
                )
                return f"failed in {stage['stage_key']}"
        before = set(sent_back)
        for stage in record.stages:
            sid, key = stage["stage_run_id"], stage["stage_key"]
            gate = stage.get("open_gate")
            if gate and (sid, gate["gate_id"]) not in answered:
                body = researcher.answer(gate, key)
                if gate.get("digest"):  # the answer is bound to the gate the researcher read
                    body = {**body, "gate_digest": gate["digest"]}
                platform.answer_gate(project_id, run_id, sid, gate["gate_id"], body)
                answered.add((sid, gate["gate_id"]))
            if sid in sent_back or sid in accepted or stage["status"] != "COMPLETED":
                continue
            if key in thinking and time.monotonic() < held.setdefault(
                sid, time.monotonic() + pi_seconds
            ):
                continue
            save_objects(platform, record, stage, out)
            told = told_missing(record.events, sid)
            if told is not None:
                missing = [str(m) for m in told.get("missing") or []]
                if send_back_missing(
                    platform, record, stage, missing, str(told.get("text") or ""), "completion"
                ):
                    sent_back.add(sid)
                    continue
                return f"{key} ended without its hand-off"
            chosen = offered_ids(selections[sid]) if sid in selections else {}
            if key == last and not through_execution:
                return "lock"
            try:
                platform.accept(project_id, run_id, sid, chosen)
            except PlatformError as exc:
                if exc.code != NEXT_INPUT_MISSING:
                    raise
                # the Platform's attention came after the stage state this poll read
                if send_back_missing(platform, record, stage, [], exc.message, "accept"):
                    sent_back.add(sid)
                    continue
                return f"{key} ended without its hand-off"
            if key == last:
                return "execution"
            accepted.add(sid)
        if run["status"] in FINISHED and not sent_back - before:
            record.fail(None, f"RUN_{run['status'].upper()}", run.get("failure_message") or "")
            return f"run {run['status']}"
        if time.monotonic() > deadline:
            current = (run.get("current_stage") or {}).get("stage_key")
            record.fail(current, "BENCH_TIMEOUT", f"more than {limit_seconds:.0f}s")
            return f"timeout in {current}"
        time.sleep(poll_seconds)


def run_one(
    platform: Platform,
    env: RunEnv,
    table: Path,
    truth: dict[str, Any],
    researcher: Researcher,
    out: Path,
    *,
    through_execution: bool,
    limit_seconds: float,
    poll_seconds: float,
    codebook: Path | None = None,
) -> str:
    """Upload ``table`` (and the data dictionary ``codebook``, as the run's documentation), start
    a run on the truth's question and drive it; writes ``run.json``, ``events.jsonl``, the
    objects, the reports and ``researcher.json`` under ``out``."""
    check_table(table, truth)
    if codebook is not None:
        check_codebook(codebook, truth)
    elif truth["codebook"]["setting"] != "none":
        raise TruthLeak("the truth declares a data dictionary and none is uploaded")
    record = Record()
    config = Config(problem=truth["question"]["text"], pipeline=RESEARCH_PIPELINE)
    reached = "not started"
    try:
        start(
            platform,
            record,
            env,
            table,
            config,
            time.strftime("%Y%m%d-%H%M%S"),
            documentation=codebook,
        )
        reached = drive(
            platform,
            record,
            researcher,
            out,
            through_execution=through_execution,
            limit_seconds=limit_seconds,
            poll_seconds=poll_seconds,
        )
    except PlatformError as exc:
        record.fail(None, exc.code, exc.message)
        reached = f"platform error {exc.code}"
    finally:
        record.answers = researcher.log
        write_run_files(record, out)
        bundle = out / "objects" / "execution.bundle.v1.json"
        findings = (
            json.loads(bundle.read_text(encoding="utf-8")).get("findings") or []
            if bundle.is_file()
            else []
        )
        # its reply to each order question of a conditional finding, one per column
        replies = {
            f["hypothesis_id"]: researcher.order_replies(f) for f in findings if f.get("questions")
        }
        (out / "researcher.json").write_text(
            json.dumps(
                {
                    "knowledge": researcher.knowledge.as_dict(),
                    "answers": researcher.log,
                    **({"finding_replies": replies} if replies else {}),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        if record.run_id and reached != "execution":
            # the run waits at its last stage; it no longer needs a place of the engine
            with contextlib.suppress(PlatformError):
                platform.abandon(record.project_id or "", record.run_id)
    return reached
