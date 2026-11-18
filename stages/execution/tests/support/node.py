"""A fake Local Node: answers ``execution`` jobs over the world's own table with what the Node
releases (``offline.execution`` of the Local Node runtime, then its Rust gate): the lock check, the
rehearsal and the cards of a prelude, or one ``program_result`` on the confirmation rows with its
counts rounded down to 10 and the keys that hold nothing left out."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any

from logos_contract import JobRequest, JobResult
from logos_contract.data_content import content_sha256

from logos_execution.data import lockcheck, rehearsal, tables
from logos_execution.data.results import program_result
from tests.support.world import World

STORAGE_LOCAL = {"dataset": {"storage": "local", "dataset_version_id": "dv-1", "sha256": "s" * 64}}


def round10(n: int) -> int:
    return n // 10 * 10


def release(result: dict[str, Any]) -> dict[str, Any]:
    """What the Node's gate lets out of a ``program_result``."""
    if result["not_computed"]:
        keep = ("experiment_id", "hypothesis_id", "kind", "not_computed")
        return {k: result[k] for k in keep}
    out = {k: v for k, v in result.items() if v is not None}
    out["n_used"] = round10(result["n_used"])
    estimate = dict(result["estimate"])
    estimate["n_used"] = round10(estimate["n_used"])
    if estimate.get("min_cell") is not None and estimate["min_cell"] >= 10:
        estimate["min_cell"] = round10(estimate["min_cell"])
    out["estimate"] = estimate
    return out


class FakeNode:
    def __init__(self, made: World) -> None:
        self.made = made
        self.path = made.folder / "so.csv"
        self.requests: list[JobRequest] = []
        #: A function of the request that answers instead of the Node, or None for the Node.
        self.override: Callable[[JobRequest], JobResult | None] | None = None

    def ops(self) -> list[str]:
        return [r.execution.op for r in self.requests]

    def run_job_blocking(self, request: JobRequest, **_: Any) -> JobResult:
        self.requests.append(request)
        if self.override is not None and (answer := self.override(request)) is not None:
            return answer
        return JobResult(
            status="done", runner_version="0.1.0", execution=self.answer(request.execution)
        )

    def answer(self, ask) -> dict[str, Any]:
        frame = tables.load_primary(self.path, "so.csv", ask.snapshot)
        labels = tables.part_labels(frame, ask.snapshot)
        if ask.op == "prelude":
            file_sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
            problems = lockcheck.problems(ask.plan, ask.lock, ask.snapshot, file_sha256, labels)
            entries, cards, answers = [], {}, {}
            if not problems:
                entries = rehearsal.rehearse(ask.plan, ask.snapshot, frame, ask.min_cell, answers)
                cards = {
                    hid: card.model_dump(mode="json")
                    for hid, card in rehearsal.cards(
                        ask.plan, ask.snapshot, frame, ask.min_cell, answers
                    ).items()
                }
            return {
                "content_sha256": content_sha256(self.path, "so.csv"),
                "lock_check": problems,
                "rehearsal": entries,
                "cards": cards,
            }
        result = program_result(
            ask.program,
            ask.card,
            frame,
            tables.part_rows(labels, "confirmation"),
            ask.seed,
            ask.permutation_k,
            kind=ask.kind,
            merge_rare_below=ask.merge_rare_below,
        )
        result.pop("seconds")
        return release(result)
