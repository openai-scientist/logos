"""The prelude as units of the harness scheduler: which jobs run side by side, what each waits for,
and that the objects it leaves are those of the prelude that runs one job after the other."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest
from logos_engine.harness import Workspace, bound_workspace
from logos_engine.harness.schedule import Scheduler, chain

from logos_dataset import prelude, tables
from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.prelude import PRELUDE_UNITS
from logos_dataset.settings import DatasetSettings
from tests import support
from tests.fakes import case_params
from tests.support import StubCtx, prepared

PAUSE = 0.15  # how long each timed job holds its slot, so that jobs that run together overlap


def _run_units(concurrency: int) -> Callable[[Any, Any], None]:
    """A prelude step that runs the stage's units on the scheduler, as the harness does."""

    def run(ctx: Any, ws: Any) -> None:
        asyncio.run(Scheduler(ctx, ws, concurrency).run(chain(PRELUDE_UNITS)))

    return run


class Timed:
    """The start and the end of each job of one prelude run, as seen from the code it calls."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.seen: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()
        real_answered, real_split, real_card = tables.answered, prelude.split_of, prelude.build_card

        def answered(ctx, ws, source_id, calls, recipe=None):
            started = time.monotonic()
            out = real_answered(ctx, ws, source_id, calls, recipe)
            time.sleep(PAUSE)
            self._note(f"{calls[0].op}:{source_id}", started)
            return out

        def split_of(*args, **kwargs):
            started = time.monotonic()
            out = real_split(*args, **kwargs)
            time.sleep(PAUSE)
            self._note("split", started)
            return out

        def build_card(*args, **kwargs):
            started = time.monotonic()
            out = real_card(*args, **kwargs)
            self._note("card", started)
            return out

        monkeypatch.setattr(tables, "answered", answered)
        monkeypatch.setattr(prelude, "split_of", split_of)
        monkeypatch.setattr(prelude, "build_card", build_card)

    def _note(self, name: str, started: float) -> None:
        with self._lock:
            self.seen[name] = (started, time.monotonic())

    def overlap(self, one: str, other: str) -> bool:
        (a, b), (c, d) = self.seen[one], self.seen[other]
        return a < d and c < b

    def most_at_once(self) -> int:
        edges = sorted(
            [(s, 1) for s, _ in self.seen.values()] + [(e, -1) for _, e in self.seen.values()]
        )
        now = best = 0
        for _, step in edges:
            now += step
            best = max(best, now)
        return best


def _after_prelude(tmp_path, monkeypatch, concurrency: int) -> tuple[Timed, StubCtx, Workspace]:
    timed = Timed(monkeypatch)
    # the intent job is one of the units: they run alone
    monkeypatch.setattr(support, "PRELUDE", [_run_units(concurrency)])
    ctx, ws = prepared(tmp_path, fresh=True)
    return timed, ctx, ws


def test_the_split_is_drawn_beside_the_quality_and_the_card_waits_for_every_answer(
    tmp_path, monkeypatch
):
    timed, ctx, _ = _after_prelude(tmp_path, monkeypatch, 2)
    assert timed.overlap("quality:primary", "split")
    assert timed.most_at_once() <= 2  # the stage's concurrency
    card_started = timed.seen["card"][0]
    for before in ("quality:primary", "split", "missingness:primary", "text_variants:primary"):
        assert timed.seen[before][1] <= card_started, before
    # every job spans once, as a unit of the prelude
    spans = [p for t, p, _ in ctx.emitted if t == "dataset.span" and p["kind"] == "prelude"]
    assert sorted(s["name"] for s in spans) == sorted(
        [
            "prelude_intent",
            "read",
            "survey",
            "split",
            "missingness",
            "text_variants",
            "card",
            "documents",
            "harmonisation",
            "screening",
        ]
    )
    assert prelude._HELD == {}  # the tables are let go when the prelude ends


def test_with_one_slot_the_jobs_run_one_after_the_other(tmp_path, monkeypatch):
    timed, _, _ = _after_prelude(tmp_path, monkeypatch, 1)
    assert timed.most_at_once() == 1
    assert not timed.overlap("quality:primary", "split")


@pytest.mark.parametrize("local", [False, True])
def test_the_units_leave_the_objects_the_plain_prelude_leaves(tmp_path, monkeypatch, local):
    plain_ctx, plain_ws = prepared(tmp_path, fresh=True, local=local)
    monkeypatch.setattr(support, "PRELUDE", [_run_units(2)])
    units_ctx, units_ws = prepared(tmp_path, fresh=True, local=local)

    def objects(ws):
        return {name: to_jsonable(ws.get(name)) for name in ws.names()}

    assert objects(units_ws) == objects(plain_ws) and objects(plain_ws)
    assert units_ctx.files == plain_ctx.files


def test_a_run_that_came_without_data_reads_nothing(tmp_path):
    ctx = StubCtx(DatasetSettings(), case_params("Does remote work raise pay?"), [])
    ws = Workspace(ctx)  # type: ignore[arg-type]
    with bound_workspace(ws):
        asyncio.run(Scheduler(ctx, ws, 2).run(chain(PRELUDE_UNITS)))
    assert ws.get("sources") == []
    assert ws.get("data_card") is None and ws.get("profile") is None
    assert prelude._HELD == {}
