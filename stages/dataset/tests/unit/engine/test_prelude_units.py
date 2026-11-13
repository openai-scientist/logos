"""The prelude as units of the harness scheduler: which jobs run side by side, what each waits for,
when the card about the words read as missing is put to the researcher, and that the objects it
leaves are those of the prelude that runs one job after the other."""

from __future__ import annotations

import asyncio
import io
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from logos_engine.context import Answer
from logos_engine.harness import Workspace, bound_workspace
from logos_engine.harness.derive import Derivations, bound_derivations
from logos_engine.harness.schedule import Scheduler, chain

from logos_dataset import confirmations, mapping, prelude, screen, tables, words
from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.prelude import PRELUDE, PRELUDE_UNITS
from logos_dataset.settings import DatasetSettings
from tests import support
from tests.fakes import case_params
from tests.fixtures import pair
from tests.support import StubCtx, prepared

PAUSE = 0.15  # how long each timed job holds its slot, so that jobs that run together overlap


def _fresh(folder: Path, primary: bytes | None = None, away: bool = False) -> tuple[StubCtx, Any]:
    """A run before its prelude, on the small survey file or on ``primary``."""
    folder.mkdir(parents=True, exist_ok=True)
    own = support.input_file(folder, "in-primary", "survey_2025.csv", primary or pair.primary_csv())
    params = {
        **case_params(
            "How does the work setting relate to job satisfaction?",
            kind="explain",
            intent="Understand what drives developer satisfaction",
        ),
        "dataset": {"original_filename": "survey_2025.csv", "name": "Survey 2025"},
    }
    ctx = StubCtx(DatasetSettings(split_effect_size=0.5), params, [own])
    if away:
        from logos_contract.runs import InteractionMode

        ctx.request.interaction_mode = InteractionMode.auto
    return ctx, Workspace(ctx)  # type: ignore[arg-type]


def _units(ctx: Any, ws: Any, concurrency: int = 2) -> None:
    """The stage's units on the scheduler, as the harness runs them, then the screening joined."""
    with bound_workspace(ws):
        asyncio.run(Scheduler(ctx, ws, concurrency).run(chain(PRELUDE_UNITS)))
        screen.settle(ctx, ws)


def _run_units(ctx: Any, ws: Any) -> None:
    """One prelude step that runs the stage's units, for ``support.prepared``."""
    asyncio.run(Scheduler(ctx, ws, 2).run(chain(PRELUDE_UNITS)))


def _plain(ctx: Any, ws: Any) -> None:
    with bound_workspace(ws):
        for step in PRELUDE:
            step(ctx, ws)
        screen.settle(ctx, ws)


def _with_words() -> bytes:
    """The small survey file with two text columns that hold the word ``None`` in many rows: it may
    be an answer there, so the researcher is asked what it means."""
    frame = pd.read_csv(io.BytesIO(pair.primary_csv()))
    rows = range(len(frame))
    frame["Pets"] = ["None" if i % 3 == 0 else ("cat" if i % 2 else "dog") for i in rows]
    frame["Diet"] = ["None" if i % 4 == 0 else ("meat" if i % 2 else "veg") for i in rows]
    return frame.to_csv(index=False).encode()


class Paused(Exception):
    """The run stopped while a card was open."""


class StoredAsker:
    """The engine's ``ask``: a question is matched with the stored answer at its position and text,
    so a rerun gets the answer back without a second gate. ``script`` says what each gate that
    opens does: ``answer`` (keep all) or ``pause`` (the run stops with the card open)."""

    def __init__(
        self,
        script: list[str] | None = None,
        wait: float = 0.0,
        choice: str = confirmations.KEEP_ALL,
    ) -> None:
        self.script = list(script or [])
        self.choice = choice
        self.wait = wait
        self.entries: list[dict[str, Any]] = []
        self.position = 0
        self.calls: list[str] = []
        self.gates: list[str] = []
        self.at_gate: Callable[[], None] | None = None
        self.answered_at: float | None = None

    def rerun(self) -> None:
        self.position = 0  # a rerun of the step counts its questions from the start

    def __call__(self, question, options, recommended, why, *, header="", counted=True, **_):
        n, self.position = self.position, self.position + 1
        self.calls.append(question)
        if n >= len(self.entries) or self.entries[n]["question"] != question:
            self.entries[n:] = [{"question": question, "answer": None}]
        entry = self.entries[n]
        if entry["answer"] is None:
            self.gates.append(question)
            if self.at_gate is not None:
                self.at_gate()
            time.sleep(self.wait)  # the researcher reads the card
            if (self.script.pop(0) if self.script else "answer") == "pause":
                raise Paused
            label = next(o.label for o in options if o.id == self.choice)
            entry["answer"] = Answer(option_id=self.choice, label=label, text="", by="researcher")
            self.answered_at = time.monotonic()
        return entry["answer"]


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

    def finished(self) -> set[str]:
        with self._lock:
            return set(self.seen)


def test_the_split_runs_beside_the_numeric_oddities_and_the_card_waits_for_every_answer(
    tmp_path, monkeypatch
):
    timed = Timed(monkeypatch)
    ctx, ws = _fresh(tmp_path)
    _units(ctx, ws, 2)
    # the quality answer comes alone first: the question needs nothing else
    assert not timed.overlap("quality:primary", "split")
    assert timed.overlap("split", "missingness:primary")
    assert timed.most_at_once() <= 2  # the stage's concurrency
    card_started = timed.seen["card"][0]
    # the card waits for the answers of the table but not for the split: nothing the description
    # of the columns reads is in the split, which joins the card in a job of its own
    for before in ("quality:primary", "missingness:primary", "text_variants:primary"):
        assert timed.seen[before][1] <= card_started, before
    # every job spans once, as a unit of the prelude; the card to the researcher does not, because
    # the time it stands open is the researcher's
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
            "card_split",
            "harmonisation",
            "screening",
            "apply",
        ]
    )
    assert prelude._HELD == {}  # the tables are let go when the prelude ends


def test_with_one_slot_the_jobs_run_one_after_the_other(tmp_path, monkeypatch):
    timed = Timed(monkeypatch)
    ctx, ws = _fresh(tmp_path)
    _units(ctx, ws, 1)
    assert timed.most_at_once() == 1
    assert not timed.overlap("quality:primary", "split")
    assert not timed.overlap("split", "missingness:primary")


@pytest.mark.parametrize("local", [False, True])
def test_the_units_leave_the_objects_the_plain_prelude_leaves(tmp_path, monkeypatch, local):
    plain_ctx, plain_ws = prepared(tmp_path, fresh=True, local=local)
    monkeypatch.setattr(support, "PRELUDE", [_run_units])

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


# -- the card about the words read as missing --


def test_the_card_is_put_when_the_quality_answer_is_in_and_the_other_jobs_go_on(
    tmp_path, monkeypatch
):
    timed = Timed(monkeypatch)
    ctx, ws = _fresh(tmp_path, _with_words())
    ctx.ask = asker = StoredAsker(wait=1.0)
    seen_at_gate: list[set[str]] = []
    asker.at_gate = lambda: seen_at_gate.append(timed.finished())
    _units(ctx, ws, 2)
    (at_gate,) = seen_at_gate
    # the card opened with the quality answer in and nothing else of the reading done
    assert "quality:primary" in at_gate
    assert not {"split", "card", "missingness:primary", "text_variants:primary"} & at_gate
    # while it stood open the other jobs ran: the card of the data was written before the answer
    assert timed.seen["card"][1] < asker.answered_at
    assert timed.most_at_once() <= 2  # the open card holds no room of the machine
    (card,) = asker.gates
    assert "Pets" in card and "Diet" in card
    # the answer was written at the end of the prelude, as the question would have written it
    assert words.open_words(ws) == []
    kept = confirmations.recorded(ws)
    assert len(kept["answers"]) == 2 and len(kept["asked"]) == 2
    confirmations.settle(ctx, ws)
    assert len(asker.calls) == 1  # nothing is left to ask
    assert prelude._HELD == {}


def test_with_one_slot_the_card_is_put_after_the_reading_as_it_was(tmp_path, monkeypatch):
    timed = Timed(monkeypatch)
    ctx, ws = _fresh(tmp_path, _with_words())
    ctx.ask = asker = StoredAsker()
    seen_at_gate: list[set[str]] = []
    asker.at_gate = lambda: seen_at_gate.append(timed.finished())
    _units(ctx, ws, 1)
    (at_gate,) = seen_at_gate
    assert {"quality:primary", "split", "card"} <= at_gate
    assert words.open_words(ws) == []


def test_a_table_with_no_word_to_confirm_is_asked_nothing(tmp_path):
    ctx, ws = _fresh(tmp_path)
    ctx.ask = asker = StoredAsker()
    _units(ctx, ws, 2)
    assert asker.calls == []


def test_a_researcher_who_is_away_is_asked_nothing_and_the_words_are_closed(tmp_path):
    ctx, ws = _fresh(tmp_path, _with_words(), away=True)
    ctx.ask = asker = StoredAsker()
    _units(ctx, ws, 2)
    assert asker.calls == [] and words.open_words(ws) == []


def test_the_units_leave_the_objects_of_the_plain_prelude_with_the_card_answered(tmp_path):
    plain_ctx, plain_ws = _fresh(tmp_path / "plain", _with_words())
    plain_ctx.ask = StoredAsker()
    _plain(plain_ctx, plain_ws)
    confirmations.settle(plain_ctx, plain_ws)

    units_ctx, units_ws = _fresh(tmp_path / "units", _with_words())
    units_ctx.ask = StoredAsker()
    _units(units_ctx, units_ws, 2)

    for name in ("anomalies", "findings", "confirmations", "data_card", "dictionary"):
        assert to_jsonable(units_ws.get(name)) == to_jsonable(plain_ws.get(name)), name


# -- a run that stops with the card open --


def test_a_run_that_stops_at_the_open_card_asks_it_again_once_and_never_twice(
    tmp_path, monkeypatch
):
    """The step reruns from its start. The card comes back with the same words in the same place;
    the answer stored for it is given again with no new gate; what it confirms is written once."""
    ctx, ws = _fresh(tmp_path, _with_words())
    ctx.ask = asker = StoredAsker(["pause", "answer"])

    # run 1: the card is open and the run stops: nothing is written for it
    with pytest.raises(Paused):
        _units(ctx, ws, 2)
    assert confirmations.recorded(ws) == {"answers": [], "asked": []}

    # run 2: the same card, a gate again (no answer was stored); it is answered, and the write of
    # the answer fails (the run stops after the answer, before it is written)
    asker.rerun()
    real_apply = confirmations.apply_early

    def stops(*_args):
        raise Paused

    monkeypatch.setattr(confirmations, "apply_early", stops)
    with pytest.raises(Paused):
        _units(ctx, ws, 2)
    assert confirmations.recorded(ws) == {"answers": [], "asked": []}

    # run 3: the stored answer is given again with no gate, and it is written
    monkeypatch.setattr(confirmations, "apply_early", real_apply)
    asker.rerun()
    _units(ctx, ws, 2)

    assert len(asker.calls) == 3 and len(set(asker.calls)) == 1  # the same question each time
    assert len(asker.gates) == 2  # run 3 opened none
    kept = confirmations.recorded(ws)
    assert len(kept["answers"]) == 2 and len(kept["asked"]) == 2
    assert words.open_words(ws) == []

    # a rerun after the answer was written asks nothing
    asker.rerun()
    _units(ctx, ws, 2)
    assert len(asker.calls) == 3
    assert len(confirmations.recorded(ws)["answers"]) == 2


# -- the tables of a run that is waiting for the researcher --


def test_a_run_waiting_for_the_researcher_keeps_its_tables_when_other_runs_begin(
    tmp_path, monkeypatch
):
    """Four more runs begin while the first one's card is open: the tables of the first are not
    let go, so its prelude ends when the card is answered. Runs that wait for nobody are let go."""
    monkeypatch.setattr(prelude, "_HELD", {})
    monkeypatch.setattr(prelude, "_IDLE_S", 0.0)  # every run that does no work is let go at once
    ctx, ws = _fresh(tmp_path / "first", _with_words())
    ctx.ask = asker = StoredAsker()
    others: list[str] = []

    def other_runs_begin() -> None:
        for i in range(4):
            other_ctx, other_ws = _fresh(tmp_path / f"other{i}")
            with bound_workspace(other_ws):
                prelude._begin(other_ctx, other_ws)
            others.append(str(other_ctx.run_id))

    asker.at_gate = other_runs_begin
    _units(ctx, ws, 2)
    assert words.open_words(ws) == [] and ws.get("data_card") is not None
    assert prelude._HELD.keys() <= set(others)  # the first run dropped its own tables at its end
    assert str(ctx.run_id) not in prelude._HELD
    # control: the runs that did no work are the ones the limit let go
    assert others[0] not in prelude._HELD and len(prelude._HELD) == 3


def test_a_run_that_does_work_is_never_let_go_for_the_limit_of_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(prelude, "_HELD", {})
    monkeypatch.setattr(prelude, "_IDLE_S", 0.0)
    ctx, ws = _fresh(tmp_path / "first")
    with bound_workspace(ws):
        prelude._begin(ctx, ws)
    held = prelude._held(ctx)
    with held.working():
        for i in range(5):
            other_ctx, other_ws = _fresh(tmp_path / f"other{i}")
            with bound_workspace(other_ws):
                prelude._begin(other_ctx, other_ws)
        assert prelude._held(ctx) is held
    # nothing runs now: the next run to begin lets the oldest go
    other_ctx, other_ws = _fresh(tmp_path / "last")
    with bound_workspace(other_ws):
        prelude._begin(other_ctx, other_ws)
    with pytest.raises(Exception, match="before the job that reads"):
        prelude._held(ctx)


# -- the card has every suggestion the reading gives --


def _keyed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The key column of the file comes with a meaning a model wrote, so it is a suggestion too."""
    real = prelude._read_file

    def labelled(*args, **kwargs):
        read = real(*args, **kwargs)
        for v in read.variables:
            if v.kind == "identifier":
                v.label, v.label_source = "the number of a respondent", "llm"
        return read

    monkeypatch.setattr(prelude, "_read_file", labelled)


def test_a_word_in_two_columns_and_a_key_meaning_are_one_card_as_before(tmp_path, monkeypatch):
    _keyed(monkeypatch)
    plain_ctx, plain_ws = _fresh(tmp_path / "plain", _with_words())
    plain_ctx.ask = plain = StoredAsker()
    _plain(plain_ctx, plain_ws)
    confirmations.settle(plain_ctx, plain_ws)
    (plain_card,) = plain.calls
    # the control: the word in two columns is one line, the key another
    assert plain_card.count("\n- ") == 2 and "is a key that means" in plain_card

    ctx, ws = _fresh(tmp_path / "units", _with_words())
    ctx.ask = asker = StoredAsker()
    _units(ctx, ws, 2)
    assert asker.calls == [plain_card]  # one card of the same lines, nothing left to ask
    kept = confirmations.recorded(ws)
    assert sorted(a["kind"] for a in kept["answers"]) == ["key_meaning", "na_word", "na_word"]
    assert confirmations.pending(ws) == []


# -- an answer that changes a reading makes the job that reads it run again --


def test_the_answer_of_the_card_makes_the_screening_that_reads_the_dictionary_run_again(
    tmp_path, monkeypatch
):
    _keyed(monkeypatch)
    ctx, ws = _fresh(tmp_path, _with_words())
    ctx.ask = StoredAsker(choice=confirmations.ONE_BY_ONE)  # the card is answered: none applied
    _units(ctx, ws, 2)
    (key,) = [i for i in confirmations.pending(ws) if i["kind"] == "key_meaning"]
    early = confirmations.Early("2026-11-13")
    answer = Answer(option_id=confirmations.KEEP_ALL, label="", text="", by="researcher")
    early.cards = [([(key["line"], [key])], answer)]
    derivations = Derivations(ctx, ws, [mapping.SCREENING], "1", background=True, known={})

    async def answered() -> None:
        with bound_workspace(ws), bound_derivations(derivations):
            derivations.start()
            await derivations.settle_all()
            assert derivations.runs[screen.DERIVED] == 1
            # the answer writes the dictionary, which the screening reads
            await asyncio.to_thread(confirmations.apply_early, ws, early)
            await derivations.settle_all()
            await derivations.close()

    asyncio.run(answered())
    assert derivations.runs[screen.DERIVED] == 2
    assert [i for i in confirmations.pending(ws) if i["kind"] == "key_meaning"] == []
