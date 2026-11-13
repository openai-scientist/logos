"""The scheduler of a stage's units: units that read and write different objects run at once, two
writers of one object never overlap, ``after`` holds, one at a time keeps the declared order, a
question's units go first, and the test mode starts units in the same order whatever they take."""

import asyncio
import random
import threading
import time

import pytest

from logos_engine.harness import Actor, Workspace
from logos_engine.harness.journal import HarnessState, Journal
from logos_engine.harness.schedule import Scheduler, Unit, chain, feeders

from .conftest import FakeCtx


class Recorder:
    """Units that sleep and record when they ran, by key."""

    def __init__(self) -> None:
        self.intervals: dict[str, tuple[float, float]] = {}

    def unit(self, key: str, seconds: float = 0.01, **declared) -> Unit:
        async def run(ctx, ws) -> None:
            start = time.monotonic()
            await asyncio.sleep(seconds)
            self.intervals[key] = (start, time.monotonic())

        return Unit("derive", key, run, **declared)

    def overlap(self, a: str, b: str) -> bool:
        (a0, a1), (b0, b1) = self.intervals[a], self.intervals[b]
        return a0 < b1 and b0 < a1


async def test_independent_units_run_at_once_and_one_at_a_time_does_not():
    for concurrency, overlapped in ((2, True), (1, False)):
        rec = Recorder()
        units = [rec.unit("screening", 0.05), rec.unit("describe", 0.05)]
        await Scheduler(FakeCtx(), None, concurrency).run(units)
        assert rec.overlap("screening", "describe") is overlapped


async def test_two_writers_of_one_object_never_overlap_and_run_in_declared_order():
    rec = Recorder()
    units = [
        rec.unit("first", 0.05, writes=frozenset({"recipe"})),
        rec.unit("second", 0.01, writes=frozenset({"recipe"})),
        rec.unit("reader", 0.01, reads=frozenset({"recipe"})),
    ]
    scheduler = Scheduler(FakeCtx(), None, 4)
    await scheduler.run(units)
    assert scheduler.started == ["first", "second", "reader"]
    assert not rec.overlap("first", "second") and not rec.overlap("second", "reader")


async def test_a_unit_runs_after_the_units_it_names():
    rec = Recorder()
    units = [rec.unit("late", 0.01, after=("slow",)), rec.unit("slow", 0.05)]
    await Scheduler(FakeCtx(), None, 4).run(units)
    assert rec.intervals["late"][0] >= rec.intervals["slow"][1]


async def test_one_at_a_time_runs_the_declared_order_and_a_question_does_not_reorder_it():
    rec = Recorder()
    units = [rec.unit("a"), rec.unit("b"), rec.unit("c", feeds_question=True)]
    scheduler = Scheduler(FakeCtx(), None, 1)
    await scheduler.run(units)
    assert scheduler.started == ["a", "b", "c"]


async def test_the_units_a_question_waits_for_start_first_when_units_run_at_once():
    rec = Recorder()
    units = [
        rec.unit("screening", writes=frozenset({"anomalies"}), slot="table"),
        rec.unit("reading", writes=frozenset({"card"}), slot="table"),
        rec.unit("ask_outcome", reads=frozenset({"card"}), feeds_question=True),
    ]
    assert feeders(units) == {"reading", "ask_outcome"}
    scheduler = Scheduler(FakeCtx(), None, 4)
    await scheduler.run(units)
    # the table slot holds one unit: the one the question needs takes it first
    assert scheduler.started[0] == "reading"


async def test_a_slot_holds_no_more_units_than_its_room():
    rec = Recorder()
    units = [rec.unit(f"t{i}", 0.02, slot="table") for i in range(3)]
    await Scheduler(FakeCtx(), None, 4).run(units)
    assert not any(rec.overlap(f"t{i}", f"t{j}") for i in range(3) for j in range(i + 1, 3))


def _random_units(rng: random.Random, rec: Recorder, count: int) -> list[Unit]:
    objects = ["a", "b", "c", "d"]
    units = []
    for i in range(count):
        reads = frozenset(rng.sample(objects, rng.randint(0, 2)))
        writes = frozenset(rng.sample(objects, rng.randint(0, 1)))
        after = tuple(f"u{j}" for j in range(i) if rng.random() < 0.15)
        units.append(
            rec.unit(f"u{i}", rng.uniform(0.001, 0.02), reads=reads, writes=writes, after=after)
        )
    return units


@pytest.mark.parametrize("seed", range(6))
async def test_random_units_keep_every_dependency(seed):
    rng = random.Random(seed)
    rec = Recorder()
    units = _random_units(rng, rec, 10)
    await Scheduler(FakeCtx(), None, 4).run(units)
    by_key = {u.key: u for u in units}
    for i, earlier in enumerate(units):
        for later in units[i + 1 :]:
            if earlier.writes & (later.reads | later.writes) or earlier.reads & later.writes:
                assert rec.intervals[later.key][0] >= rec.intervals[earlier.key][1]
        for key in earlier.after:
            assert rec.intervals[earlier.key][0] >= rec.intervals[by_key[key].key][1]


async def test_in_the_test_mode_the_order_of_starts_does_not_depend_on_how_long_units_take():
    orders = []
    for seed in range(4):
        rng = random.Random(seed)
        rec = Recorder()
        units = [
            rec.unit(f"u{i}", rng.uniform(0.001, 0.02), writes=frozenset({f"o{i % 3}"}))
            for i in range(8)
        ]
        scheduler = Scheduler(FakeCtx(), None, 3, deterministic=True)
        await scheduler.run(units)
        orders.append(scheduler.started)
    assert all(order == orders[0] for order in orders)


async def test_the_first_error_ends_the_run_once_running_units_end_and_starts_nothing_more():
    rec = Recorder()

    async def boom(ctx, ws):
        raise RuntimeError("broken")

    units = [Unit("prelude", "boom", boom), rec.unit("next", after=("boom",))]
    scheduler = Scheduler(FakeCtx(), None, 2)
    with pytest.raises(RuntimeError, match="broken"):
        await scheduler.run(units)
    assert scheduler.started == ["boom"]


async def test_every_unit_emits_a_span_with_its_time_and_its_wait_for_a_slot():
    ctx = FakeCtx()
    rec = Recorder()
    await Scheduler(ctx, None, 4).run(
        [rec.unit("one", 0.02, slot="table"), rec.unit("two", 0.02, slot="table")]
    )
    spans = {p["name"]: p for t, p in ctx.emitted if t == "toy.span"}
    assert set(spans) == {"one", "two"}
    assert spans["one"]["kind"] == "derive" and spans["one"]["ms"] >= 15
    assert spans["two"]["queued_ms"] >= 15  # it waited for the table slot


def test_an_old_prelude_becomes_a_chain_in_its_order():
    def reading(ctx, ws):
        return None

    def quality(ctx, ws):
        return None

    units = chain([reading, quality])
    assert [u.key for u in units] == ["reading", "quality"]
    assert units[1].after == ("reading",) and units[0].kind == "prelude"


async def test_a_sync_unit_runs_off_the_event_loop():
    loop_thread = []

    def work(ctx, ws):
        import threading

        loop_thread.append(threading.current_thread() is threading.main_thread())

    await Scheduler(FakeCtx(), None, 1).run(chain([work]))
    assert loop_thread == [False]


def test_a_unit_of_an_unknown_kind_or_slot_is_refused():
    with pytest.raises(ValueError, match="kind"):
        Unit("chore", "x", lambda c, w: None)
    with pytest.raises(ValueError, match="slot"):
        Unit("derive", "x", lambda c, w: None, slot="disk")


def test_a_function_after_a_unit_runs_after_that_unit():
    def reading(ctx, ws):
        return None

    def quality(ctx, ws):
        return None

    units = chain([reading, Unit("prelude", "screening", reading), quality])
    assert units[1].after == ()  # a unit stays as declared
    assert units[2].after == ("screening",)


class _SlowFirstSave:
    """A host whose first save of the state is slow, as a large state on a busy disk is."""

    engine_key = "toy"

    def __init__(self) -> None:
        self.saved: list[dict] = []
        self.first = True
        self.lock = threading.Lock()

    def write(self, name, data) -> None:
        return None

    def save_agent_state(self, name, state) -> None:
        with self.lock:
            slow, self.first = self.first, False
        if slow:
            time.sleep(0.3)
        self.saved.append(state)


def test_a_save_of_the_state_never_writes_over_a_newer_one_made_by_a_put():
    host = _SlowFirstSave()
    state = HarnessState()
    journal = Journal(host, state)
    ws = Workspace(host, journal)
    saving = threading.Thread(target=journal.save)  # the loop saves its own change
    saving.start()
    time.sleep(0.05)
    putting = threading.Thread(target=ws.put, args=("recipe", {"steps": 1}, Actor.code))
    putting.start()  # a unit puts from a worker thread meanwhile
    saving.join()
    putting.join()
    assert "recipe" in host.saved[-1]["versions"]  # the last save holds the put


async def test_a_unit_that_asks_holds_no_room_of_the_machine_and_emits_no_span():
    """The answer of a person is slow and uses no CPU: with two slots, the two other units still run
    together while a question stands open."""
    rec = Recorder()
    ctx = FakeCtx()
    units = [
        rec.unit("ask", 0.3, slot="gate", asks=True),
        rec.unit("one", 0.1),
        rec.unit("two", 0.1),
    ]
    scheduler = Scheduler(ctx, None, 2)
    await scheduler.run(units)
    assert scheduler.started[0] == "ask"
    assert rec.overlap("ask", "one") and rec.overlap("ask", "two") and rec.overlap("one", "two")
    assert {p["name"] for t, p in ctx.emitted if t == "toy.span"} == {"one", "two"}


async def test_two_units_that_ask_never_stand_open_together():
    rec = Recorder()
    units = [
        rec.unit("first", 0.05, slot="gate", asks=True),
        rec.unit("second", 0.05, slot="gate", asks=True),
    ]
    await Scheduler(FakeCtx(), None, 4).run(units)
    assert not rec.overlap("first", "second")


def test_a_unit_that_asks_must_take_the_gate_slot():
    with pytest.raises(ValueError, match="gate"):
        Unit("prelude", "x", lambda c, w: None, asks=True)
