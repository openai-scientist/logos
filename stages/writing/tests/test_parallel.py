"""Work of a step run at once, or begun before its turn."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from logos_writing.parallel import Ahead, Firsts, even_parts, side_by_side

CTX = SimpleNamespace(settings=SimpleNamespace(parallel_calls=4))


def test_parts_read_at_once_are_about_as_heavy_as_each_other():
    """COIL run c8ae194c: of three parts of four sentences, one held the long ones and took 44
    seconds while the others took eight."""
    items = [90, 80, 85, 95, 10, 12, 8, 9, 11, 7]
    parts = even_parts(items, 4, float)
    assert len(parts) == 3 and all(len(p) <= 4 for p in parts)
    assert sorted(x for p in parts for x in p) == sorted(items)
    loads = [sum(p) for p in parts]
    assert max(loads) < 190 < max(sum(items[n : n + 4]) for n in range(0, 10, 4))
    # Each part keeps the items' order, and the same items give the same parts.
    assert all([items.index(x) for x in p] == sorted(items.index(x) for x in p) for p in parts)
    assert even_parts(items, 4, float) == parts
    assert even_parts([], 4, float) == [] and even_parts([5], 4, float) == [[5]]


def test_work_begun_before_its_turn_is_taken_once_and_never_outlives_the_step():
    started, done = threading.Event(), threading.Event()

    def late() -> None:
        started.set()
        time.sleep(0.05)
        done.set()

    with Ahead(CTX) as ahead:
        ahead.begin("a", lambda: 1)
        ahead.begin("late", late)
        assert started.wait(5)
        assert ahead.take("a", lambda: 2) == 1
        # Taken up once; what was never begun runs when it is asked for.
        assert ahead.take("a", lambda: 2) == 2 and ahead.take("b", lambda: 3) == 3
    assert done.is_set()
    with Ahead(CTX) as ahead, pytest.raises(ValueError, match="no"):
        ahead.begin("bad", lambda: (_ for _ in ()).throw(ValueError("no")))
        ahead.take("bad", lambda: 0)


def test_where_calls_run_one_by_one_nothing_is_begun_early():
    ran = []
    with Ahead(SimpleNamespace(settings=SimpleNamespace(parallel_calls=1))) as ahead:
        ahead.begin("a", lambda: ran.append("early"))
        assert ran == [] and ahead.take("a", lambda: "now") == "now"


def test_a_job_that_reads_the_others_waits_for_their_first_result_and_not_for_their_end():
    """COIL's Conclusion waited two minutes for the other sections to be judged and mended,
    though it reads what each says from its first writing on."""
    read = threading.Event()

    def writer(name):
        def job(give):
            give(f"{name}, first writing")
            assert read.wait(5), "the reader waited for the end of a writing"
            return f"{name}, mended"

        return job

    firsts = Firsts(["a", "b"])

    def reader():
        got = firsts.all()
        read.set()
        return got

    jobs = [firsts.giving(k, writer(k), str) for k in ("a", "b")]
    a, b, got = side_by_side(CTX, [*jobs, reader])
    assert (a, b) == ("a, mended", "b, mended")
    assert got == ["a, first writing", "b, first writing"]


def test_a_job_that_ends_without_a_first_result_gives_what_it_ended_with_and_a_failure_is_told():
    ctx = SimpleNamespace(settings=SimpleNamespace(parallel_calls=1))
    firsts = Firsts(["a"])
    # one by one, as a run without parallel calls does: the reader comes after what it reads
    assert side_by_side(ctx, [firsts.giving("a", lambda give: 3, lambda n: n + 1), firsts.all]) == [
        3,
        [4],
    ]
    failed = Firsts(["a"])

    def fails(give):
        raise ValueError("the writing stopped")

    with pytest.raises(ValueError, match="the writing stopped"):
        failed.giving("a", fails, str)()
    with pytest.raises(ValueError, match="the writing stopped"):
        failed.all()
