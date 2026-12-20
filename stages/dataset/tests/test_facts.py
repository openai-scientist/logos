"""What the core computes from content that never changes is computed once per hash
(``FACTS``): layer 1 read again, the rows' hash, the checks that read no outcome; a record that
holds other bytes under the same name is still refused, and the record keeps each object it
parsed."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from logos_data.objects import Finding
from logos_data.record import MemoryRecord
from logos_dataset import layers, seal, suite
from logos_dataset.cleaning import Cleaning
from logos_dataset.facts import FACTS
from logos_dataset.layers import ingest
from logos_dataset.rebuild import RebuildError, tier1
from logos_dataset.study import check


def _csv(tmp_path, seed: int = 0, n: int = 300):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {"t": np.arange(n), "x": rng.normal(size=n), "y": rng.choice(["a", "b"], n)}
    )
    path = tmp_path / f"t{seed}.csv"
    frame.to_csv(path, index=False)
    return path


def _counting(monkeypatch, owner, name: str) -> list[int]:
    calls: list[int] = []
    real = getattr(owner, name)
    monkeypatch.setattr(owner, name, lambda *a, **k: calls.append(1) or real(*a, **k))
    return calls


@pytest.fixture(autouse=True)
def _fresh():
    FACTS.clear()
    yield
    FACTS.clear()


def test_a_cleaning_made_again_reads_and_hashes_its_table_once(tmp_path, monkeypatch):
    record = MemoryRecord()
    version = ingest(_csv(tmp_path), record).version
    reads = _counting(monkeypatch, layers, "read_text")
    rows = _counting(monkeypatch, seal, "rows_sha256")
    for _ in range(5):
        work = Cleaning(record, version)
        assert len(work.frame) == 300
    assert (len(reads), len(rows)) == (0, 1)  # read when ingested, its rows hashed once


def test_the_checks_without_the_outcome_run_once_per_table_and_params(tmp_path, monkeypatch):
    runs = _counting(monkeypatch, suite, "_table_checks")
    path = _csv(tmp_path)
    first = check(path, MemoryRecord(), outcome="y")
    again = check(path, MemoryRecord(), outcome="y", seal_text="random:0.2")
    assert len(runs) == 1
    library = [f.id for f in first.findings if f.check not in suite.OUTCOME_CHECKS]
    assert library == [f.id for f in again.findings if f.check not in suite.OUTCOME_CHECKS]
    other = _csv(tmp_path, seed=1)
    check(other, MemoryRecord(), outcome="y")
    assert len(runs) == 2  # another table


def test_other_bytes_under_the_recorded_name_are_still_refused(tmp_path):
    record = MemoryRecord()
    version = ingest(_csv(tmp_path), record).version
    tier1(record, version)  # read and kept
    record.raws[version.raw_sha256] = _csv(tmp_path, seed=2).read_bytes()
    with pytest.raises(RebuildError):
        tier1(record, version)


def test_the_record_parses_each_line_once_and_a_copy_reads_the_same(tmp_path, monkeypatch):
    record = MemoryRecord()
    check(_csv(tmp_path), record, outcome="y")
    parsed = _counting(monkeypatch, Finding, "model_validate")
    first = list(record.items(Finding))
    assert list(record.items(Finding)) == first and parsed == []
    copy = MemoryRecord()
    copy.lines = list(record.lines)
    assert list(copy.items(Finding)) == first
    assert record.count(Finding) == copy.count(Finding) == len(first)


class _Store:
    def __init__(self, broken: bool = False) -> None:
        self.kept: dict = {}
        self.broken = broken

    def load(self, kind, key):
        if self.broken:
            raise RuntimeError("store down")
        return self.kept.get((kind, key))

    def save(self, kind, key, value):
        if self.broken:
            raise RuntimeError("store down")
        self.kept[(kind, key)] = value


def test_a_durable_fact_is_read_back_from_the_store_instead_of_computed():
    from logos_dataset.facts import Facts

    store = _Store()
    first = Facts()
    first.use(store, ["table_checks"])
    assert first.of("table_checks", "k", lambda: [1, 2]) == [1, 2]
    assert store.kept[("table_checks", "k")] == [1, 2]

    # another process: nothing in memory, the store answers
    second = Facts()
    second.use(store, ["table_checks"])
    assert second.of("table_checks", "k", lambda: pytest.fail("computed again")) == [1, 2]
    assert second.loaded == {"table_checks": 1} and second.computed == {}

    # a kind not made durable never touches the store
    second.of("readable", "k", lambda: "x")
    assert ("readable", "k") not in store.kept


def test_a_store_that_fails_only_costs_a_computation():
    from logos_dataset.facts import Facts

    facts = Facts()
    facts.use(_Store(broken=True), ["table_checks"])
    assert facts.of("table_checks", "k", lambda: "made") == "made"
    assert facts.computed == {"table_checks": 1}
