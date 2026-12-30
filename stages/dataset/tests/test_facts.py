"""What the core computes from content that never changes is computed once per hash
(``FACTS``): layer 1 read again, the rows' hash, the checks that read no outcome; a record that
holds other bytes under the same name is still refused, and the record keeps each object it
parsed."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from logos_data.record import MemoryRecord
from logos_dataset.facts import FACTS
from logos_dataset.layers import ingest
from logos_dataset.rebuild import RebuildError, tier1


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




def _csv(tmp_path, seed: int = 0, n: int = 300):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {"t": np.arange(n), "x": rng.normal(size=n), "y": rng.choice(["a", "b"], n)}
    )
    path = tmp_path / f"t{seed}.csv"
    frame.to_csv(path, index=False)
    return path


@pytest.fixture(autouse=True)
def _fresh():
    FACTS.clear()
    yield
    FACTS.clear()


def test_other_bytes_under_the_recorded_name_are_still_refused(tmp_path):
    record = MemoryRecord()
    version = ingest(_csv(tmp_path), record).version
    tier1(record, version)  # read and kept
    record.raws[version.raw_sha256] = _csv(tmp_path, seed=2).read_bytes()
    with pytest.raises(RebuildError):
        tier1(record, version)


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
