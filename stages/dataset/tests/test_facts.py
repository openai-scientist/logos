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
