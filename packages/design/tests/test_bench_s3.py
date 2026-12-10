"""The S3 benchmark as a test: the targets of the ED specification (section 17) hold."""

from __future__ import annotations

import pytest

pytest.importorskip("sklearn")

from tests.bench_s3 import run_all  # noqa: E402


def test_the_s3_targets_hold():
    found = run_all()
    print(found.text())
    assert found.caught / len(found.seeded) >= 0.9
    assert found.integrity_missed == []
    assert found.false_alarms / len(found.clean) <= 0.1
    assert found.types_through == len(found.clean) == 8
