import json
from pathlib import Path

import numpy as np
import pytest
from logos_contract import AnalysisPlan, DatasetSnapshot, Lock
from logos_tables.split import mask_digest

from logos_execution.data.lockcheck import problems
from logos_execution.data.tables import primary_source

FIXTURES = Path(__file__).parents[4] / "eval" / "fixtures" / "so2025"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


@pytest.fixture
def held() -> tuple[AnalysisPlan, Lock, DatasetSnapshot, str, np.ndarray]:
    plan = AnalysisPlan.model_validate(_load("analysis_plan"))
    snapshot = DatasetSnapshot.model_validate(_load("dataset_snapshot"))
    labels = np.array([0, 1, 2, 1, 1], dtype=np.int8)
    # the file and the split are not in the repository: the lock is made to agree with them
    lock = Lock.model_validate(_load("lock")).model_copy(
        update={"split_digest": mask_digest(labels)}
    )
    return plan, lock, snapshot, primary_source(snapshot)["sha256"], labels


def test_the_committed_plan_lock_and_snapshot_are_green(held):
    plan, lock, snapshot, sha, labels = held
    assert problems(plan, lock, snapshot, sha, labels) == []


def test_a_changed_plan_text_gives_one_problem_naming_the_spec_hash(held):
    plan, lock, snapshot, sha, labels = held
    changed = [{**plan.hypotheses[0], "statement": "another claim"}, *plan.hypotheses[1:]]
    found = problems(plan.model_copy(update={"hypotheses": changed}), lock, snapshot, sha, labels)
    assert len(found) == 1
    assert "spec hash" in found[0]
    assert lock.spec_hash in found[0]


def test_a_changed_snapshot_gives_one_problem_naming_the_pinned_hash(held):
    plan, lock, snapshot, sha, labels = held
    changed = snapshot.model_copy(update={"data_checks": [{"check": "changed"}]})
    found = problems(plan, lock, changed, sha, labels)
    assert len(found) == 1
    assert plan.pinned[snapshot.id] in found[0]


def test_a_changed_snapshot_version_gives_one_problem(held):
    plan, lock, snapshot, sha, labels = held
    found = problems(plan, lock.model_copy(update={"snapshot_version": 2}), snapshot, sha, labels)
    assert len(found) == 1
    assert "snapshot version 2" in found[0]
    assert "version 1" in found[0]


def test_a_changed_golden_hash_gives_one_problem(held):
    plan, lock, snapshot, sha, labels = held
    changed = lock.model_copy(update={"golden_outputs_hash": "f" * 64})
    found = problems(plan, changed, snapshot, sha, labels)
    assert len(found) == 1
    assert "golden" in found[0]


def test_a_changed_program_hash_gives_one_problem(held):
    plan, lock, snapshot, sha, labels = held
    found = problems(
        plan, lock.model_copy(update={"program_hash": "e" * 64}), snapshot, sha, labels
    )
    assert len(found) == 1
    assert "programs" in found[0]


def test_a_changed_pin_of_the_lock_gives_one_problem(held):
    plan, lock, snapshot, sha, labels = held
    changed = lock.model_copy(update={"pinned": {plan.id: "d" * 64}})
    found = problems(plan, changed, snapshot, sha, labels)
    assert len(found) == 1
    assert "pins the plan" in found[0]


def test_another_file_gives_one_problem_naming_both_digests(held):
    plan, lock, snapshot, sha, labels = held
    found = problems(plan, lock, snapshot, "9" * 64, labels)
    assert len(found) == 1
    assert "9" * 64 in found[0]
    assert sha in found[0]


def test_another_split_gives_one_problem_naming_both_digests(held):
    plan, lock, snapshot, sha, labels = held
    other = labels[::-1].copy()
    found = problems(plan, lock, snapshot, sha, other)
    assert len(found) == 1
    assert mask_digest(other) in found[0]
    assert lock.split_digest in found[0]
