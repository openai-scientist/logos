"""Layer 2 on any parent table, built again in a new process to the same hash; a version named
by its parent's output, recipe, checks and environment; and the seal made optional: with no seal
a read of the outcome still leaves a Look."""

import pandas as pd
import pytest

from logos_data.objects import Look
from logos_data.params import SUITE_VERSION
from logos_data.record import MemoryRecord
from logos_dataset.intake import build_intake
from logos_dataset.layers import environment
from logos_dataset.rebuild import (
    build_from_table,
    identity_sha256,
    rebuild_table_elsewhere,
    recipe_sha256,
    table_bytes,
)
from logos_dataset.seal import UNSEALED, NotSealed, SealGate, rows_digest
from logos_dataset.study import check
from tests.test_intake import CSV

RECIPE = [
    {
        "kind": "to_missing",
        "step_class": "value",
        "columns": ["score"],
        "params": {"values": [20], "reason": "not_applicable"},
    }
]
MORE = [{"kind": "clip", "step_class": "value", "columns": ["score"], "params": {"upper": 14}}]


@pytest.mark.as_in_production
def test_a_recipe_on_any_parent_is_built_again_in_a_new_process_to_the_same_hash():
    intake = build_intake(CSV, "scores.csv")
    child, made = build_from_table(intake.table_bytes(), RECIPE, None)
    assert made["parent_sha256"] == intake.output_sha256
    assert made["output_sha256"] != intake.output_sha256
    assert child["score"].isna().sum() == intake.frame["score"].isna().sum() + 1
    elsewhere = rebuild_table_elsewhere(intake.table_bytes(), RECIPE, None)
    assert elsewhere == made
    # a child of the child: layer 2 stands on a published table, not only on the Intake
    grandchild, again = build_from_table(table_bytes(child), MORE, None)
    assert again["parent_sha256"] == made["output_sha256"]
    assert rebuild_table_elsewhere(table_bytes(child), MORE, None) == again
    assert grandchild["score"].max() == 14


def test_a_version_is_named_by_its_parent_recipe_checks_and_environment():
    env = environment()
    base = identity_sha256("a" * 64, recipe_sha256(RECIPE), SUITE_VERSION, env)
    assert base == identity_sha256("a" * 64, recipe_sha256(RECIPE), SUITE_VERSION, dict(env))
    assert base != identity_sha256("b" * 64, recipe_sha256(RECIPE), SUITE_VERSION, env)
    assert base != identity_sha256("a" * 64, recipe_sha256(MORE), SUITE_VERSION, env)
    assert base != identity_sha256("a" * 64, recipe_sha256(RECIPE), "0.0", env)
    assert base != identity_sha256(
        "a" * 64, recipe_sha256(RECIPE), SUITE_VERSION, {**env, "x": "1"}
    )


def test_with_no_seal_the_gate_refuses_unless_the_workspace_goes_without_one():
    frame = pd.DataFrame({"x": [1, 2, 3], "y": ["a", "b", "a"]})
    record = MemoryRecord()
    with pytest.raises(NotSealed):
        SealGate(frame, None, record).exploration("outcome_profile", ["y"])
    rows = SealGate(frame, None, record, allow_unsealed=True).exploration("outcome_profile", ["y"])
    assert len(rows) == 3
    (look,) = record.items(Look)
    assert look.seal == UNSEALED and look.rows_read == 3  # type: ignore[attr-defined]
    assert look.rows_digest == rows_digest(range(3))  # type: ignore[attr-defined]


def test_checks_without_a_seal_read_the_outcome_with_a_look_for_every_read(tmp_path):
    rows = ["age,city,y"] + [
        f"{20 + i % 30},{'hue' if i % 3 else 'hanoi'},{i % 2}" for i in range(120)
    ]
    path = tmp_path / "t.csv"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    sealed_off = check(path, MemoryRecord(), outcome="y")
    assert sealed_off.looks == 0
    record = MemoryRecord()
    checked = check(path, record, outcome="y", allow_unsealed=True)
    assert checked.seal is None and checked.looks > 0
    looks = list(record.items(Look))
    assert {look.seal for look in looks} == {UNSEALED}  # type: ignore[attr-defined]
    read = {f.check for f in checked.findings if f.reads_outcome and f.kind != "skipped"}
    assert read and read <= {look.check for look in looks}  # type: ignore[attr-defined]
