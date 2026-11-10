"""The shared prelude state is the state a prelude gives, and no test can change it for another."""

import json

from logos_engine.harness import Actor
from logos_tables import ops

from logos_dataset import derived
from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.workspace import limits_of
from tests.support import as_researcher, mapped, prepared


def _objects(ws) -> dict:
    return {name: to_jsonable(ws.get(name)) for name in ws.names()}


def test_a_shared_state_equals_the_state_of_a_prelude_that_ran(tmp_path):
    shared_ctx, shared_ws = prepared(tmp_path)
    ran_ctx, ran_ws = prepared(tmp_path, fresh=True)
    assert _objects(shared_ws) == _objects(ran_ws) and _objects(ran_ws)
    assert shared_ctx.files == ran_ctx.files
    assert shared_ctx.params == ran_ctx.params
    assert shared_ctx.settings == ran_ctx.settings


def test_a_change_to_one_copy_reaches_neither_the_next_copy_nor_its_run(tmp_path):
    first_ctx, first_ws = prepared(tmp_path)
    pristine = json.dumps(_objects(first_ws), sort_keys=True)
    first_ws.get("data_card")["gaps"].append("written by one test")
    first_ws.put("intent", {"changed": True}, Actor.code)
    first_ctx.params["dataset"]["name"] = "changed"
    first_ctx.files["tables.primary.parquet"] = b"changed"
    second_ctx, second_ws = prepared(tmp_path)
    assert json.dumps(_objects(second_ws), sort_keys=True) == pristine
    assert second_ctx.params["dataset"]["name"] == "Survey 2025"
    assert second_ctx.files["tables.primary.parquet"] != b"changed"
    assert second_ctx.run_id != first_ctx.run_id
    assert second_ws.ctx is second_ctx


def test_each_copy_holds_the_files_of_its_own_test(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    one, _ = prepared(tmp_path / "a")
    two, _ = prepared(tmp_path / "b")
    assert {i.path.parent for i in one.inputs} == {tmp_path / "a"}
    assert {i.path.parent for i in two.inputs} == {tmp_path / "b"}
    assert all(i.path.exists() for i in [*one.inputs, *two.inputs])


def test_a_replaced_operation_reaches_the_prelude_after_the_state_was_shared(tmp_path, monkeypatch):
    _, shared = prepared(tmp_path, validation=False)
    assert not any("withheld" in gap for gap in shared.get("data_card")["gaps"])
    monkeypatch.setitem(ops.OPS, "text_variants", lambda _frame, _args: {"first": "Zq7-token"})
    _, patched = prepared(tmp_path, validation=False)
    assert any("withheld" in gap for gap in patched.get("data_card")["gaps"])


def test_a_shared_map_equals_a_map_that_ran(tmp_path):
    mapped(*prepared(tmp_path))
    shared_ctx, shared_ws = prepared(tmp_path)
    mapped(shared_ctx, shared_ws)
    ran_ctx, ran_ws = prepared(tmp_path)
    mapped(ran_ctx, ran_ws, fresh=True)
    assert _objects(shared_ws) == _objects(ran_ws) and shared_ws.get("question_map")
    assert shared_ctx.files == ran_ctx.files
    assert shared_ws.put_mark() == ran_ws.put_mark()


def test_a_change_to_one_shared_map_does_not_reach_the_next(tmp_path):
    first_ctx, first_ws = prepared(tmp_path)
    mapped(first_ctx, first_ws)
    pristine = json.dumps(_objects(first_ws), sort_keys=True)
    second_ctx, second_ws = prepared(tmp_path)
    mapped(second_ctx, second_ws)
    second_ws.get("question_map")[0]["note"] = "written by one test"
    third_ctx, third_ws = prepared(tmp_path)
    mapped(third_ctx, third_ws)
    assert json.dumps(_objects(third_ws), sort_keys=True) == pristine


def test_a_shared_map_follows_who_answered_and_the_state_it_starts_from(tmp_path):
    plain_ctx, plain_ws = prepared(tmp_path)
    mapped(plain_ctx, plain_ws)
    answered_ctx, answered_ws = prepared(tmp_path)
    with as_researcher():
        mapped(answered_ctx, answered_ws)
    assert {r["coverage_by"] for r in plain_ws.get("question_map")} == {"agent"}
    assert {r["coverage_by"] for r in answered_ws.get("question_map")} == {"researcher"}
    changed_ctx, changed_ws = prepared(tmp_path, settings={"min_cell": 7})
    mapped(changed_ctx, changed_ws)
    assert limits_of(changed_ws).min_cell == 7 != limits_of(plain_ws).min_cell


def test_a_replaced_step_reaches_a_map_after_the_state_was_shared(tmp_path, monkeypatch):
    mapped(*prepared(tmp_path))
    seen = []
    real = derived.refresh_split
    monkeypatch.setattr(derived, "refresh_split", lambda *a: seen.append(1) or real(*a))
    mapped(*prepared(tmp_path))
    assert seen
