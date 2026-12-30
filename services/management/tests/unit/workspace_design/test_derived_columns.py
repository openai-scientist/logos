"""A column the data stage derived from another (``{column}__{what}``) is no more known before
the outcome, nor more allowed, than the column it was made from."""

from management.workspace.design import service


async def test_what_a_step_made_from_a_column_that_says_the_outcome_says_it_too(monkeypatch):
    late = {"workspace_id": "ws", "columns": [{"name": "stay", "forbidden": True}, {"name": "age"}]}

    async def locked(*_):
        return plans

    monkeypatch.setattr(service, "_locked", locked)
    flag = {"kind": "flag_value", "columns": ["stay"], "params": {"flag": "long"}}
    code = {"kind": "code", "columns": ["band"], "params": {}}
    names = ["y", "stay", "long", "long__other", "band", "age"]
    plans = [("D", {"data": late})]
    found = await service.tells_outcome(None, None, "ws", names, ["y"], [flag, code])
    assert found == set(names) - {"age"}
    # code never sees a declared outcome: what it made says nothing of it
    plans = []
    assert await service.tells_outcome(None, None, "ws", names, ["y"], [flag, code]) == {"y"}
