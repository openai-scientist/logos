"""The arguments of a release name the missing codes of each column."""

from logos_engine.harness import Actor

from logos_experiment_design import plan, releases
from tests.support import world

PROGRAM = {"outcome": ["JobSat"], "exposure": ["RemoteWork"], "covariates": ["WorkExp"]}


def test_each_column_carries_the_missing_codes_of_its_dictionary_row(fresh):
    _, ws = fresh
    rows = [
        {**row, "missing_values": ["-99", "NA"]} if row["column"] == "JobSat" else row
        for row in ws.get("variables")
    ]
    ws.put("variables", rows, Actor.code)
    columns = {c["name"]: c for c in releases.relations_args(ws, PROGRAM)["columns"]}
    assert columns["JobSat"]["missing"] == ["-99", "NA"]
    assert columns["RemoteWork"]["missing"] == []
    assert columns["WorkExp"]["missing"] == []


def test_a_platform_file_is_answered_in_the_engine_like_a_runner_job(tmp_path):
    frame = world.make_frame()
    (tmp_path / "held").mkdir()
    (tmp_path / "remote").mkdir()
    ctx, ws = world.world(tmp_path / "held", platform_frame=frame)
    other, other_ws = world.world(tmp_path / "remote", frame=frame)
    assert releases.release_missing(ctx, ws, [releases.relations_args(ws, PROGRAM)]) is None
    # the held file has its own sha256, so its split differs from the remote world's: ask the
    # remote host the very question the held file answered
    args = releases.relations_args(ws, PROGRAM)
    assert releases.release_missing(other, other_ws, [args]) is None
    assert ctx.sent == [] and len(other.sent) == 1
    (held,), (sent,) = ws.get("releases"), other_ws.get("releases")
    assert held["answer_sha256"] == sent["answer_sha256"]


def test_a_release_logs_the_arguments_it_asked_with(fresh):
    ctx, ws = fresh
    args = releases.relations_args(ws, PROGRAM)
    assert releases.release_missing(ctx, ws, [args]) is None
    (entry,) = ws.get("releases")
    assert entry["args"] == args
    assert releases.sha256_of(entry["args"]) == entry["args_sha256"]
    assert "args" in plan.RELEASE_KEYS


def test_a_platform_answer_that_holds_a_cell_is_withheld_and_not_released(tmp_path, monkeypatch):
    from logos_tables import ops

    token = "Zq7-cell-token-4417"
    frame = world.make_frame()
    ctx, ws = world.world(tmp_path, platform_frame=frame)
    args = releases.relations_args(ws, PROGRAM)
    leaking = {"rows": 10, "first": token}
    monkeypatch.setitem(ops.OPS, releases.RELATIONS, lambda _frame, _args: leaking)
    # positive control: the token is in the raw answer the op writes
    assert token in str(ops.OPS[releases.RELATIONS](frame, args))
    reason = releases.release_missing(ctx, ws, [args])
    assert reason is not None and "withheld" in reason
    assert token not in reason
    assert ws.get("releases") in (None, [])
