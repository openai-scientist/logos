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


def test_a_numeric_exposure_asks_for_its_fit_on_covariates_that_are_no_outcome(fresh):
    _, ws = fresh
    program = {
        "outcome": ["ConvertedCompYearly"],
        "exposure": ["WorkExp"],
        "covariates": ["OrgSize", "Age", "JobSat"],  # JobSat is the outcome of H1
    }
    args = releases.relations_args(ws, program)
    assert args["exposure_fit"] == {"exposure": "WorkExp", "covariates": ["OrgSize", "Age"]}
    assert set(args["exposure_fit"]["covariates"]) <= set(args["related"])
    assert "JobSat" not in args["related"] and "ConvertedCompYearly" not in args["related"]


def test_no_fit_is_asked_for_a_categorical_exposure_or_a_program_without_covariates(fresh):
    _, ws = fresh
    assert "exposure_fit" not in releases.relations_args(ws, PROGRAM)  # RemoteWork is a string
    bare = {"outcome": ["JobSat"], "exposure": ["WorkExp"], "covariates": []}
    assert "exposure_fit" not in releases.relations_args(ws, bare)


def test_the_host_states_the_exposure_r2_of_a_release(fresh):
    ctx, ws = fresh
    program = {"outcome": ["JobSat"], "exposure": ["WorkExp"], "covariates": ["OrgSize"]}
    args = releases.relations_args(ws, program)
    assert releases.release_missing(ctx, ws, [args]) is None
    answer = releases.answer_of(ws, releases.find_release(ws, args)["id"])
    fit = answer["exposure_r2"]
    assert fit["exposure"] == "WorkExp" and 0 <= fit["r2"] < 0.05  # the table ties them loosely
