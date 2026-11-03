"""The arguments of a release name the missing codes of each column."""

import pytest
from logos_engine import StepError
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


def _platform_stored(ctx, ws, tmp_path, *, sent_file: bool):
    """A run whose dataset the Platform stores; with ``sent_file`` it also holds a file that is not
    the snapshot's primary source."""
    ctx.params["dataset"]["storage"] = "platform"
    if sent_file:
        other = world.platform_file(tmp_path, world.make_frame().head(5))
        assert other.ref.sha256 != ctx.params["dataset"]["sha256"]
        ctx.inputs.append(other)
    return releases.relations_args(ws, PROGRAM)


def test_a_platform_file_with_another_hash_errors_at_once_and_posts_no_job(tmp_path):
    ctx, ws = world.world(tmp_path)
    args = _platform_stored(ctx, ws, tmp_path, sent_file=True)
    with pytest.raises(StepError) as raised:
        releases.ask(ctx, ws, [args])
    assert raised.value.code == "DATASET_CHANGED"
    assert "runner" not in str(raised.value).lower()
    assert "Register" in str(raised.value)
    assert ctx.sent == []


def test_a_platform_dataset_without_a_file_errors_at_once_and_posts_no_job(tmp_path):
    ctx, ws = world.world(tmp_path)
    args = _platform_stored(ctx, ws, tmp_path, sent_file=False)
    with pytest.raises(StepError) as raised:
        releases.ask(ctx, ws, [args])
    assert raised.value.code == "DATASET_CHANGED"
    assert ctx.sent == []


def test_a_platform_dataset_with_the_right_file_is_answered_in_the_engine(tmp_path):
    ctx, ws = world.world(tmp_path, platform_frame=world.make_frame())
    ctx.params["dataset"]["storage"] = "platform"
    args = releases.relations_args(ws, PROGRAM)
    _, answers = releases.ask(ctx, ws, [args])
    assert len(answers) == 1 and "error" not in answers[0]
    assert ctx.sent == []


def test_a_local_dataset_still_posts_a_job(tmp_path):
    ctx, ws = world.world(tmp_path)
    ctx.params["dataset"]["storage"] = "local"
    args = releases.relations_args(ws, PROGRAM)
    releases.ask(ctx, ws, [args])
    assert len(ctx.sent) == 1


def test_a_local_dataset_with_a_validation_file_of_the_platform_still_posts_a_job(tmp_path):
    ctx, ws = world.world(tmp_path)
    ctx.params["dataset"]["storage"] = "local"
    ctx.inputs.append(world.platform_file(tmp_path, world.make_frame().head(5)))
    args = releases.relations_args(ws, PROGRAM)
    releases.ask(ctx, ws, [args])
    assert len(ctx.sent) == 1


def test_a_run_that_names_no_storage_and_holds_another_file_errors_at_once(tmp_path):
    ctx, ws = world.world(tmp_path)
    ctx.params["dataset"].pop("storage", None)
    ctx.inputs.append(world.platform_file(tmp_path, world.make_frame().head(5)))
    args = releases.relations_args(ws, PROGRAM)
    with pytest.raises(StepError) as raised:
        releases.ask(ctx, ws, [args])
    assert raised.value.code == "DATASET_CHANGED"
    assert ctx.sent == []


def test_release_missing_returns_the_reason_of_a_changed_platform_file_without_a_job(tmp_path):
    ctx, ws = world.world(tmp_path)
    args = _platform_stored(ctx, ws, tmp_path, sent_file=True)
    reason = releases.release_missing(ctx, ws, [args])
    assert reason is not None and "Register" in reason
    assert ctx.sent == [] and ws.get("releases") in (None, [])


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
