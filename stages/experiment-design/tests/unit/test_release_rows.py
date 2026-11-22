"""A release never reads a confirmation row, so no number an agent can learn before the lock
holds the confirmatory result. Without a split a release carries no population at all."""

import pytest
from logos_engine.harness.loop import _builtins, _ReadArgs
from logos_tables.relations import relations
from logos_tables.split import CONFIRMATION, RESERVE, split_labels

from logos_experiment_design import releases
from logos_experiment_design.engine import harness_spec
from tests.support import world
from tests.support.world import call

FRACTIONS = {"confirmation": 0.8, "reserve": 0.2}


def population(level, variable="Country"):
    """A filter on a plain covariate; ``RemoteWork`` and ``AISelect`` are exposures of the plan."""
    return [{"variable": variable, "levels": [level], "min": None, "max": None}]


def narrow(ctx, ws, rows):
    """H3 read on the rows of the one filter ``rows``, as the agent sets its population."""
    (row,) = rows
    reason = "the question names only the developers of this group"
    send = {"column": row["variable"], "levels": row["levels"], "reason": reason}
    result = call(ctx, ws, "set_population", hypothesis_id="H3", **send)
    assert "error" not in result, result


def mean_of(ws, release):
    answer = ws.get("release_answers")[release["id"]]
    return answer["columns"]["JobSat"]["mean"]


def planted_frame():
    """The synthetic table with a large effect of the country on satisfaction on the confirmation
    rows only."""
    frame = world.make_frame()
    labels = split_labels(len(frame), world.FILE_SHA, FRACTIONS)
    bump = (labels == CONFIRMATION) & (frame["Country"] == "US")
    frame.loc[bump, "JobSat"] += 5
    return frame, labels


def revised(ctx, ws, level):
    """H3 with a population on a covariate, diagnosed; the release it logged."""
    assert "error" not in call(ctx, ws, "show_levels", variables=["Country"])
    narrow(ctx, ws, population(level))
    result = call(ctx, ws, "run_diagnosis", hypothesis_ids=["H3"])
    assert "error" not in result, result
    return next(
        r
        for r in reversed(ws.get("releases"))
        if r["population"] == population(level) and "JobSat" in r["columns"]
    )


def test_two_populations_of_one_outcome_do_not_difference_out_the_confirmation_effect(tmp_path):
    frame, labels = planted_frame()
    ctx, ws = world.world(tmp_path, frame=frame)
    world.fill(ctx, ws, until="design_diagnosis")
    remote, in_person = revised(ctx, ws, "US"), revised(ctx, ws, "IN")
    assert remote["args"]["rows"]["parts"] == ["reserve"]
    difference = mean_of(ws, remote) - mean_of(ws, in_person)
    kept = frame[labels != CONFIRMATION]
    reserve_gap = (
        kept.loc[kept["Country"] == "US", "JobSat"].mean()
        - kept.loc[kept["Country"] == "IN", "JobSat"].mean()
    )
    assert difference == pytest.approx(reserve_gap, abs=0.03)
    assert abs(difference) < 2  # the planted effect on the confirmation rows is 5 points
    # positive control: the same release over every row shows the planted effect
    wide = [
        relations(frame, {k: v for k, v in r["args"].items() if k != "rows"})
        for r in (remote, in_person)
    ]
    leaked = wide[0]["columns"]["JobSat"]["mean"] - wide[1]["columns"]["JobSat"]["mean"]
    assert leaked > 3


def test_without_a_split_no_release_holds_an_outcome_over_a_population(tmp_path):
    ctx, ws = world.world(tmp_path, split_kind="none")
    world.fill(ctx, ws, until="design_diagnosis")
    assert "error" not in call(ctx, ws, "show_levels", variables=["Country"])
    assert "error" not in call(ctx, ws, "run_diagnosis")
    narrow(ctx, ws, population("US"))
    assert "error" not in call(ctx, ws, "run_diagnosis", hypothesis_ids=["H3"])
    logged = ws.get("releases")
    assert any("JobSat" in r["columns"] for r in logged)  # positive control
    assert not [r for r in logged if r["population"]]
    assert not [r for r in logged if r["args"]["population"]]


@pytest.mark.parametrize("split_kind", ["two_way", "none"])
def test_a_filter_on_an_exposure_cuts_the_twin_and_is_never_sent(tmp_path, split_kind):
    """H3 filtered by RemoteWork, the exposure of H1, would release JobSat within a level of an
    exposure: the outcome by exposure group, which the data host refuses before unseal. The filter
    is not sent, so the diagnosis runs; the program cuts the stand-in rows with it, and the rows
    the analysis keeps are fewer than without it."""
    ctx, ws = world.world(tmp_path, split_kind=split_kind)
    world.fill(ctx, ws, until="design_diagnosis")
    assert "error" not in call(ctx, ws, "run_diagnosis", hypothesis_ids=["H3"])
    whole = ws.get("diagnosis")["H3"]["power"]["n"]
    filtered = population("Remote", "RemoteWork")
    narrow(ctx, ws, filtered)
    result = call(ctx, ws, "run_diagnosis", hypothesis_ids=["H3"])
    assert "error" not in result, result
    entry = ws.get("diagnosis")["H3"]
    assert 0 < entry["power"]["n"] < whole
    assert "a filter on the exposure was not sent" in entry["twin"]["relations"]
    for logged in ws.get("releases"):
        sent = [*logged["args"].get("population", []), *logged["args"].get("complete_within", [])]
        assert "RemoteWork" not in [f["variable"] for f in sent]
    # positive control: the same release with the filter is refused by the data host
    key = "population" if split_kind != "none" else "complete_within"
    args = {**releases.relations_args(ws, ws.get("programs")["H3"]), key: filtered}
    _, (answer,) = releases.ask(ctx, ws, [args])
    assert "outcome_before_unseal" in answer["error"]


def test_the_answers_of_the_releases_are_hidden_from_the_agent(tmp_path):
    ctx, ws = world.world(tmp_path)
    call(ctx, ws, "show_levels", variables=["RemoteWork"])
    assert ws.get("release_answers")  # code reads them
    spec = harness_spec()
    read = next(t for t in _builtins(spec, ws, []) if t.name == "read_object")
    hidden = read.run(ctx, _ReadArgs(name="release_answers"))
    assert "value" not in hidden and "release_answers" not in hidden["objects"]
    assert "limits" in hidden["objects"]
    assert read.run(ctx, _ReadArgs(name="limits"))["value"]  # a normal object still reads
    log = read.run(ctx, _ReadArgs(name="releases"))
    assert "args_sha256" in log["value"] and "answer_sha256" in log["value"]
    shown = call(ctx, ws, "show_levels", variables=["RemoteWork"])
    assert shown["variables"]["RemoteWork"]["levels"]


def test_a_split_by_unit_reaches_the_release_and_the_release_reads_the_units_whole(tmp_path):
    snapshot = world.snapshot_dict()
    snapshot["split"] = {**snapshot["split"], "method": "by_unit", "unit_column": "Country"}
    ctx, ws = world.world(tmp_path, snapshot=snapshot)
    assert (ws.get("split")["method"], ws.get("split")["unit_column"]) == ("by_unit", "Country")
    assert releases.rows_arg(ws)["unit_column"] == "Country"
    frame = world.make_frame()
    labels = split_labels(len(frame), world.FILE_SHA, FRACTIONS, frame["Country"])
    result = call(ctx, ws, "show_levels", variables=["RemoteWork"])
    shown = result["variables"]["RemoteWork"]["levels"]
    assert sum(level["count"] for level in shown) == int((labels == RESERVE).sum())
    # positive control: the draw by row keeps a different set of rows
    by_row = split_labels(len(frame), world.FILE_SHA, FRACTIONS)
    assert int((by_row == RESERVE).sum()) != int((labels == RESERVE).sum())
