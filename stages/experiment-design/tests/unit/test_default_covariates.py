"""Code builds the default adjustment set of each hypothesis before the agent starts: the columns
measured before the exposure that are related to it. The relation with the outcome never picks a
column, a change needs the researcher's typed reason, and a screen that cannot run leaves a
limitation instead of stopping the run.

The table of ``world.make_frame`` is the reference: remote work is drawn first, and experience,
company size, age, education and country are each drawn from it (so each is related to the
exposure of H1 and H2 by construction); the use of AI tools is drawn on its own, so it is related
to no other column."""

import copy
import json

import numpy as np
import pytest
from logos_contract import JobResult
from logos_engine.harness.journal import HarnessState, Journal
from scipy import stats

from logos_experiment_design import covariates, items
from logos_experiment_design.plan import assemble
from logos_experiment_design.report.render import render_sap
from logos_experiment_design.tools.lock import LOCK_PLAN, open_problems, plan_words
from logos_experiment_design.workspace import mapping, put
from tests.support import world
from tests.support.world import call, refused_with

OUTCOMES = {"JobSat", "ConvertedCompYearly"}
EXTRA = {"AfterCol", "ConcurrentCol", "RowId", "PayCopy", "GoodCol"}


def default_of(ws, hid):
    return next(h for h in ws.get("hypotheses") if h["id"] == hid)["covariates"]


# -- what code chooses -------------------------------------------------------------------------


def test_the_default_holds_each_measured_confounder_and_the_plan_adjusts_for_it(planned):
    _, ws = planned
    # the generator draws each of the five from the exposure of H1 and H2, and AISelect alone
    assert default_of(ws, "H1") == world.COVARIATES == default_of(ws, "H2")
    assert default_of(ws, "H3") == []
    programs = mapping(ws, "programs")
    assert programs["H1"]["covariates"] == programs["H2"]["covariates"] == world.COVARIATES
    assert programs["H3"].get("covariates", []) == []
    assert items.check_adjustment(ws).ok
    first = assemble(ws).hypotheses[0]
    assert first["program"]["covariates"] == world.COVARIATES
    assert covariates.default_of(ws, "H1") == world.COVARIATES


def test_the_default_replaces_what_the_agent_named_and_the_plan_says_it_was_ignored(tmp_path):
    body = world.set_dict()
    body["hypotheses"][1]["covariates"] = ["AISelect", "Age"]  # AISelect is related to nothing
    ctx, ws = world.world(tmp_path, hypothesis_set=body)
    assert default_of(ws, "H2") == world.COVARIATES
    assert covariates.record_of(ws, "H2")["ignored"] == ["AISelect"]
    texts = covariates.limitation_texts(ws, "H2")
    assert any("named AISelect as covariates" in t and "ignores" in t for t in texts)
    # a program that adjusts for the agent's own column is red
    world.fill(ctx, ws, until="programs")
    assert call(ctx, ws, "set_program", **world.PROGRAMS[0])["ok"]
    program = {**world.PROGRAMS[1], "covariates": [*world.COVARIATES, "AISelect"]}
    assert call(ctx, ws, "set_program", **program)["ok"]
    assert "must equal the default covariates" in items.check_adjustment(ws).reason


def test_a_column_related_only_to_the_outcome_does_not_enter_until_the_exposure_relates_it(
    tmp_path,
):
    frame = world.make_frame()
    # within each exposure group the top half of JobSat is "US": the column is strongly related to
    # the outcome and exactly independent of the exposure
    rank = frame.groupby("RemoteWork")["JobSat"].rank(pct=True, method="first")
    only_outcome = frame.assign(Country=np.where(rank > 0.5, "US", "DE"))
    high = only_outcome["JobSat"][only_outcome["Country"] == "US"]
    low = only_outcome["JobSat"][only_outcome["Country"] == "DE"]
    assert stats.ttest_ind(high, low).pvalue < 1e-12  # it tells the outcome
    for name in ("outcome", "both"):
        (tmp_path / name).mkdir()
    _, ws = world.world(tmp_path / "outcome", frame=only_outcome)
    assert "Country" not in default_of(ws, "H1")
    assert set(default_of(ws, "H1")) == set(world.COVARIATES) - {"Country"}
    # positive control: the same column, now also drawn from the exposure, enters
    remote = frame["RemoteWork"] == "Remote"
    both = frame.assign(Country=np.where((rank > 0.5) | remote, "US", "DE"))
    _, ws = world.world(tmp_path / "both", frame=both)
    assert "Country" in default_of(ws, "H1")


def test_the_data_host_is_never_asked_for_an_outcome(fresh):
    ctx, _ = fresh
    assert len(ctx.screened) == 1
    (job,) = ctx.screened
    names = {"exposure", "candidates", "min_cell", "max_levels", "filled_min", "rows"}
    for item in job.table.calls:
        assert item.op == "covariate_screen" and set(item.args) == names
        text = json.dumps(item.args)
        assert item.args["exposure"]["name"] in text  # the matcher finds a name that is there
        assert not any(outcome in text for outcome in OUTCOMES)
    assert {item.args["exposure"]["name"] for item in job.table.calls} == {"RemoteWork", "AISelect"}


def test_the_screen_reads_no_confirmation_row(fresh):
    (job,) = fresh[0].screened
    for item in job.table.calls:
        assert item.args["rows"]["parts"] == ["reserve"]


def test_with_no_split_the_screen_reads_every_row(tmp_path):
    ctx, ws = world.world(tmp_path, split_kind="none")
    (job,) = ctx.screened
    assert all(item.args.get("rows") is None for item in job.table.calls)
    assert default_of(ws, "H1") == world.COVARIATES


def test_a_column_another_hypothesis_uses_as_its_exposure_enters_when_related(tmp_path):
    frame = world.make_frame()
    remote = frame["RemoteWork"] == "Remote"
    drawn = np.random.default_rng(5).random(len(frame))
    related = frame.assign(AISelect=np.where(remote, np.where(drawn < 0.8, "Daily", "No"), "No"))
    _, ws = world.world(tmp_path, frame=related)
    assert "AISelect" in default_of(ws, "H1") and "AISelect" in default_of(ws, "H2")
    assert "AISelect" not in default_of(ws, "H3")  # H3's exposure is never its own covariate
    # RemoteWork is the exposure of H1 and H2, and it relates to the exposure of H3 now
    assert "RemoteWork" in default_of(ws, "H3")


def snapshot_with_extras():
    snapshot = world.snapshot_dict()
    row = {
        "type": "numeric",
        "measure": "scale",
        "meaning": "a column",
        "unit": None,
        "source_marks": {"meaning": "model"},
    }
    snapshot["dictionary"] += [
        {**row, "column": "AfterCol", "role": "covariate", "time_axis": "after"},
        {**row, "column": "ConcurrentCol", "role": "covariate", "time_axis": "concurrent"},
        {**row, "column": "RowId", "role": "key", "time_axis": "before"},
        {**row, "column": "PayCopy", "role": "covariate", "time_axis": "before"},
        {**row, "column": "GoodCol", "role": "covariate", "time_axis": "before"},
    ]
    snapshot["profile"]["anomalies"].append(
        {
            "id": "near:PayCopy",
            "kind": "near_copy",
            "columns": ["PayCopy", "ConvertedCompYearly"],
        }
    )
    return snapshot


def test_a_column_that_breaks_a_bar_never_enters_and_a_plain_one_does(tmp_path):
    frame = world.make_frame()
    remote = (frame["RemoteWork"] == "Remote").to_numpy().astype(float)
    noise = np.random.default_rng(9).normal(0, 0.5, len(frame))
    for name in EXTRA:  # every one of them is strongly related to the exposure
        frame[name] = 3 * remote + noise
    snapshot = snapshot_with_extras()
    for flag in (world.snapshot_dict(unit_break=True), world.snapshot_dict(unit_shift=True)):
        snapshot["profile"]["anomalies"] += flag["profile"]["anomalies"][1:]
    _, ws = world.world(tmp_path, frame=frame, snapshot=snapshot)
    chosen = default_of(ws, "H1")
    assert "GoodCol" in chosen  # positive control: the same column with no bar to break
    for barred in ("AfterCol", "ConcurrentCol", "RowId", "WorkExp"):
        assert barred not in chosen, barred
    # a near copy of the outcome of H2 is barred for H2 only; H1's outcome is another column
    assert "PayCopy" in chosen and "PayCopy" not in default_of(ws, "H2")
    assert set(chosen) == {"GoodCol", "PayCopy", "OrgSize", "Age", "EdLevel", "Country"}
    why = {item["column"] for item in covariates.record_of(ws, "H1")["left_out"]}
    assert "WorkExp" not in why  # a flagged column is not even tested


def test_a_column_filled_in_less_than_half_of_the_rows_or_with_one_value_is_left_out(tmp_path):
    frame = world.make_frame()
    remote = (frame["RemoteWork"] == "Remote").to_numpy().astype(float)
    frame["GoodCol"] = np.where(np.arange(len(frame)) % 5 == 0, 2 * remote, np.nan)
    frame["PayCopy"] = 4.0
    _, ws = world.world(tmp_path, frame=frame, snapshot=snapshot_with_extras())
    left = {i["column"]: i["why"] for i in covariates.record_of(ws, "H1")["left_out"]}
    assert left["GoodCol"] == covariates.SKIPPED["mostly_missing"]
    assert left["PayCopy"] == covariates.SKIPPED["constant"] or "PayCopy" not in left


# -- what the researcher changes ---------------------------------------------------------------


@pytest.fixture
def asked(tmp_path):
    """A world whose journal records what the researcher typed, with the estimands set."""
    journal = Journal(None, HarnessState(), persist=False)  # type: ignore[arg-type]
    ctx, ws = world.world(tmp_path, journal=journal)
    call(ctx, ws, "show_levels", **world.LEVELS)
    call(ctx, ws, "define_estimands", **world.ESTIMANDS)
    call(ctx, ws, "set_dag", **world.DAG)
    assert call(ctx, ws, "set_program", **world.PROGRAMS[0])["ok"]
    return ctx, ws, journal


DROP = "Leave the country out of the adjustment of the second hypothesis"
ADD = "Also adjust the second hypothesis for the use of AI tools"


def _h2(ctx, ws, **change):
    return call(ctx, ws, "set_program", **{**world.PROGRAMS[1], **change})


def test_a_drop_with_the_researchers_words_passes_and_without_them_is_refused(asked):
    ctx, ws, journal = asked
    kept = [c for c in world.COVARIATES if c != "Country"]
    waiver = [{"name": "Country", "reason": f'they wrote: "{DROP}"'}]
    refused = _h2(ctx, ws, covariates=kept, waived_covariates=waiver)
    assert "typed none" in refused["error"]
    refused_with(journal, LOCK_PLAN, DROP)
    assert _h2(ctx, ws, covariates=kept)["ok"]
    assert "must equal the default covariates" in items.check_adjustment(ws).reason
    assert _h2(ctx, ws, covariates=kept, waived_covariates=waiver)["ok"]
    assert items.check_adjustment(ws).ok
    bad = [{"name": "Country", "reason": "it seemed unnecessary"}]
    assert "must quote" in _h2(ctx, ws, covariates=kept, waived_covariates=bad)["error"]


def test_an_addition_with_the_researchers_words_passes_and_is_recorded(asked):
    ctx, ws, journal = asked
    added = [{"name": "AISelect", "reason": f'they wrote: "{ADD}"'}]
    program = {"covariates": [*world.COVARIATES, "AISelect"], "added_covariates": added}
    assert "typed none" in _h2(ctx, ws, **program)["error"]
    refused_with(journal, LOCK_PLAN, ADD)
    # the column is no default covariate: without the entry the program is red
    assert _h2(ctx, ws, covariates=[*world.COVARIATES, "AISelect"])["ok"]
    assert "must equal the default covariates" in items.check_adjustment(ws).reason
    assert _h2(ctx, ws, **program)["ok"]
    assert items.check_adjustment(ws).ok
    assert covariates.added_of(ws, "H2") == {"AISelect": f'they wrote: "{ADD}"'}
    item = assemble(ws).hypotheses[1]
    assert item["added_covariates"] == {"AISelect": f'they wrote: "{ADD}"'}
    assert "the researcher asked to add AISelect to the adjustment" in render_sap(assemble(ws))
    assert "Added at your request: AISelect" in plan_words(ws)
    bad = [{"name": "AISelect", "reason": "it seemed useful"}]
    refusal = _h2(ctx, ws, covariates=[*world.COVARIATES, "AISelect"], added_covariates=bad)
    assert "must quote the researcher's words" in refusal["error"]


def test_an_addition_obeys_the_bars_of_time_and_key_and_the_claim(tmp_path):
    frame = world.make_frame()
    for name in EXTRA:
        frame[name] = np.arange(len(frame), dtype=float)
    journal = Journal(None, HarnessState(), persist=False)  # type: ignore[arg-type]
    ctx, ws = world.world(tmp_path, frame=frame, snapshot=snapshot_with_extras(), journal=journal)
    refused_with(journal, LOCK_PLAN, ADD)
    reason = f'they wrote: "{ADD}"'
    for name, said in (
        ("AfterCol", "is not measured before"),
        ("ConcurrentCol", "is not measured before"),
        ("RowId", "is a key"),
        ("Nope", "is not a column of the dictionary"),
        ("RemoteWork", "is the exposure or the outcome"),
        ("WorkExp", "is already a default covariate"),
    ):
        found = covariates.addition_problems(ws, "H2", {name: reason})
        assert any(said in problem for problem in found), (name, found)
    assert covariates.addition_problems(ws, "H2", {"AISelect": reason}) == []
    causal = covariates.addition_problems(ws, "H1", {"AISelect": reason})
    assert "call set_dag" in causal[0]


# -- the diagram -------------------------------------------------------------------------------


def test_a_diagram_that_leaves_out_a_default_column_is_red_unless_waived_or_held_fixed(tmp_path):
    body = world.set_dict()
    first = body["hypotheses"][0]
    first["confounders"] = [c for c in first["confounders"] if c["variable"] == "WorkExp"]
    ctx, ws = world.world(tmp_path, hypothesis_set=body)
    call(ctx, ws, "show_levels", **world.LEVELS)
    call(ctx, ws, "define_estimands", **world.ESTIMANDS)
    dag = {
        **world.DAG,
        "nodes": [{"name": n, "measured": True} for n in ["RemoteWork", "JobSat", "WorkExp"]],
        "edges": [["RemoteWork", "JobSat"], ["WorkExp", "RemoteWork"], ["WorkExp", "JobSat"]],
        "adjustment_set": ["WorkExp"],
    }
    assert call(ctx, ws, "set_dag", **dag)["ok"]  # the hypothesis names one confounder only
    assert call(ctx, ws, "set_program", **{**world.PROGRAMS[0], "covariates": ["WorkExp"]})["ok"]
    reason = items.check_adjustment(ws).reason
    assert "must hold the default covariates" in reason
    assert "(Age, Country, EdLevel, OrgSize missing)" in reason
    missing = {"OrgSize", "Age", "EdLevel", "Country"}
    stored = mapping(ws, "dags")["H1"]
    assert covariates.diagram_gap(ws, "H1", stored, missing) is None  # a filter holds them fixed
    wide = {**dag, "adjustment_set": world.COVARIATES}
    assert covariates.diagram_gap(ws, "H1", wide, set()) is None  # a diagram that holds them all
    put(ws, "waivers", {"H1": {name: "they asked" for name in missing}})
    assert covariates.diagram_gap(ws, "H1", stored, set()) is None  # the researcher dropped them


def test_a_column_the_diagram_adds_beyond_the_default_is_allowed_and_listed(asked):
    ctx, ws, _ = asked
    wide = [*world.COVARIATES, "AISelect"]
    dag = {
        **world.DAG,
        "nodes": [{"name": n, "measured": True} for n in ["RemoteWork", "JobSat", *wide]],
        "edges": [*world.DAG["edges"], ["AISelect", "RemoteWork"], ["AISelect", "JobSat"]],
        "adjustment_set": wide,
    }
    assert call(ctx, ws, "set_dag", **dag)["ok"]
    assert call(ctx, ws, "set_program", **{**world.PROGRAMS[0], "covariates": wide})["ok"]
    assert items.check_adjustment(ws).ok
    assert covariates.extra_in_diagram(ws, "H1") == ["AISelect"]
    assert any("diagram adds AISelect" in t for t in covariates.limitation_texts(ws, "H1"))


# -- the record --------------------------------------------------------------------------------


def test_the_plan_the_sap_and_the_lock_question_state_what_code_chose_and_left_out(planned):
    _, ws = planned
    item = assemble(ws).hypotheses[0]
    notes = " ".join(item["covariate_notes"])
    assert "Code chose the covariates WorkExp, OrgSize, Age, EdLevel, Country" in notes
    assert "relation with the outcome played no part" in notes
    assert "AISelect (not related to the exposure (p = " in notes
    assert "Covariates: Code chose the covariates" in render_sap(assemble(ws))
    assert "Adjusts for: WorkExp, OrgSize, Age, EdLevel, Country (code chose, 1 left out)." in (
        plan_words(ws)
    )
    # a hypothesis whose exposure relates to nothing says so and keeps no default
    third = " ".join(assemble(ws).hypotheses[2]["covariate_notes"])
    assert "found no column measured before AISelect that is related to it" in third


# -- a screen that cannot run ------------------------------------------------------------------


def _screen_fails(answer):
    host = world.host(world.make_frame())

    def jobs(request):
        if request.table.calls[0].op == "covariate_screen":
            return answer(request)
        return host(request)

    return jobs


@pytest.mark.parametrize(
    "answer, said",
    [
        (
            lambda r: JobResult(status="failed_technical", error="boom", runner_version="t"),
            "could not screen",
        ),
        (
            lambda r: JobResult(
                status="done",
                table=[{"error": "unknown_column"} for _ in r.table.calls],
                runner_version="t",
            ),
            "could not screen",
        ),
    ],
    ids=["job failed", "error answer"],
)
def test_a_screen_that_cannot_run_leaves_no_default_a_limitation_and_a_run_that_goes_on(
    tmp_path, answer, said
):
    ctx, ws = world.world(tmp_path, jobs=_screen_fails(answer))
    for hid in ("H1", "H2", "H3"):
        assert default_of(ws, hid) == []
        record = covariates.record_of(ws, hid)
        assert record["failed"]
        assert any(said in text for text in covariates.limitation_texts(ws, hid))
    # the run goes on: the plan is written with no default covariates and the checks read it
    call(ctx, ws, "show_levels", **world.LEVELS)
    call(ctx, ws, "define_estimands", **world.ESTIMANDS)
    call(ctx, ws, "set_dag", **world.DAG)
    assert call(ctx, ws, "set_program", **world.PROGRAMS[0])["ok"]  # the diagram's own set
    assert call(ctx, ws, "set_program", **{**world.PROGRAMS[1], "covariates": []})["ok"]
    assert items.check_adjustment(ws).ok
    sap = render_sap(assemble(ws))
    assert "Code could not screen the columns related to RemoteWork" in sap
    assert "(the screen failed)" in plan_words(ws)


def test_the_default_is_the_same_for_a_platform_file_and_a_runner_file(tmp_path):
    frame = world.make_frame()
    (tmp_path / "held").mkdir()
    (tmp_path / "remote").mkdir()
    ctx, held = world.world(tmp_path / "held", platform_frame=frame)
    other, remote = world.world(tmp_path / "remote", frame=frame)
    assert (
        ctx.screened == [] and len(other.screened) == 1
    )  # the held file is answered in the engine
    for hid in ("H1", "H2", "H3"):
        assert default_of(held, hid) == default_of(remote, hid)
    assert copy.deepcopy(default_of(held, "H1")) == world.COVARIATES


# -- a related column the dictionary keeps out by time -------------------------------------------


def test_a_not_before_column_related_to_the_exposure_is_an_open_problem_and_a_limitation(tmp_path):
    frame = world.make_frame()
    remote = (frame["RemoteWork"] == "Remote").to_numpy().astype(float)
    noise = np.random.default_rng(9).normal(0, 0.5, len(frame))
    frame["AfterCol"] = 3 * remote + noise  # related to the exposure
    frame["ConcurrentCol"] = np.random.default_rng(3).normal(0, 1, len(frame))  # related to none
    frame["GoodCol"] = 3 * remote + noise  # marked before: a covariate, never a problem
    ctx, ws = world.world(tmp_path, frame=frame, snapshot=snapshot_with_extras())
    problems = open_problems(ws)
    assert any(p.startswith("H1: ") and "AfterCol" in p for p in problems)
    assert any("Check when it was measured." in p for p in problems)
    assert not any("ConcurrentCol" in p or "GoodCol" in p for p in problems)
    assert any("AfterCol" in t and "confounded" in t for t in covariates.limitation_texts(ws, "H1"))
    assert "AfterCol" not in default_of(ws, "H1")  # the default does not change
    # the request names the exposure and that column only
    (job,) = ctx.screened
    one = [
        i.args for i in job.table.calls if [c["name"] for c in i.args["candidates"]] == ["AfterCol"]
    ]
    assert one and all(a["exposure"]["name"] in {"RemoteWork", "AISelect"} for a in one)
    assert not any(o in json.dumps(a) for a in one for o in OUTCOMES)


def test_a_failed_answer_for_a_not_before_column_leaves_the_list_empty(tmp_path):
    frame = world.make_frame()
    remote = (frame["RemoteWork"] == "Remote").to_numpy().astype(float)
    frame["AfterCol"] = 3 * remote + np.random.default_rng(9).normal(0, 0.5, len(frame))
    _, ws = world.world(tmp_path, frame=frame, snapshot=snapshot_with_extras())
    assert covariates.record_of(ws, "H1")["not_before"] == ["AfterCol"]  # positive control
    record = covariates.record_of(ws, "H1")
    put(ws, covariates.DEFAULTS, {"H1": {**record, "not_before": []}}, covariates.Actor.code)
    assert not any("AfterCol" in p for p in open_problems(ws))


def test_the_lock_question_names_the_strongest_few_and_counts_the_rest(tmp_path):
    _, ws = world.world(tmp_path, frame=world.make_frame(), snapshot=snapshot_with_extras())
    record = covariates.record_of(ws, "H1")
    names = [f"Col{i}" for i in range(7)]
    put(ws, covariates.DEFAULTS, {"H1": {**record, "not_before": names}}, covariates.Actor.code)
    lines = covariates.lock_not_before_lines(ws, "H1")
    assert len(lines) == 6 and "Col4" in lines[4] and "Col5" not in "".join(lines)
    assert "2 more columns" in lines[5]
    assert len(covariates.not_before_problems(ws, "H1")) == 7
