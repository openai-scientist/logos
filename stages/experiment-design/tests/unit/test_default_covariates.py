"""Code builds the default adjustment set of each hypothesis before the agent starts: the columns
the timeline orders before the exposure, no key and no near copy of the outcome. The relation with
the exposure and the relation with the outcome never pick a column, a change needs the researcher's
typed reason, and a screen that cannot run leaves a limitation instead of stopping the run.

The table of ``world.make_frame`` is the reference: remote work is drawn first, and experience,
company size, age, education and country are each drawn from it; the use of AI tools is drawn on
its own, so it is related to no other column. It shares the tier of remote work, so neither is a
default covariate of the other's claim."""

import copy
import json

import numpy as np
import pandas as pd
import pytest
from logos_contract import JobResult
from logos_engine.harness.journal import HarnessState, Journal

from logos_experiment_design import covariates, items
from logos_experiment_design.plan import assemble
from logos_experiment_design.report.render import render_sap
from logos_experiment_design.tools.lock import LOCK_PLAN, open_problems, plan_words
from logos_experiment_design.workspace import mapping, put
from tests.support import world
from tests.support.world import call, refused_with

OUTCOMES = {"JobSat", "ConvertedCompYearly"}
EXTRA = {"AfterCol", "ConcurrentCol", "RowId", "PayCopy", "GoodCol"}
DEFAULT = world.DEFAULT_H2  # the default of H1 and H2: every column ordered before the exposure


def default_of(ws, hid):
    return next(h for h in ws.get("hypotheses") if h["id"] == hid)["covariates"]


# -- what code chooses -------------------------------------------------------------------------


def test_the_default_holds_each_column_labelled_before_and_the_plan_adjusts_for_it(planned):
    _, ws = planned
    # the timeline orders every covariate before both exposures
    assert default_of(ws, "H1") == DEFAULT == default_of(ws, "H2")
    programs = mapping(ws, "programs")
    # H1 is causal: its diagram decides the set, and the default is only what it considers
    assert programs["H1"]["covariates"] == world.COVARIATES
    assert programs["H2"]["covariates"] == DEFAULT
    assert items.check_adjustment(ws).ok
    first = assemble(ws).hypotheses[0]
    assert first["program"]["covariates"] == world.COVARIATES
    assert covariates.default_of(ws, "H1") == DEFAULT


def test_every_claim_gets_the_columns_labelled_before_its_own_exposure(tmp_path):
    _, ws = world.world(tmp_path, keep_defaults=True)
    assert default_of(ws, "H3") == world.COVARIATES
    assert default_of(ws, "H1") == default_of(ws, "H2") == DEFAULT


def test_an_association_on_three_exposure_levels_locks_unadjusted_and_says_so(tmp_path):
    ctx, ws = world.world(tmp_path, keep_defaults=True)
    world.fill(ctx, ws, until="lock")
    assert mapping(ws, "programs")["H3"]["covariates"] == []  # anova adjusts for nothing
    assert items.check_adjustment(ws).ok
    locked = call(ctx, ws, "lock_plan")
    assert locked.get("ok"), locked
    third = assemble(ws).hypotheses[2]
    assert any("unadjusted association" in t for t in third["covariate_notes"])
    supported = next(r for r in third["interpretation"] if r["verdict"] == "supported")
    assert "unadjusted association" in supported["statement"]
    assert "adjusted association, not the effect" not in supported["statement"]
    # positive control: H2 adjusts, so neither its notes nor its rows say unadjusted
    second = assemble(ws).hypotheses[1]
    assert not any("unadjusted association" in t for t in second["covariate_notes"])


def test_the_default_replaces_what_the_agent_named_and_the_plan_says_it_was_ignored(tmp_path):
    body = world.set_dict()
    body["hypotheses"][1]["covariates"] = ["ConvertedCompYearly", "Age"]  # the outcome of H2
    ctx, ws = world.world(tmp_path, hypothesis_set=body)
    assert default_of(ws, "H2") == DEFAULT
    assert covariates.record_of(ws, "H2")["ignored"] == ["ConvertedCompYearly"]
    assert covariates.question_tag(ws, "H2") == " (code chose, 1 ignored)"
    assert covariates.question_tag(ws, "H1") == ""  # nothing left out, nothing ignored
    texts = covariates.limitation_texts(ws, "H2")
    assert any("named ConvertedCompYearly as covariates" in t and "ignores" in t for t in texts)
    # a program that adjusts for the agent's own column is red
    world.fill(ctx, ws, until="programs")
    assert call(ctx, ws, "set_program", **world.PROGRAMS[0])["ok"]
    program = {**world.PROGRAMS[1], "covariates": [*DEFAULT, "ConvertedCompYearly"]}
    result = call(ctx, ws, "set_program", **program)
    assert (
        "error" in result
        or "must equal the default covariates" in items.check_adjustment(ws).reason
    )


def test_the_same_table_at_n_and_four_n_gives_the_same_default_and_a_key_stays_out(tmp_path):
    frame = world.make_frame()
    remote = (frame["RemoteWork"] == "Remote").to_numpy().astype(float)
    noise = np.random.default_rng(9).normal(0, 0.5, len(frame))
    frame = frame.assign(**{name: 3 * remote + noise for name in EXTRA})
    wide = pd.concat([frame] * 4, ignore_index=True)
    assert len(wide) == 4 * len(frame)
    for name in ("n", "four_n"):
        (tmp_path / name).mkdir()
    _, small = world.world(tmp_path / "n", frame=frame, snapshot=snapshot_with_extras())
    _, large = world.world(tmp_path / "four_n", frame=wide, snapshot=snapshot_with_extras())
    for hid in ("H1", "H2", "H3"):
        assert default_of(small, hid) == default_of(large, hid)
    # positive control: the bars still act at both sizes (a key; a near copy of the outcome of H2)
    for ws in (small, large):
        assert "RowId" not in default_of(ws, "H1")
        assert "PayCopy" in default_of(ws, "H1") and "PayCopy" not in default_of(ws, "H2")
        assert "GoodCol" in default_of(ws, "H2")


def test_a_column_unrelated_to_the_exposure_enters_and_its_relation_is_only_recorded(tmp_path):
    frame = world.make_frame()
    shuffled = frame.assign(Country=frame["Country"].sample(frac=1, random_state=3).to_numpy())
    _, ws = world.world(tmp_path, frame=shuffled)
    assert "Country" in default_of(ws, "H1")
    assert covariates.record_of(ws, "H1")["tested"]["Country"] > 0.05  # the diagnostic reads it
    # positive control: a column related to the exposure enters the same way
    assert "Age" in default_of(ws, "H1") and covariates.record_of(ws, "H1")["tested"]["Age"] < 0.05


def test_a_timeline_that_orders_no_column_leaves_no_default_and_the_plan_says_so(tmp_path):
    for name in ("ordered", "unordered"):
        (tmp_path / name).mkdir()
    # positive control: the same table on a timeline that orders the columns has a default
    _, placed = world.world(tmp_path / "ordered")
    assert default_of(placed, "H1") == DEFAULT
    snapshot = world.snapshot_dict()
    snapshot["timeline"] = world.unordered_timeline()
    _, ws = world.world(tmp_path / "unordered", snapshot=snapshot)
    assert all(default_of(ws, hid) == [] for hid in ("H1", "H2", "H3"))
    text = " ".join(covariates.limitation_texts(ws, "H1"))
    assert "found no column confirmed by the timeline as measured before RemoteWork" in text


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
    assert default_of(ws, "H1") == DEFAULT


def test_a_column_another_hypothesis_uses_as_its_exposure_enters_when_the_timeline_orders_it(
    tmp_path,
):
    for name in ("shared", "ai_first", "remote_first"):
        (tmp_path / name).mkdir()
    # on one tier neither exposure comes first, so neither adjusts for the other
    _, shared = world.world(tmp_path / "shared", keep_defaults=True)
    assert "AISelect" not in default_of(shared, "H1")
    assert "RemoteWork" not in default_of(shared, "H3")

    def earlier(folder, column):
        snapshot = world.snapshot_dict()
        snapshot["timeline"] = world.confirmed_timeline({column: "before"})
        return world.world(tmp_path / folder, snapshot=snapshot, keep_defaults=True)[1]

    ai_first = earlier("ai_first", "AISelect")
    assert "AISelect" in default_of(ai_first, "H1") and "AISelect" in default_of(ai_first, "H2")
    assert "AISelect" not in default_of(ai_first, "H3")  # H3's exposure is never its own covariate
    assert "RemoteWork" in default_of(earlier("remote_first", "RemoteWork"), "H3")


def snapshot_with_extras():
    snapshot = world.snapshot_dict()
    row = {
        "type": "numeric",
        "measure": "scale",
        "meaning": "a column",
        "unit": None,
    }
    snapshot["dictionary"] += [
        {**row, "column": "AfterCol", "role": "covariate"},
        {**row, "column": "ConcurrentCol", "role": "covariate"},
        {**row, "column": "RowId", "role": "key"},
        {**row, "column": "PayCopy", "role": "covariate"},
        {**row, "column": "GoodCol", "role": "covariate"},
    ]
    snapshot["timeline"] = world.confirmed_timeline(
        {
            "AfterCol": "after",
            "ConcurrentCol": "concurrent",
            "RowId": "before",
            "PayCopy": "before",
            "GoodCol": "before",
        }
    )
    snapshot["findings"].append(world.near_copy("PayCopy", "ConvertedCompYearly"))
    return snapshot


def test_a_column_that_breaks_a_bar_never_enters_and_a_plain_one_does(tmp_path):
    frame = world.make_frame()
    remote = (frame["RemoteWork"] == "Remote").to_numpy().astype(float)
    noise = np.random.default_rng(9).normal(0, 0.5, len(frame))
    for name in EXTRA:  # every one of them is strongly related to the exposure
        frame[name] = 3 * remote + noise
    snapshot = snapshot_with_extras()
    for flag in (world.snapshot_dict(unit_break=True), world.snapshot_dict(unit_shift=True)):
        snapshot["findings"] += flag["findings"][1:]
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
    # noise keeps the filled rows from being a copy of the exposure, which would bar the column
    noise = np.random.default_rng(9).normal(0, 0.5, len(frame))
    frame["GoodCol"] = np.where(np.arange(len(frame)) % 5 == 0, 2 * remote + noise, np.nan)
    frame["PayCopy"] = 4.0
    _, ws = world.world(tmp_path, frame=frame, snapshot=snapshot_with_extras())
    left = {i["column"]: i["why"] for i in covariates.record_of(ws, "H1")["left_out"]}
    assert left["GoodCol"] == covariates.SKIPPED["mostly_missing"]
    assert left["PayCopy"] == covariates.SKIPPED["constant"] or "PayCopy" not in left
    assert covariates.question_tag(ws, "H1") == f" (code chose, {len(left)} left out)"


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
ADD = "Also adjust the second hypothesis for the pay copy"


def _extras_frame():
    frame = world.make_frame()
    for name in EXTRA:
        frame[name] = np.arange(len(frame), dtype=float)
    return frame


@pytest.fixture
def asked_extras(tmp_path):
    """The ``asked`` world over a table that also holds the extra columns of the dictionary."""
    journal = Journal(None, HarnessState(), persist=False)  # type: ignore[arg-type]
    ctx, ws = world.world(
        tmp_path, journal=journal, frame=_extras_frame(), snapshot=snapshot_with_extras()
    )
    call(ctx, ws, "show_levels", **world.LEVELS)
    call(ctx, ws, "define_estimands", **world.ESTIMANDS)
    call(ctx, ws, "set_dag", **world.DAG)
    assert call(ctx, ws, "set_program", **world.PROGRAMS[0])["ok"]
    return ctx, ws, journal


def _h2(ctx, ws, **change):
    return call(ctx, ws, "set_program", **{**world.PROGRAMS[1], **change})


def test_a_drop_with_the_researchers_words_passes_and_without_them_is_refused(asked):
    ctx, ws, journal = asked
    kept = [c for c in DEFAULT if c != "Country"]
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


def test_an_addition_with_the_researchers_words_passes_and_is_recorded(asked_extras):
    ctx, ws, journal = asked_extras
    # PayCopy is a near copy of the outcome of H2, so it is no default covariate of H2
    wide = [*covariates.default_of(ws, "H2"), "PayCopy"]
    added = [{"name": "PayCopy", "reason": f'they wrote: "{ADD}"'}]
    program = {"covariates": wide, "added_covariates": added}
    assert "typed none" in _h2(ctx, ws, **program)["error"]
    refused_with(journal, LOCK_PLAN, ADD)
    # the column is no default covariate: without the entry the program is red
    assert _h2(ctx, ws, covariates=wide)["ok"]
    assert "must equal the default covariates" in items.check_adjustment(ws).reason
    assert _h2(ctx, ws, **program)["ok"]
    assert items.check_adjustment(ws).ok
    assert covariates.added_of(ws, "H2") == {"PayCopy": f'they wrote: "{ADD}"'}
    item = assemble(ws).hypotheses[1]
    assert item["added_covariates"] == {"PayCopy": f'they wrote: "{ADD}"'}
    assert "the researcher asked to add PayCopy to the adjustment" in render_sap(assemble(ws))
    assert "Added at your request: PayCopy" in plan_words(ws)
    bad = [{"name": "PayCopy", "reason": "it seemed useful"}]
    refusal = _h2(ctx, ws, covariates=wide, added_covariates=bad)
    assert "must quote the researcher's words" in refusal["error"]


def test_an_addition_obeys_the_bars_of_time_and_key_and_the_claim(tmp_path):
    journal = Journal(None, HarnessState(), persist=False)  # type: ignore[arg-type]
    ctx, ws = world.world(
        tmp_path, frame=_extras_frame(), snapshot=snapshot_with_extras(), journal=journal
    )
    refused_with(journal, LOCK_PLAN, ADD)
    reason = f'they wrote: "{ADD}"'
    for name, said in (
        ("AfterCol", "is not measured before"),
        ("ConcurrentCol", "is not measured before"),
        ("RowId", "is a key"),
        ("Nope", "is not a column of the dictionary"),
        ("RemoteWork", "is the exposure or the outcome"),
        ("WorkExp", "is already a default covariate"),
        ("AISelect", "is not measured before"),
    ):
        found = covariates.addition_problems(ws, "H2", {name: reason})
        assert any(said in problem for problem in found), (name, found)
    assert covariates.addition_problems(ws, "H2", {"PayCopy": reason}) == []
    causal = covariates.addition_problems(ws, "H1", {"PayCopy": reason})
    assert "call set_dag" in causal[0]


# -- the diagram -------------------------------------------------------------------------------


def test_a_diagram_that_leaves_out_a_default_column_is_accepted_and_the_plan_lists_it(tmp_path):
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
    assert items.check_adjustment(ws).ok
    dropped = ["Age", "Country", "EdLevel", "OrgSize"]
    assert covariates.left_out_by_diagram(ws, "H1") == dropped
    texts = " ".join(covariates.limitation_texts(ws, "H1"))
    assert f"The diagram leaves {', '.join(dropped)} out of the adjustment set" in texts
    # a column the researcher waived is not listed as left out by the diagram
    put(ws, "waivers", {"H1": {name: "they asked" for name in dropped}})
    assert covariates.left_out_by_diagram(ws, "H1") == []


def test_a_column_the_diagram_adds_beyond_the_default_is_allowed_and_listed(asked_extras):
    ctx, ws, _ = asked_extras
    # concurrent on the timeline, so no default covariate; the researcher's answer placed it first
    put(ws, "timing", {"placed": [["ConcurrentCol", "RemoteWork"]]}, covariates.Actor.code)
    wide = [*world.COVARIATES, "ConcurrentCol"]
    dag = {
        **world.DAG,
        "nodes": [{"name": n, "measured": True} for n in ["RemoteWork", "JobSat", *wide]],
        "edges": [
            *world.DAG["edges"],
            ["ConcurrentCol", "RemoteWork"],
            ["ConcurrentCol", "JobSat"],
        ],
        "adjustment_set": wide,
    }
    assert call(ctx, ws, "set_dag", **dag)["ok"]
    assert call(ctx, ws, "set_program", **{**world.PROGRAMS[0], "covariates": wide})["ok"]
    assert items.check_adjustment(ws).ok
    assert covariates.extra_in_diagram(ws, "H1") == ["ConcurrentCol"]
    assert any("diagram adds ConcurrentCol" in t for t in covariates.limitation_texts(ws, "H1"))


# -- the record --------------------------------------------------------------------------------


def test_the_plan_the_sap_and_the_lock_question_state_what_code_chose_and_left_out(planned):
    _, ws = planned
    item = assemble(ws).hypotheses[0]
    notes = " ".join(item["covariate_notes"])
    assert "Code chose the covariates WorkExp, OrgSize, Age, EdLevel, Country:" in notes
    assert "Neither the relation with RemoteWork nor the relation with the outcome" in notes
    assert "Covariates: Code chose the covariates" in render_sap(assemble(ws))
    assert "Adjusts for: WorkExp, OrgSize, Age, EdLevel, Country." in (plan_words(ws))
    third = " ".join(assemble(ws).hypotheses[2]["covariate_notes"])
    assert "Code found no column confirmed by the timeline as measured before AISelect" in third


def test_a_default_column_related_to_the_exposure_gets_an_instrument_diagnosis(tmp_path):
    frame = world.make_frame()
    shuffled = frame.assign(Country=frame["Country"].sample(frac=1, random_state=3).to_numpy())
    _, ws = world.world(tmp_path, frame=shuffled)
    record = covariates.record_of(ws, "H1")
    texts = covariates.limitation_texts(ws, "H1")
    assert record["tested"]["Age"] < 0.05 and record["tested"]["Country"] > 0.05
    (age,) = [t for t in texts if t.startswith("Age is related to RemoteWork (p = ")]
    assert "it is an instrument, and adjusting for it can add bias" in age
    assert "does not pick or drop a column" in age
    # positive control: the column that is in the default but unrelated gets no such sentence
    assert "Country" in covariates.default_of(ws, "H1")
    assert not any(t.startswith("Country is related") for t in texts)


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
    assert copy.deepcopy(default_of(held, "H1")) == DEFAULT


# -- a related column the timeline does not order before the exposure ----------------------------


def test_a_not_before_column_related_to_the_exposure_is_an_open_problem_and_a_limitation(tmp_path):
    frame = world.make_frame()
    remote = (frame["RemoteWork"] == "Remote").to_numpy().astype(float)
    noise = np.random.default_rng(9).normal(0, 0.5, len(frame))
    frame["ConcurrentCol"] = 3 * remote + noise  # related to the exposure, on its tier
    frame["AfterCol"] = 3 * remote + noise  # related, but confirmed after the exposure
    frame["GoodCol"] = 3 * remote + noise  # ordered before: a covariate, never a problem
    ctx, ws = world.world(tmp_path, frame=frame, snapshot=snapshot_with_extras())
    problems = open_problems(ws)
    assert any(p.startswith("H1: ") and "ConcurrentCol" in p for p in problems)
    assert any("If it did come first, the estimate is confounded by it." in p for p in problems)
    assert not any("AfterCol" in p or "GoodCol" in p for p in problems)
    # AISelect shares the tier too, and the screen relates it to nothing: it is no problem
    assert not any(p.startswith("H1: ") and "AISelect" in p for p in problems)
    texts = covariates.limitation_texts(ws, "H1")
    assert any("ConcurrentCol" in t and "confounded" in t for t in texts)
    assert "ConcurrentCol" not in default_of(ws, "H1")  # the default does not change
    # the request names the exposure and that column only
    (job,) = ctx.screened
    one = [
        i.args
        for i in job.table.calls
        if [c["name"] for c in i.args["candidates"]] == ["ConcurrentCol"]
    ]
    assert one and all(a["exposure"]["name"] in {"RemoteWork", "AISelect"} for a in one)
    assert not any(o in json.dumps(a) for a in one for o in OUTCOMES)


def test_a_failed_answer_for_a_not_before_column_leaves_the_list_empty(tmp_path):
    frame = world.make_frame()
    remote = (frame["RemoteWork"] == "Remote").to_numpy().astype(float)
    frame["ConcurrentCol"] = 3 * remote + np.random.default_rng(9).normal(0, 0.5, len(frame))
    _, ws = world.world(tmp_path, frame=frame, snapshot=snapshot_with_extras())
    assert covariates.record_of(ws, "H1")["not_before"] == ["ConcurrentCol"]  # positive control
    record = covariates.record_of(ws, "H1")
    put(ws, covariates.DEFAULTS, {"H1": {**record, "not_before": []}}, covariates.Actor.code)
    assert not any("ConcurrentCol" in p for p in open_problems(ws))


def test_the_lock_question_names_the_strongest_few_and_counts_the_rest(tmp_path):
    _, ws = world.world(tmp_path, frame=world.make_frame(), snapshot=snapshot_with_extras())
    record = covariates.record_of(ws, "H1")
    names = [f"Col{i}" for i in range(7)]
    put(ws, covariates.DEFAULTS, {"H1": {**record, "not_before": names}}, covariates.Actor.code)
    lines = covariates.lock_not_before_lines(ws, "H1")
    assert len(lines) == 6 and "Col4" in lines[4] and "Col5" not in "".join(lines)
    assert "2 more columns" in lines[5]
    assert len(covariates.not_before_problems(ws, "H1")) == 7
