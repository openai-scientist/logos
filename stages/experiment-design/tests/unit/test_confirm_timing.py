"""confirm_timing: code asks the researcher about the few columns whose timing matters in one
question, strongest relation with the exposure first; only the researcher's answer, or a confirmed
timeline, confirms the timing; the rest stays out of the question and is listed in the plan."""

import re

import pytest
from logos_contract.actions import CATALOGUE
from logos_engine.harness import Actor, bound_workspace

from logos_experiment_design import adjustment, covariates, items, timing
from logos_experiment_design.guards import GUARDS
from logos_experiment_design.plan import assemble
from logos_experiment_design.report.render import render_sap
from logos_experiment_design.timing import (
    COLUMN_KIND,
    UNCONFIRMED_FORK,
    UNCONFIRMED_KIND,
    ranked_columns,
    timing_of,
    unconfirmed_columns,
)
from logos_experiment_design.tools.lock import lock_refusal, open_problems
from logos_experiment_design.tools.robustness import entry_problems
from logos_experiment_design.tools.timing import ANSWER, TimingArgs, _drop, timing_pending
from logos_experiment_design.workspace import mapping, put
from tests.support import world
from tests.support.world import call

LOCK = CATALOGUE["experiment_design.lock_plan"]
#: The columns the screen relates to the exposure of both adjusting hypotheses, strongest first.
RANK = ["Country", "WorkExp", "Age", "EdLevel", "OrgSize"]


@pytest.fixture
def placed():
    """A workspace with every part of the plan written up to confirm_timing, on a timeline that
    places every column of the planned sets."""
    return world.filled("timing")


@pytest.fixture
def at_timing(placed):
    """The plan of ``placed`` on a timeline that no longer places the columns of ``RANK``."""
    ctx, ws = placed
    world.open_timeline(ws, *RANK)
    return ctx, ws


def script(ctx, *replies):
    """The researcher answers the questions in order; the last reply serves any question after."""
    queue = list(replies)
    real = ctx.ask

    def ask(question, options, recommended, why, **kwargs):
        ctx.reply = queue.pop(0) if len(queue) > 1 else queue[0]
        return real(question, options, recommended, why, **kwargs)

    ctx.ask = ask


def timing_questions(ctx):
    """The questions of confirm_timing among everything the stub was asked."""
    return [q for q in ctx.asked if "Expert view:" in q]


def asked(ctx, ws, *replies):
    """Call confirm_timing; with no reply the researcher agrees with the plan on every column."""
    script(ctx, *(replies or [world.timing_reply(ws)]))
    return call(ctx, ws, "confirm_timing")


def limit(ws, questions):
    put(ws, "limits", {**ws.get("limits"), "max_questions": questions}, Actor.code)


def relate(ws, column):
    """Make the screen find ``column`` related to the exposure of both adjusting hypotheses."""
    for hid in ("H1", "H2"):
        record = covariates.record_of(ws, hid)
        record["tested"][column] = 1e-6
        put(ws, covariates.DEFAULTS, {**mapping(ws, covariates.DEFAULTS), hid: record})


def entry_of(ws, hid="H1"):
    return assemble(ws).robustness[hid]


def fork_names(ws, hid="H1"):
    return [f["name"] for f in entry_of(ws, hid)["forks"]]


def test_the_agent_passes_no_text():
    assert TimingArgs.model_json_schema().get("properties", {}) == {}


def test_the_lock_is_refused_until_the_tool_was_called(placed):
    ctx, ws = placed
    assert items.unmet(ws) == []
    assert "confirm_timing" in lock_refusal(ws)
    with bound_workspace(ws):
        reasons = [r for guard in GUARDS if (r := guard(LOCK, {}))]
    assert reasons and "confirm_timing" in reasons[0]
    assert "confirm_timing" in items.check_lock(ws).reason
    assert timing_pending(ws)
    assert asked(ctx, ws)["ok"]
    assert timing_pending(ws) is None
    assert "confirm_timing" not in (lock_refusal(ws) or "")
    assert asked(ctx, ws)["error"]  # asked once


def test_the_columns_are_ranked_by_their_relation_with_the_exposure(at_timing):
    _, ws = at_timing
    assert [r.column for r in ranked_columns(ws)] == RANK
    assert all(r.hypotheses == ["H1", "H2"] for r in ranked_columns(ws))


def test_six_columns_and_a_budget_of_two_ask_two_and_the_owed_one_and_list_three(at_timing):
    ctx, ws = at_timing
    relate(ws, "AISelect")
    assert len(ranked_columns(ws)) == 6
    limit(ws, 2)
    reply = world.timing_reply(ws, columns=["Country", "WorkExp", "AISelect"])
    assert asked(ctx, ws, reply)["status"] == "researcher"
    # AISelect is outside the planned set, so a verdict can flip on it: it is listed past the budget
    [question] = timing_questions(ctx)
    listed = re.findall(r"^- (\w+)", question, re.MULTILINE)
    assert listed == ["Country", "WorkExp", "AISelect"]
    section = render_sap(assemble(ws)).split("## Code decided for you")[1].split("\n## ")[0]
    h1 = [ln for ln in section.splitlines() if ln.startswith("- H1:")]
    kept = [m.group(1) for ln in h1 if (m := re.search(r"Kept (\w+) (?:in|out of) ", ln))]
    assert kept == ["Age", "EdLevel", "OrgSize"]
    assert all("To reopen it" in ln for ln in h1)
    assert entry_of(ws)["timing_confirmed"] is False
    assert {"timing_Age", "timing_EdLevel", "timing_OrgSize"} <= set(fork_names(ws))
    assert "timing_Country" not in fork_names(ws)


def test_every_column_answered_confirms_the_timing_of_every_hypothesis(at_timing):
    ctx, ws = at_timing
    assert asked(ctx, ws)["status"] == "researcher"
    assert len(timing_questions(ctx)) == 1
    assert ws.get("timing")["asked"] == RANK
    for hid in ("H1", "H2"):
        entry = entry_of(ws, hid)
        assert entry["timing_confirmed"] is True and entry["timing_source"] == "researcher"
        assert not [n for n in fork_names(ws, hid) if n.startswith("timing_")]


def test_a_column_unrelated_to_the_exposure_is_not_asked_until_it_is_related(
    at_timing, tmp_path_factory
):
    ctx, ws = at_timing
    assert "AISelect" not in [r.column for r in ranked_columns(ws)]
    asked(ctx, ws)
    assert not any("- AISelect" in q for q in timing_questions(ctx))
    section = render_sap(assemble(ws)).split("## Code decided for you")[1].split("\n## ")[0]
    assert "AISelect" in section  # listed with its reason instead
    # positive control: the same column made related is asked
    ctx2, ws2 = world.world(tmp_path_factory.mktemp("related"))
    world.fill(ctx2, ws2, until="timing")
    relate(ws2, "AISelect")
    limit(ws2, 6)
    asked(ctx2, ws2)
    assert any("- AISelect" in q for q in timing_questions(ctx2))


def test_i_do_not_know_adds_the_one_column_fork_and_leaves_the_column_unconfirmed(at_timing):
    ctx, ws = at_timing
    limit(ws, 1)
    assert asked(ctx, ws, ("researcher", "reject", ""))["status"] == "researcher"
    fork = next(f for f in entry_of(ws, "H2")["forks"] if f["name"] == "timing_Country")
    main = mapping(ws, "programs")["H2"]["covariates"]
    assert fork["program"]["covariates"] == [c for c in main if c != "Country"]
    assert fork["comparison"] == COLUMN_KIND
    assert fork["column"] == "Country"
    assert entry_of(ws)["timing_confirmed"] is False
    assert "Country" in main  # the default stays


def test_a_typed_reason_is_recorded_and_treated_as_not_knowing(at_timing):
    ctx, ws = at_timing
    limit(ws, 1)
    asked(ctx, ws, ("researcher", "other", "ask the survey owner"))
    assert ws.get("timing")["answers"]["Country"] == {
        "by": "researcher",
        "choice": "unknown",
        "text": "ask the survey owner",
    }
    assert "timing_Country" in fork_names(ws)
    assert "ask the survey owner" in render_sap(assemble(ws))


def test_the_alternative_takes_a_default_column_out_and_confirms_it(at_timing):
    ctx, ws = at_timing
    limit(ws, 1)
    # positive control: before the answer the wide comparison holds the column
    assert "Country" in adjustment.wide_set(ws, mapping(ws, "programs")["H1"])
    asked(ctx, ws, world.timing_reply(ws, flip=True, columns=["Country"]))
    for hid in ("H1", "H2"):
        assert "Country" not in mapping(ws, "programs")[hid]["covariates"]
    assert "Country" not in mapping(ws, "dags")["H1"]["adjustment_set"]
    # a column the researcher said the exposure could have changed is in no adjustment set of the
    # plan: a wide comparison that held it would differ from the plan by the exposure's own
    # effect, and the result would be marked as depending on the adjustment for that alone
    for hid in ("H1", "H2"):
        program = mapping(ws, "programs")[hid]
        assert "Country" not in adjustment.wide_set(ws, program)
        assert adjustment.changed_by_exposure(ws, program) == ["Country"]
    wide = next(f for f in adjustment.comparison_forks(ws, "H2") if f["name"] == "wide_adjustment")
    assert "Left out: Country, because the researcher said" in wide["change"]
    assert ws.get("timing")["removed"] == {"H1": ["Country"], "H2": ["Country"]}
    assert "timing_Country" not in fork_names(ws)
    assert "Country" in timing.settled(ws, "H2")


def test_the_alternative_adds_a_left_out_column_where_a_diagram_allows_it(at_timing):
    ctx, ws = at_timing
    limit(ws, 1)
    for hid in ("H1", "H2"):
        _drop(ws, hid, ["Country"])
    dag = mapping(ws, "dags")["H1"]
    without = {
        **dag,
        "nodes": [n for n in dag["nodes"] if n["name"] != "Country"],
        "edges": [e for e in dag["edges"] if "Country" not in e],
    }
    put(ws, "dags", {**mapping(ws, "dags"), "H1": without})
    asked(ctx, ws, world.timing_reply(ws, flip=True, columns=["Country"]))
    # H2 is not causal: the column joins its set and is confirmed
    assert "Country" in mapping(ws, "programs")["H2"]["covariates"]
    assert "Country" in timing.settled(ws, "H2")
    assert any("added them to the planned set" in t for t in covariates.limitation_texts(ws, "H2"))
    # H1 is causal with a diagram: code adds no node, so the column stays out and is unconfirmed
    assert "Country" not in mapping(ws, "programs")["H1"]["covariates"]
    assert "timing_Country" in fork_names(ws, "H1")
    assert entry_of(ws, "H1")["timing_confirmed"] is False


def test_a_changed_answer_takes_a_held_column_out_when_the_timeline_leaves_it_open(at_timing):
    ctx, ws = at_timing
    limit(ws, 1)
    world.open_timeline(ws, "Country")
    # positive control: the timeline says nothing, and the plan adjusts for the column all the same
    assert "Country" in mapping(ws, "programs")["H2"]["covariates"]
    assert "Country" in mapping(ws, "dags")["H1"]["adjustment_set"]
    asked(ctx, ws, ("researcher", ANSWER, "", {"Country": "changed"}))
    assert "Country" not in mapping(ws, "programs")["H2"]["covariates"]
    assert "Country" not in mapping(ws, "dags")["H1"]["adjustment_set"]
    assert ws.get("timing")["removed"] == {"H1": ["Country"], "H2": ["Country"]}
    assert "Country" in timing.settled(ws, "H2")


def test_a_changed_answer_records_no_removal_where_the_plan_never_held_the_column(at_timing):
    ctx, ws = at_timing
    column = left_out_column(ws)
    assert column not in mapping(ws, "programs")["H1"]["covariates"]
    h2 = mapping(ws, "programs")["H2"]
    held = {**h2, "covariates": [*h2["covariates"], column]}
    put(ws, "programs", {**mapping(ws, "programs"), "H2": held})
    relate(ws, column)
    limit(ws, 1)
    asked(ctx, ws, ("researcher", ANSWER, "", {column: "changed"}))
    assert ws.get("timing")["answers"][column]["by"] == "researcher"
    removed = ws.get("timing")["removed"]
    assert column in removed["H2"]  # positive control: the plan of H2 held it
    assert column not in removed.get("H1", [])


@pytest.mark.parametrize(
    ("by", "option", "text"),
    [("agent", "approve", ""), ("agent", "other", "Age came first")],
)
def test_a_model_answer_and_auto_mode_confirm_nothing(at_timing, by, option, text):
    ctx, ws = at_timing
    assert asked(ctx, ws, (by, option, text))["status"] == "not_confirmed"
    for hid in ("H1", "H2"):
        entry = entry_of(ws, hid)
        assert entry["timing_confirmed"] is False and entry["timing_source"] == "not_confirmed"
        assert {f"timing_{c}" for c in RANK} <= set(fork_names(ws, hid))


def test_the_skip_is_the_recommended_option_and_is_not_counted(at_timing):
    ctx, ws = at_timing
    seen = []
    real = ctx.ask

    def ask(question, options, recommended, why, **kwargs):
        seen.append((recommended, kwargs.get("counted"), [o.id for o in options]))
        return real(question, options, recommended, why, **kwargs)

    ctx.ask = ask
    call(ctx, ws, "confirm_timing")
    assert seen == [("reject", False, [ANSWER, "reject"])]


def test_a_question_has_the_frame_the_teaching_fields_and_no_estimate(at_timing):
    ctx, ws = at_timing
    asked(ctx, ws)
    question = timing_questions(ctx)[0]
    assert question.startswith("Decision: Could RemoteWork have changed each of these columns?")
    for label in ("Idea:", "Risk:", "Expert view:", "Why it matters:"):
        assert label in question
    for q in timing_questions(ctx):
        lowered = q.lower()
        assert "p value" not in lowered and "estimate" not in lowered and "p =" not in lowered
        assert not re.search(r"\d\.\d|e-\d", q)


def test_a_confirmed_timeline_settles_a_non_empty_planned_set_and_a_proposed_tier_does_not(placed):
    _, ws = placed
    assert ranked_columns(ws) == []  # a placed column is never asked
    assert timing_of(ws, "H1") == (True, "timeline")
    # one column whose tier is only a model's proposal is enough to leave the set unconfirmed
    world.place_tier(ws, "WorkExp", "before", status="proposed")
    assert timing_of(ws, "H1") == (False, "not_confirmed")


def test_an_empty_planned_set_needs_the_researcher(placed):
    _, ws = placed
    assert timing_of(ws, "H1") == (True, "timeline")  # positive control: the set was not empty
    program = {**mapping(ws, "programs")["H1"], "covariates": []}
    put(ws, "programs", {**mapping(ws, "programs"), "H1": program})
    assert timing_of(ws, "H1") == (False, "not_confirmed")


def test_the_lock_question_lists_an_unconfirmed_timing_as_a_problem(placed):
    ctx, ws = placed
    relate(ws, "AISelect")
    asked(ctx, ws, ("researcher", "reject", ""))
    assert any("timing of the columns is not confirmed" in p for p in open_problems(ws))
    assert call(ctx, ws, "record_prior_knowledge")["ok"]
    assert call(ctx, ws, "record_premortem")["ok"]
    world.lock_tiers(ctx, ws)
    assert call(ctx, ws, "lock_plan")["ok"]


def test_an_agent_fork_may_not_take_a_timing_name(at_timing):
    _, ws = at_timing
    entry = mapping(ws, "robustness")["H1"]
    fork = {**entry["forks"][0], "name": "timing_Age"}
    problems = entry_problems(ws, "H1", {**entry, "forks": [fork, *entry["forks"][1:]]})
    assert any("may not start with 'timing_'" in p for p in problems)


# H1 is causal: its diagram decides the set, so a default column the diagram leaves out is a wide
# column beyond the planned set. H2 adjusts for every default column, so nothing is beyond it.


def test_unconfirmed_columns_are_the_wide_columns_beyond_the_planned_set(at_timing):
    _, ws = at_timing
    relate(ws, "AISelect")
    planned = set(mapping(ws, "programs")["H1"]["covariates"])
    wide = set(adjustment.wide_set(ws, mapping(ws, "programs")["H1"]))
    found = unconfirmed_columns(ws, "H1")
    assert "AISelect" in found
    assert set(found) <= wide - planned
    assert set(found) <= {r.column for r in ranked_columns(ws)}


def test_every_unconfirmed_column_is_asked_even_over_the_budget_and_joins_one_fork(at_timing):
    ctx, ws = at_timing
    relate(ws, "AISelect")
    owed = unconfirmed_columns(ws, "H1")
    assert owed
    limit(ws, 0)
    asked(ctx, ws, ("researcher", "reject", ""))
    [question] = timing_questions(ctx)
    # the budget of zero lists nothing else
    assert re.findall(r"^- (\w+)", question, re.MULTILINE) == ws.get("timing")["asked"]
    assert sorted(ws.get("timing")["asked"]) == sorted(owed)
    entry = entry_of(ws, "H1")
    assert entry["timing_unconfirmed"] == owed
    fork = next(f for f in entry["forks"] if f["name"] == UNCONFIRMED_FORK)
    assert fork["comparison"] == UNCONFIRMED_KIND
    main = mapping(ws, "programs")["H1"]["covariates"]
    assert fork["program"]["covariates"] == [*main, *owed]


def test_a_confirmed_column_is_not_unconfirmed_and_adds_no_fork(at_timing):
    ctx, ws = at_timing
    relate(ws, "AISelect")
    assert unconfirmed_columns(ws, "H1")  # positive control: the column counts before the answer
    asked(ctx, ws)  # the researcher agrees with the plan on every column
    assert unconfirmed_columns(ws, "H1") == []
    entry = entry_of(ws, "H1")
    assert "timing_unconfirmed" not in entry
    assert UNCONFIRMED_FORK not in [f["name"] for f in entry["forks"]]


def test_a_before_answer_on_a_column_the_diagram_leaves_out_stays_unconfirmed(at_timing):
    ctx, ws = at_timing
    relate(ws, "AISelect")
    words = {**world.timing_reply(ws)[3], "AISelect": "before"}  # the plan leaves it out
    asked(ctx, ws, ("researcher", ANSWER, "", words))
    assert unconfirmed_columns(ws, "H1") == ["AISelect"]
    assert entry_of(ws, "H1")["timing_confirmed"] is False
    assert any(
        "placed AISelect before" in x["decision"] for x in entry_of(ws, "H1")["code_decided"]
    )


def left_out_column(ws):
    """A wide-set column that the planned set of H1 does not hold: H1 is causal, so its diagram
    decides the set and may leave a default column out."""
    program = mapping(ws, "programs")["H1"]
    planned = set(program["covariates"])
    return next(c for c in adjustment.wide_set(ws, program) if c not in planned)


def test_a_column_the_timeline_confirms_after_the_exposure_gets_no_fork(at_timing):
    ctx, ws = at_timing
    column = left_out_column(ws)
    relate(ws, column)
    # positive control: while the timeline leaves it open the column is one a verdict can flip on
    assert column in unconfirmed_columns(ws, "H1")
    world.place_tier(ws, column, "after")
    assert column not in adjustment.wide_set(ws, mapping(ws, "programs")["H1"])
    assert column not in unconfirmed_columns(ws, "H1")
    asked(ctx, ws)
    assert f"timing_{column}" not in fork_names(ws, "H1")
