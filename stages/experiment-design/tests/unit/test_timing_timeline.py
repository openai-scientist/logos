"""confirm_timing on a snapshot with a timeline: the question asks the open orders of exposure and
outcome and the columns that matter, shows a passage only when one backs a proposed tier, and only
the researcher's answer settles an order. An order nobody confirms holds the claim at an
association.

The timeline is written by hand into a workspace filled up to the question."""

import re

import pytest
from logos_contract.handoff_dataset import Claim, ClaimEvidence, Timeline
from logos_engine.harness import Actor

from logos_experiment_design import covariates, items, timing
from logos_experiment_design.plan import assemble
from logos_experiment_design.report.render import render_sap
from logos_experiment_design.review import reviewed
from logos_experiment_design.timing import (
    ASSOCIATION,
    CAUSAL,
    CEILING_WORDS,
    claim_ceiling,
    open_orders,
    unconfirmed_fork,
)
from logos_experiment_design.tools.dag import dag_issues
from logos_experiment_design.tools.timing import ANSWER
from logos_experiment_design.workspace import (
    dataset_timeline,
    dated_before,
    hypothesis_of,
    mapping,
    put,
    timeline_of,
)
from tests.support import world
from tests.support.world import call

ORDER = "RemoteWork before JobSat"
AI_ORDER = "AISelect before JobSat"
CONFIRMED_BY_CODEBOOK = {
    "WorkExp": "background",
    "OrgSize": "background",
    "Age": "background",
    "EdLevel": "background",
    "Country": "background",
    "RemoteWork": "work",
    "ConvertedCompYearly": "result",
}
PASSAGE = ClaimEvidence(quote="asked at the end of the survey", locator="codebook, page 2")
HOLDING = ("measurement", "sample_strength", "missing", "positivity", "cluster")


def _confirmed(tier: str) -> Claim:
    return Claim(
        value=tier,
        source="codebook",
        status="confirmed",
        evidence=ClaimEvidence(quote="fixed at intake", locator="codebook, page 1"),
    )


def _pair(exposure: str, outcome: str) -> dict:
    checks = {name: {"status": "ok"} for name in HOLDING}
    return {"exposure": exposure, "outcome": outcome, "claim_ceiling": "causal", **checks}


def with_timeline(ws, **changed: Claim) -> None:
    """Give the snapshot a timeline that places the background and leaves AISelect open."""
    columns = {
        **{name: _confirmed(tier) for name, tier in CONFIRMED_BY_CODEBOOK.items()},
        "JobSat": Claim(value="result", source="model", status="proposed"),
        "AISelect": Claim(source="model", status="unknown"),
        **changed,
    }
    timeline = Timeline(tiers=["background", "work", "result"], columns=columns)
    pairs = [
        _pair("RemoteWork", "JobSat"),
        _pair("RemoteWork", "ConvertedCompYearly"),
        _pair("AISelect", "JobSat"),
    ]
    snapshot = {
        **ws.get("snapshot"),
        "timeline": timeline.model_dump(mode="json"),
        "pair_fitness": pairs,
    }
    put(ws, "snapshot", snapshot, Actor.code)


def relate(ws) -> None:
    """Make the screen find AISelect related to the exposure of both adjusting hypotheses."""
    for hid in ("H1", "H2"):
        record = covariates.record_of(ws, hid)
        record["tested"]["AISelect"] = 1e-6
        put(ws, covariates.DEFAULTS, {**mapping(ws, covariates.DEFAULTS), hid: record})


def reply(ctx, ws, words: dict[str, str]):
    ctx.reply = ("researcher", ANSWER, "", words)
    return call(ctx, ws, "confirm_timing")


def question(ctx) -> str:
    return next(q for q in ctx.asked if "Expert view:" in q)


@pytest.fixture
def filled():
    return world.filled("timing")


@pytest.fixture
def timed(filled):
    ctx, ws = filled
    with_timeline(ws)
    return ctx, ws


def test_open_orders_come_first_then_only_the_columns_that_matter(timed):
    ctx, ws = timed
    relate(ws)
    reply(ctx, ws, {})
    assert ws.get("timing")["asked"] == [AI_ORDER, ORDER, "AISelect"]
    text = question(ctx)
    assert not re.search(r"^- (WorkExp|OrgSize|Age|EdLevel|Country)\b", text, re.MULTILINE)
    # the timeline orders this pair, so it is not asked
    assert "RemoteWork before ConvertedCompYearly" not in text


def test_a_column_the_screen_found_unrelated_is_not_asked(timed):
    ctx, ws = timed
    reply(ctx, ws, {})
    assert ws.get("timing")["asked"] == [AI_ORDER, ORDER]


def test_the_order_is_asked_when_no_hypothesis_adjusts(timed):
    ctx, ws = timed
    programs = {h: {**p, "family": "anova"} for h, p in mapping(ws, "programs").items()}
    put(ws, "programs", programs)
    assert reply(ctx, ws, {ORDER: "before"})["status"] == "researcher"
    assert ws.get("timing")["asked"] == [AI_ORDER, ORDER]


def test_the_question_stays_sealed_and_says_what_an_open_order_costs(timed):
    ctx, ws = timed
    reply(ctx, ws, {})
    assert question(ctx) in ctx.sealed
    assert "If nobody confirms this order, the claim stands as an association" in question(ctx)


def test_a_snapshot_with_no_pairs_still_holds_an_unconfirmed_order_at_an_association(filled):
    _, ws = filled
    assert not ws.get("snapshot").get("pair_fitness")
    assert claim_ceiling(ws, "H1") is None  # a confirmed order has nothing to lower
    world.open_timeline(ws, "RemoteWork")
    assert claim_ceiling(ws, "H1") == ASSOCIATION


def test_a_not_knowing_holds_the_claim_at_an_association_and_adds_the_fork(timed):
    ctx, ws = timed
    relate(ws)
    reply(ctx, ws, {ORDER: "unknown", AI_ORDER: "unknown", "AISelect": "unknown"})
    assert claim_ceiling(ws, "H1") == ASSOCIATION
    entry = assemble(ws).robustness["H1"]
    assert entry["claim_ceiling"] == ASSOCIATION
    # one column left: its own fork would equal the wide comparison, so the set fork carries it
    fork = next(f for f in entry["forks"] if f["name"] == "timing_unconfirmed_set")
    assert "AISelect" in fork["program"]["covariates"]
    assert CEILING_WORDS[ASSOCIATION] in render_sap(assemble(ws))
    assert any(line["kind"] == "order" for line in entry["code_decided"])


def test_the_plan_computes_each_comparison_set_once(timed):
    from logos_experiment_design import adjustment

    ctx, ws = timed
    relate(ws)
    reply(ctx, ws, {ORDER: "unknown", AI_ORDER: "unknown", "AISelect": "unknown"})

    def sets(forks):
        return [sorted(f["program"].covariates) for f in forks if f.get(adjustment.COMPARISON)]

    # positive control: the wide comparison and the fork of the unconfirmed columns are one set
    apart = sets([*adjustment.code_forks(ws, "H1"), *timing.timing_forks(ws, "H1")])
    assert len(apart) > len({tuple(s) for s in apart})
    planned = sets(timing.code_forks(ws, "H1"))
    assert len(planned) == len({tuple(s) for s in planned})
    names = {f["name"] for f in assemble(ws).robustness["H1"]["forks"]}
    assert "timing_unconfirmed_set" in names and adjustment.WIDE_ADJUSTMENT not in names


def test_the_researchers_answer_alone_makes_the_order_true(timed):
    ctx, ws = timed
    relate(ws)
    assert not timeline_of(ws).precedes("RemoteWork", "JobSat")
    reply(ctx, ws, {ORDER: "before", AI_ORDER: "before", "AISelect": "changed"})
    assert timeline_of(ws).precedes("RemoteWork", "JobSat")
    assert not dataset_timeline(ws).precedes("RemoteWork", "JobSat")
    assert claim_ceiling(ws, "H1") == CAUSAL


def test_an_answer_that_is_not_the_researchers_settles_no_order(timed):
    ctx, ws = timed
    ctx.reply = ("agent", "decline", "")
    call(ctx, ws, "confirm_timing")
    assert not timeline_of(ws).precedes("RemoteWork", "JobSat")
    assert claim_ceiling(ws, "H1") == ASSOCIATION


def test_a_changed_answer_on_the_order_holds_the_claim_at_an_association(timed):
    ctx, ws = timed
    reply(ctx, ws, {ORDER: "changed"})
    assert not timeline_of(ws).precedes("RemoteWork", "JobSat")
    assert claim_ceiling(ws, "H1") == ASSOCIATION


def test_a_column_placed_before_the_exposure_joins_the_set_and_counts_as_before(timed):
    ctx, ws = timed
    relate(ws)
    reply(ctx, ws, {"AISelect": "before"})
    assert "AISelect" in mapping(ws, "programs")["H2"]["covariates"]
    assert dated_before(timeline_of(ws), "AISelect", ["RemoteWork"])
    assert "AISelect" in timing.settled(ws, "H2")


def test_a_proposed_tier_with_a_passage_shows_it_and_stays_unconfirmed(filled):
    ctx, ws = filled
    proposed = Claim(value="result", source="model", status="proposed", evidence=PASSAGE)
    with_timeline(ws, JobSat=proposed)
    reply(ctx, ws, {ORDER: "unknown"})
    text = question(ctx)
    assert '"asked at the end of the survey"' in text and "codebook, page 2" in text
    assert "suggests the tier result" in text
    assert not timeline_of(ws).precedes("RemoteWork", "JobSat")


def test_a_proposed_tier_without_a_passage_gives_no_hint(timed):
    ctx, ws = timed
    reply(ctx, ws, {})
    assert "suggests the tier" not in question(ctx) and " says: " not in question(ctx)


def test_a_tier_a_model_proposed_puts_no_column_in_the_default_set(filled):
    _, ws = filled
    with_timeline(ws, AISelect=Claim(value="background", source="model", status="proposed"))
    eligible = covariates._eligible(ws, hypothesis_of(ws, "H1"), True)
    assert "WorkExp" in eligible and "AISelect" not in eligible
    # positive control: the same tier, confirmed, puts it there
    with_timeline(ws, AISelect=_confirmed("background"))
    assert "AISelect" in covariates._eligible(ws, hypothesis_of(ws, "H1"), True)


def test_the_diagram_states_an_open_time_zero_until_the_researcher_settles_it(filled):
    ctx, ws = filled
    with_timeline(ws)
    reply(ctx, ws, {ORDER: "unknown"})
    kinds = [x["kind"] for x in mapping(ws, "dags")["H1"]["limitations"]]
    assert "time_zero_not_shown" in kinds


def test_an_answered_order_takes_the_open_time_zero_out_of_the_diagram(filled):
    ctx, ws = filled
    with_timeline(ws)
    reply(ctx, ws, {ORDER: "before"})
    kinds = [x["kind"] for x in mapping(ws, "dags")["H1"]["limitations"]]
    assert "time_zero_not_shown" not in kinds


def test_the_reviewer_reads_the_status_of_the_exposure_not_a_guessed_label(filled):
    ctx, ws = filled
    with_timeline(ws, RemoteWork=Claim(value="work", source="model", status="proposed"))
    before = reviewed(ws)["time_zero"]["H1"]
    assert before["exposure_time_status"] == "proposed"
    assert "exposure_time_axis" not in before
    reply(ctx, ws, {ORDER: "before"})
    assert reviewed(ws)["time_zero"]["H1"]["exposure_time_status"] == "confirmed"


def _diagram(ws, hid: str = "H1", **changes) -> dict:
    """The arguments of set_dag that draw the stored diagram of ``hid`` again, with ``changes``."""
    dag = mapping(ws, "dags")[hid]
    keys = ("nodes", "edges", "adjustment_set", "residual_confounders")
    return {"hypothesis_id": hid, **{k: dag[k] for k in keys}, **changes}


def _with_node(args: dict, name: str, **changes) -> dict:
    return {**args, "nodes": [*args["nodes"], {"name": name, "measured": True}], **changes}


def test_a_column_the_timeline_does_not_place_is_refused_from_the_adjustment_set(timed):
    ctx, ws = timed
    args = _diagram(ws)
    bigger = _with_node(args, "AISelect", adjustment_set=[*args["adjustment_set"], "AISelect"])
    answer = call(ctx, ws, "set_dag", **bigger)
    assert "AISelect" in answer["error"]
    assert "AISelect" not in mapping(ws, "dags")["H1"]["adjustment_set"]


def test_an_adjustment_set_the_timeline_places_is_accepted(timed):
    ctx, ws = timed
    assert call(ctx, ws, "set_dag", **_diagram(ws))["ok"] is True


def test_a_researchers_answer_lets_the_column_into_the_adjustment_set(timed):
    ctx, ws = timed
    relate(ws)
    reply(ctx, ws, {ORDER: "before", AI_ORDER: "before", "AISelect": "before"})
    args = _diagram(ws)
    bigger = _with_node(args, "AISelect", adjustment_set=[*args["adjustment_set"], "AISelect"])
    assert call(ctx, ws, "set_dag", **bigger)["ok"] is True


def test_a_confounder_is_barred_only_against_the_exposure_of_its_own_hypothesis(timed):
    ctx, ws = timed
    # WorkExp comes before RemoteWork, the exposure of H1; AISelect, the exposure of another
    # hypothesis with the same outcome, is on no tier
    answer = call(ctx, ws, "set_dag", **_diagram(ws, barred_confounders=["WorkExp"]))
    assert "WorkExp may adjust" in answer["error"]


def test_a_column_the_timeline_does_not_place_stays_barred(timed):
    ctx, ws = timed
    base = _diagram(ws)
    edges = [*base["edges"], ["AISelect", "RemoteWork"], ["AISelect", "JobSat"]]
    args = _with_node(base, "AISelect", edges=edges, barred_confounders=["AISelect"])
    assert "AISelect" in call(ctx, ws, "set_dag", **args)["barred_confounders"]


@pytest.fixture
def held(filled):
    """A timeline that leaves AISelect open, and the program of H2 adjusting for it."""
    ctx, ws = filled
    with_timeline(ws)
    relate(ws)
    program = mapping(ws, "programs")["H2"]
    put(
        ws,
        "programs",
        {
            **mapping(ws, "programs"),
            "H2": {**program, "covariates": [*program["covariates"], "AISelect"]},
        },
    )
    return ctx, ws


def _decided(ws, hid: str, column: str) -> list[dict]:
    """The lines the plan prints about ``column`` for ``hid``, as they read now."""
    return [line for line in timing.decided_by_code(ws, hid) if line["column"] == column]


def test_a_changed_answer_takes_a_planned_column_out_of_the_set(held):
    ctx, ws = held
    reply(ctx, ws, {ORDER: "before", AI_ORDER: "before", "AISelect": "changed"})
    assert "AISelect" not in mapping(ws, "programs")["H2"]["covariates"]
    assert ws.get("timing")["removed"]["H2"] == ["AISelect"]
    assert ws.get("timing")["answers"]["AISelect"]["choice"] == "alternative"


def test_a_before_answer_on_a_planned_column_keeps_it_and_says_nothing_false(filled):
    ctx, ws = filled
    with_timeline(ws)
    # only H2 lists the column and holds it, so the recorded choice is about H2 alone
    record = covariates.record_of(ws, "H2")
    record["tested"]["AISelect"] = 1e-6
    put(ws, covariates.DEFAULTS, {**mapping(ws, covariates.DEFAULTS), "H2": record}, Actor.code)
    program = mapping(ws, "programs")["H2"]
    held_too = {**program, "covariates": [*program["covariates"], "AISelect"]}
    put(ws, "programs", {**mapping(ws, "programs"), "H2": held_too})
    assert "AISelect" in mapping(ws, "programs")["H2"]["covariates"]
    reply(ctx, ws, {ORDER: "before", AI_ORDER: "before", "AISelect": "before"})
    stored = ws.get("timing")
    assert stored["answers"]["AISelect"]["choice"] == "agree"
    assert stored["removed"] == {} and stored["added"] == {}
    assert "AISelect" in mapping(ws, "programs")["H2"]["covariates"]
    assert "AISelect" in timing.settled(ws, "H2")
    assert not _decided(ws, "H2", "AISelect")


def _barred_diagram(ctx, ws) -> None:
    base = _diagram(ws)
    edges = [*base["edges"], ["AISelect", "RemoteWork"], ["AISelect", "JobSat"]]
    args = _with_node(base, "AISelect", edges=edges, barred_confounders=["AISelect"])
    assert call(ctx, ws, "set_dag", **args)["ok"] is True


def test_a_before_answer_on_a_node_of_the_diagram_does_not_say_it_has_no_node(held):
    ctx, ws = held
    _barred_diagram(ctx, ws)
    reply(ctx, ws, {ORDER: "before", AI_ORDER: "before", "AISelect": "before"})
    assert not [ln for ln in _decided(ws, "H1", "AISelect") if "has no node" in ln["reason"]]
    # the node is drawn but the set leaves it out, so the answer is not matched yet
    assert "AISelect" not in timing.settled(ws, "H1")
    # the column may adjust now, so the diagram that bars it is drawn again before the lock
    assert dag_issues(ws, "H1", mapping(ws, "dags")["H1"])


def test_a_before_answer_on_a_column_the_diagram_lacks_says_so(held):
    ctx, ws = held
    reply(ctx, ws, {ORDER: "before", AI_ORDER: "before", "AISelect": "before"})
    diagram = [line for line in _decided(ws, "H1", "AISelect") if line["kind"] == "diagram"]
    assert diagram and not _decided(ws, "H2", "AISelect")
    assert "has no node for the column" in diagram[0]["reason"]


def _draw_in(ctx, ws, name: str = "AISelect") -> None:
    """The agent draws ``name`` into the adjustment set of H1, and its program follows."""
    base = _diagram(ws)
    if not any(node["name"] == name for node in base["nodes"]):
        edges = [*base["edges"], [name, "RemoteWork"], [name, "JobSat"]]
        base = _with_node(base, name, edges=edges)
    assert call(ctx, ws, "set_dag", **{**base, "adjustment_set": [*base["adjustment_set"], name]})[
        "ok"
    ]
    programs = {**mapping(ws, "programs")}
    programs["H1"] = {**programs["H1"], "covariates": [*programs["H1"]["covariates"], name]}
    put(ws, "programs", programs)


def test_a_before_answer_on_a_node_left_out_of_the_set_stays_open_until_it_is_drawn_in(held):
    ctx, ws = held
    _barred_diagram(ctx, ws)
    reply(ctx, ws, {ORDER: "before", AI_ORDER: "before", "AISelect": "before"})
    assert claim_ceiling(ws, "H1") == ASSOCIATION
    assert timing.timing_of(ws, "H1") == (False, "not_confirmed")
    assert "AISelect" in unconfirmed_fork(ws, "H1")[0]["program"].covariates
    entry = assemble(ws).robustness["H1"]
    line = next(x for x in entry["code_decided"] if x["column"] == "AISelect")
    assert "placed AISelect before" in line["decision"]
    assert "does not adjust" in line["decision"]
    # positive control: the same answer matches once the diagram holds the column
    _draw_in(ctx, ws)
    assert claim_ceiling(ws, "H1") == CAUSAL
    assert timing.timing_of(ws, "H1") == (True, "researcher")
    assert unconfirmed_fork(ws, "H1") == []
    assert not _decided(ws, "H1", "AISelect")


def test_a_changed_answer_reopens_when_the_column_comes_back_into_the_set(held):
    ctx, ws = held
    reply(ctx, ws, {ORDER: "before", AI_ORDER: "before", "AISelect": "changed"})
    assert claim_ceiling(ws, "H2") == CAUSAL  # positive control: out of the set, the answer holds
    programs = {**mapping(ws, "programs")}
    programs["H2"] = {**programs["H2"], "covariates": [*programs["H2"]["covariates"], "AISelect"]}
    put(ws, "programs", programs)
    assert claim_ceiling(ws, "H2") == ASSOCIATION
    assert timing.timing_of(ws, "H2") == (False, "not_confirmed")
    assert "timing_AISelect" in [f["name"] for f in timing.timing_forks(ws, "H2")]
    assert "still adjusts" in _decided(ws, "H2", "AISelect")[0]["decision"]
    assert ws.get("timing")["words"]["H2"]["AISelect"] == "changed"  # the answer stays as given


def test_a_line_that_says_the_diagram_has_no_node_goes_once_the_column_is_drawn_in(timed):
    ctx, ws = timed
    relate(ws)
    reply(ctx, ws, {ORDER: "before", AI_ORDER: "before", "AISelect": "before"})
    assert any("has no node" in line["reason"] for line in _decided(ws, "H1", "AISelect"))
    _draw_in(ctx, ws)
    assert not _decided(ws, "H1", "AISelect")
    assert "has no node" not in render_sap(assemble(ws))


def test_a_changed_answer_on_a_cause_the_diagram_draws_makes_it_drawn_again(held):
    ctx, ws = held
    _barred_diagram(ctx, ws)
    assert not dag_issues(ws, "H1", mapping(ws, "dags")["H1"])
    reply(ctx, ws, {ORDER: "before", AI_ORDER: "before", "AISelect": "changed"})
    problems = dag_issues(ws, "H1", mapping(ws, "dags")["H1"])
    assert problems and "AISelect" in problems[0] and "set_dag" in problems[0]


def test_a_snapshot_without_a_timeline_orders_nothing(filled):
    _, ws = filled
    # positive control: on the published timeline the order is read
    assert timeline_of(ws).precedes("WorkExp", "RemoteWork")
    assert open_orders(ws) == []
    snapshot = {k: v for k, v in ws.get("snapshot").items() if k != "timeline"}
    put(ws, "snapshot", snapshot, Actor.code)
    assert not timeline_of(ws).precedes("WorkExp", "RemoteWork")
    assert [r.column for r in open_orders(ws)] == [
        AI_ORDER,
        "RemoteWork before ConvertedCompYearly",
        ORDER,
    ]


def _late(ws, hid: str, name: str = "AISelect") -> None:
    """The screen found ``name`` related to the exposure of ``hid`` and the timeline does not place
    it: the record lists it as a column the plan does not adjust for."""
    record = covariates.record_of(ws, hid)
    record["not_before"] = [name]
    put(ws, covariates.DEFAULTS, {**mapping(ws, covariates.DEFAULTS), hid: record}, Actor.code)


def _says_unadjusted(ws, hid: str) -> list[str]:
    texts = [*covariates.not_before_problems(ws, hid), *covariates.limitation_texts(ws, hid)]
    return [t for t in texts if "AISelect" in t and "does not adjust for it" in t]


def test_a_before_answer_takes_the_unadjusted_note_away(timed):
    ctx, ws = timed
    relate(ws)
    _late(ws, "H2")
    assert _says_unadjusted(ws, "H2")  # before the answer the note is true
    reply(ctx, ws, {ORDER: "before", AI_ORDER: "before", "AISelect": "before"})
    assert "AISelect" in mapping(ws, "programs")["H2"]["covariates"]
    assert not _says_unadjusted(ws, "H2")


def test_an_unknown_answer_keeps_the_unadjusted_note(timed):
    ctx, ws = timed
    relate(ws)
    _late(ws, "H2")
    reply(ctx, ws, {ORDER: "before", AI_ORDER: "before", "AISelect": "unknown"})
    assert "AISelect" not in mapping(ws, "programs")["H2"]["covariates"]
    assert _says_unadjusted(ws, "H2")


def _unadjusting(ws, hid: str = "H2") -> None:
    """The timeline leaves the default of ``hid`` empty, and the agent picks mean_difference."""
    world.clear_default(ws, hid)
    programs = {**mapping(ws, "programs")}
    programs[hid] = {**programs[hid], "family": "mean_difference", "covariates": []}
    put(ws, "programs", programs)


def test_a_family_that_cannot_adjust_does_not_escape_a_related_unplaced_column(timed):
    _, ws = timed
    relate(ws)
    _unadjusting(ws)
    result = items.check_adjustment(ws)
    assert not result.ok and "H2:" in result.reason and "adjusts" in result.reason


def test_without_a_related_unplaced_column_the_family_may_stay_unadjusting(timed):
    _, ws = timed
    _unadjusting(ws)
    assert "H2:" not in items.check_adjustment(ws).reason


def test_code_makes_no_unconfirmed_fork_for_a_family_that_cannot_adjust(timed):
    _, ws = timed
    relate(ws)
    adjusting = unconfirmed_fork(ws, "H2")
    assert adjusting and "AISelect" in adjusting[0]["program"].covariates
    _unadjusting(ws)
    assert unconfirmed_fork(ws, "H2") == []


def test_a_diagram_that_draws_a_changed_column_as_a_cause_is_refused_when_drawn_again(held):
    ctx, ws = held
    _barred_diagram(ctx, ws)
    reply(ctx, ws, {ORDER: "before", AI_ORDER: "before", "AISelect": "changed"})
    again = {**_diagram(ws), "barred_confounders": ["AISelect"]}
    answer = call(ctx, ws, "set_dag", **again)
    assert "AISelect" in answer["error"] and "cause of RemoteWork" in answer["error"]
    assert "AISelect" in items.check_adjustment(ws).reason
    # positive control: the same diagram without that edge is accepted
    kept = [e for e in again["edges"] if e != ["AISelect", "RemoteWork"]]
    assert call(ctx, ws, "set_dag", **{**_diagram(ws), "edges": kept})["ok"] is True


def test_a_diagram_that_draws_the_exposure_as_a_cause_of_a_before_column_is_refused(held):
    ctx, ws = held
    reply(ctx, ws, {ORDER: "before", AI_ORDER: "before", "AISelect": "before"})
    base = _diagram(ws)
    edges = [*base["edges"], ["RemoteWork", "AISelect"], ["AISelect", "JobSat"]]
    answer = call(ctx, ws, "set_dag", **_with_node(base, "AISelect", edges=edges))
    assert "AISelect" in answer["error"] and "before" in answer["error"]
    # positive control: the answer permits the column as a cause of the exposure
    edges = [*base["edges"], ["AISelect", "RemoteWork"], ["AISelect", "JobSat"]]
    args = _with_node(base, "AISelect", edges=edges)
    assert call(
        ctx, ws, "set_dag", **{**args, "adjustment_set": [*base["adjustment_set"], "AISelect"]}
    )["ok"]


def test_a_recorded_answer_binds_the_diagram_on_a_column_the_timeline_leaves_open(filled):
    ctx, ws = filled
    world.open_timeline(ws, "Country")
    ctx.reply = ("researcher", ANSWER, "", {"Country": "changed"})
    call(ctx, ws, "confirm_timing")
    problems = dag_issues(ws, "H1", mapping(ws, "dags")["H1"])
    assert problems and "could have changed Country" in problems[0]


def test_the_timing_question_waits_for_a_family_that_adjusts(timed):
    ctx, ws = timed
    relate(ws)
    _unadjusting(ws)
    answer = call(ctx, ws, "confirm_timing")
    assert "H2" in answer["error"] and "mean_difference" in answer["error"]
    assert ws.get("timing") is None
    # positive control: with a family that adjusts the same question is put and the column listed
    programs = {**mapping(ws, "programs")}
    programs["H2"] = {**programs["H2"], "family": "linear_regression"}
    put(ws, "programs", programs)
    assert reply(ctx, ws, {ORDER: "before", AI_ORDER: "before", "AISelect": "before"})["ok"]
    assert "AISelect" in ws.get("timing")["asked"]


def _no_causal_claim(ws) -> None:
    """No hypothesis is causal and none has a covariate, so the item of the adjustment has nothing
    of its own to check."""
    for hid in ("H1", "H2", "H3"):
        world.clear_default(ws, hid)
    rows = [{**h, "claim_type": "association", "covariates": []} for h in ws.get("hypotheses")]
    put(ws, "hypotheses", rows, Actor.code)


def test_a_set_with_no_causal_claim_still_passes_through_the_family_gate(timed):
    _, ws = timed
    relate(ws)
    _unadjusting(ws)
    _no_causal_claim(ws)
    result = items.check_adjustment(ws)
    assert not result.ok and "H2:" in result.reason and "adjusts" in result.reason


def test_a_set_with_no_causal_claim_and_no_related_column_needs_no_check(timed):
    _, ws = timed
    _unadjusting(ws)
    _no_causal_claim(ws)
    assert items.check_adjustment(ws).not_applicable


def _many_level_exposure(ws) -> None:
    """H3 compares the levels of AISelect with anova; the timeline does not place WorkExp, which
    the screen found related to AISelect."""
    with_timeline(ws, WorkExp=Claim(source="model", status="unknown"))
    record = covariates.record_of(ws, "H3")
    record["tested"]["WorkExp"] = 1e-6
    put(ws, covariates.DEFAULTS, {**mapping(ws, covariates.DEFAULTS), "H3": record}, Actor.code)


def test_an_exposure_with_many_levels_passes_the_gate_and_the_plan_says_so(filled):
    _, ws = filled
    _many_level_exposure(ws)
    assert "WorkExp" in timing.impact_of(ws, "H3")  # positive control: the column does matter
    assert not timing.adjusting_family_fits(ws, "H3")
    assert "H3:" not in items.check_adjustment(ws).reason
    (note,) = timing.unadjusted_notes(ws, "H3")
    assert "WorkExp" in note and "anova" in note and "association" in note


def test_a_family_that_adjusts_fits_a_two_level_exposure_so_the_gate_holds(filled):
    _, ws = filled
    with_timeline(ws)
    assert timing.adjusting_family_fits(ws, "H2")
    assert timing.unadjusted_notes(ws, "H2") == []  # a family that adjusts needs no note


def _names_confounder(ws, name: str) -> None:
    """The hypothesis H1 names ``name`` as a confounder."""
    rows = [
        {**h, "confounders": [{"name": name}]} if h["id"] == "H1" else h
        for h in ws.get("hypotheses")
    ]
    put(ws, "hypotheses", rows, Actor.code)


def test_a_named_confounder_the_exposure_could_have_changed_stops_binding_the_diagram(held):
    ctx, ws = held
    _barred_diagram(ctx, ws)
    _names_confounder(ws, "AI select")  # matched in letters and digits, as the diagram check does
    base = _diagram(ws)
    out = {**base, "edges": [e for e in base["edges"] if e != ["AISelect", "RemoteWork"]]}
    # positive control: before the answer the hypothesis demands a path into the exposure
    assert "a path into 'RemoteWork'" in call(ctx, ws, "set_dag", **out)["error"]
    reply(ctx, ws, {ORDER: "before", AI_ORDER: "before", "AISelect": "changed"})
    answer = call(ctx, ws, "set_dag", **out)
    assert answer["ok"] is True
    assert any("AI select" in text and "researcher" in text for text in answer["limitations"])
    assert not dag_issues(ws, "H1", mapping(ws, "dags")["H1"])


def test_an_answer_under_one_hypothesis_binds_the_diagram_of_another_on_that_exposure(held):
    ctx, ws = held
    record = covariates.record_of(ws, "H1")
    del record["tested"]["AISelect"]
    put(ws, covariates.DEFAULTS, {**mapping(ws, covariates.DEFAULTS), "H1": record})
    reply(ctx, ws, {ORDER: "before", AI_ORDER: "before", "AISelect": "changed"})
    stored = ws.get("timing")
    assert "AISelect" in stored["words"]["H2"] and "AISelect" not in stored["words"].get("H1", {})
    base = _diagram(ws)
    edges = [*base["edges"], ["AISelect", "RemoteWork"], ["AISelect", "JobSat"]]
    drawn = _with_node(base, "AISelect", edges=edges, barred_confounders=["AISelect"])
    assert "could have changed AISelect" in call(ctx, ws, "set_dag", **drawn)["error"]
    # positive control: the same answer under a hypothesis of another exposure does not reach it
    put(ws, "timing", {**stored, "words": {"H3": stored["words"]["H2"]}}, Actor.code)
    assert call(ctx, ws, "set_dag", **drawn)["ok"] is True


def test_the_line_names_no_comparison_when_the_plan_has_none_for_the_column(held):
    ctx, ws = held
    _barred_diagram(ctx, ws)
    reply(ctx, ws, {ORDER: "before", AI_ORDER: "before", "AISelect": "before"})
    assert "timing_AISelect" not in [f["name"] for f in timing.timing_forks(ws, "H1")]
    (line,) = _decided(ws, "H1", "AISelect")
    assert "added the comparison" not in line["decision"]
    assert "no separate comparison" in line["decision"]


def test_the_line_names_the_comparison_when_the_plan_has_it(held):
    ctx, ws = held
    reply(ctx, ws, {ORDER: "before", AI_ORDER: "before", "AISelect": "changed"})
    programs = {**mapping(ws, "programs")}
    programs["H2"] = {**programs["H2"], "covariates": [*programs["H2"]["covariates"], "AISelect"]}
    put(ws, "programs", programs)
    assert "timing_AISelect" in [f["name"] for f in timing.timing_forks(ws, "H2")]
    assert "added the comparison timing_AISelect" in _decided(ws, "H2", "AISelect")[0]["decision"]


def test_a_kept_line_says_where_the_plan_of_each_hypothesis_holds_the_column_now(held):
    ctx, ws = held
    reply(ctx, ws, {ORDER: "before", AI_ORDER: "before", "AISelect": "unknown"})
    assert "Kept AISelect in the planned set" in _decided(ws, "H2", "AISelect")[0]["decision"]
    assert "Kept AISelect out of the planned set" in _decided(ws, "H1", "AISelect")[0]["decision"]
    programs = {**mapping(ws, "programs")}
    kept = [c for c in programs["H2"]["covariates"] if c != "AISelect"]
    put(ws, "programs", {**programs, "H2": {**programs["H2"], "covariates": kept}})
    assert "Kept AISelect out of the planned set" in _decided(ws, "H2", "AISelect")[0]["decision"]


def test_a_changed_column_that_reaches_the_exposure_through_a_node_is_refused(held):
    ctx, ws = held
    reply(ctx, ws, {ORDER: "before", AI_ORDER: "before", "AISelect": "changed"})
    base = _diagram(ws)
    assert ["WorkExp", "RemoteWork"] in base["edges"]
    chain = _with_node(base, "AISelect", edges=[*base["edges"], ["AISelect", "WorkExp"]])
    answer = call(ctx, ws, "set_dag", **chain)
    assert "AISelect -> WorkExp -> RemoteWork" in answer["error"]
    assert "take that edge out" not in answer["error"]
    # positive control: the same two nodes joined the other way draw no path into the exposure
    apart = _with_node(base, "AISelect", edges=[*base["edges"], ["WorkExp", "AISelect"]])
    assert call(ctx, ws, "set_dag", **apart)["ok"] is True


def test_a_before_column_the_exposure_reaches_through_a_node_is_refused(held):
    ctx, ws = held
    reply(ctx, ws, {ORDER: "before", AI_ORDER: "before", "AISelect": "before"})
    base = _diagram(ws)
    hidden = {"name": "Mid", "measured": False}
    args = {**base, "nodes": [*base["nodes"], {"name": "AISelect", "measured": True}, hidden]}
    onward = [*base["edges"], ["RemoteWork", "Mid"], ["Mid", "AISelect"]]
    answer = call(ctx, ws, "set_dag", **{**args, "edges": onward})
    assert "RemoteWork -> Mid -> AISelect" in answer["error"] and "before" in answer["error"]
    # positive control: the column as a cause of the exposure, through the same node, is allowed
    back = [*base["edges"], ["AISelect", "Mid"], ["Mid", "RemoteWork"]]
    assert call(ctx, ws, "set_dag", **{**args, "edges": back})["ok"] is True
