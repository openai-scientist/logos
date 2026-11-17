"""The agent carries out the design it reasons its way to in a workbench run: each change is a
choice with a reason that code keeps, applies on every rebuild and shows in the lock question; a
choice that stops holding becomes a gap and is never dropped without a word."""

from __future__ import annotations

from logos_engine.harness import bound_workspace

from logos_experiment_design import programs
from logos_experiment_design.plan import assemble
from logos_experiment_design.report.render import render_sap
from logos_experiment_design.tools import design_tools
from logos_experiment_design.tools.lock import AGENT_CHOICES, plan_words, workbench_question_words
from logos_experiment_design.tools.robustness import qualifying_controls
from logos_experiment_design.workbench import build, choices, state
from tests.support import world
from tests.workbench.test_design import _built, _snapshot

WHO = "Population: developers in US or DE"
WHY_ROWS = "the question is about developers who work in the US or in Germany, not elsewhere"


def _asked_about_us(tmp_path):
    """A workbench run whose question map sets, with the researcher's approval, a population
    through Country."""
    snapshot = _snapshot()
    snapshot["question_map"] = [
        {"column": "Country", "kind": "population", "requirement": WHO, "coverage_by": "researcher"}
    ]
    return _built(tmp_path, snapshot=snapshot)


def _kinds(ws, field):
    return {g["kind"] for g in state.gaps_of(ws) if g["field"] == field}


def _rows(ctx, ws, hid="H1", **change):
    args = {"hypothesis_id": hid, "column": "Country", "levels": ["US", "DE"], "reason": WHY_ROWS}
    return world.call(ctx, ws, "set_population", **{**args, **change})


def test_the_agents_rows_reach_every_computation_and_outlive_a_rebuild(tmp_path):
    ctx, ws, _ = _asked_about_us(tmp_path)
    assert "population_not_filtered" in _kinds(ws, "H1")
    before = ws.get(state.FIRST_ANSWERS)["H1"]
    result = _rows(ctx, ws)
    assert result["ok"], result
    chosen = {"variable": "Country", "levels": ["US", "DE"], "min": None, "max": None}
    program = ws.get("programs")["H1"]
    assert chosen in program["population"]
    assert "Country" in program["covariates"], "two levels kept: Country still varies"
    # the first answer, the twin and the comparison design read the new program
    sha = programs.sha(programs.current(ws, "H1"))
    after = ws.get(state.FIRST_ANSWERS)["H1"]
    assert after["program_sha256"] == sha and ws.get("diagnosis")["H1"]["program_sha256"] == sha
    assert after["n_rows"] == before["n_rows"], "the same exploration rows are read"
    assert after["n_used"] < before["n_used"], "fewer of them enter the estimate"
    assert result["rows"]["kept"] > 0 and result["rows"]["left_out"] > 0
    assert "population_not_filtered" not in _kinds(ws, "H1")
    # an answer of the researcher rebuilds every design: the rows stay
    with bound_workspace(ws):
        build.rebuild_after_timing(ctx, ws)
    assert chosen in ws.get("programs")["H1"]["population"]
    with bound_workspace(ws):
        plan = assemble(ws)
        h1, h2 = (next(h for h in plan.hypotheses if h["id"] == hid) for hid in ("H1", "H2"))
        assert chosen in h1["program"]["population"]
        assert [r for r in h1["population_limitations"] if r.get("why") == "not_filtered"] == []
        # positive control: nobody chose the rows of H2, and the plan says what it speaks for
        assert {"column": "Country", "requirement": WHO, "why": "not_filtered"} in h2[
            "population_limitations"
        ]
        assert chosen not in h2["program"]["population"]
        assert "and no level of it was chosen, so the result speaks for every row" in (
            render_sap(plan)
        )


def test_one_level_kept_takes_the_column_out_of_the_adjustment(tmp_path):
    ctx, ws, _ = _asked_about_us(tmp_path)
    assert "Country" in ws.get("programs")["H1"]["covariates"]
    assert _rows(ctx, ws, levels=["US"])["ok"]
    program = ws.get("programs")["H1"]
    assert {"variable": "Country", "levels": ["US"], "min": None, "max": None} in program[
        "population"
    ]
    assert "Country" not in program["covariates"], "held at one value, it adjusts for nothing"


def test_rows_that_name_no_population_are_refused_with_the_rule(tmp_path):
    ctx, ws, _ = _asked_about_us(tmp_path)
    before = ws.get("programs")["H1"]
    outcome = before["outcome"][0]
    refused = {
        "outcome": _rows(ctx, ws, column=outcome, levels=["1"]),
        "exposure": _rows(ctx, ws, column="RemoteWork", levels=["Remote"]),
        "level": _rows(ctx, ws, levels=["Mars"]),
        "every level": _rows(ctx, ws, levels=["US", "DE", "IN", "BR"]),
        "both kinds": _rows(ctx, ws, min=1.0),
    }
    assert "rows chosen by the outcome decide the result" in refused["outcome"]["error"]
    assert "set_comparison sets the groups" in refused["exposure"]["error"]
    assert "'Mars' is not a level of Country" in refused["level"]["error"]
    assert "they leave no row out" in refused["every level"]["error"]
    assert "not both and not none" in refused["both kinds"]["error"]
    assert ws.get("programs")["H1"] == before and ws.get(state.POPULATION) is None
    # positive control: the rows the question names are taken
    assert _rows(ctx, ws)["ok"]


def test_every_listed_level_is_a_population_when_the_column_has_other_rows(tmp_path):
    """Keeping every level the release lists leaves out the rows with no value and the rows of
    the rare levels it merged, so it names a population (the people who have one of them)."""
    ctx, ws, _ = _asked_about_us(tmp_path)
    every = ["US", "DE", "IN", "BR"]
    # positive control: with no other row, every level keeps the whole table and is refused
    assert "they leave no row out" in _rows(ctx, ws, levels=every)["error"]
    answers = ws.get("release_answers")
    found = [
        key for key, answer in answers.items() if list(answer.get("columns") or {}) == ["Country"]
    ]
    assert found, "the levels of Country were released"
    column = {**answers[found[0]]["columns"]["Country"], "n_missing": 7}
    patched = {**answers[found[0]], "columns": {"Country": column}}
    ws.put("release_answers", {**answers, found[0]: patched}, state.Actor.code)
    result = _rows(ctx, ws, levels=every)
    assert result["ok"], result
    assert result["rows"]["left_out"] == 7
    assert "population_not_filtered" not in _kinds(ws, "H1")


def test_rows_that_stop_holding_become_a_gap_and_come_back_when_they_hold(tmp_path):
    ctx, ws, _ = _asked_about_us(tmp_path)
    assert _rows(ctx, ws)["ok"]
    held = ws.get(state.POPULATION)["H1"]
    # a level the release no longer lists: the design reads every row and the record stays
    broken = {**held, "filter": {"variable": "Country", "levels": ["Atlantis"]}}
    ws.put(state.POPULATION, {"H1": broken}, state.Actor.code)
    hypothesis = next(h for h in ws.get("hypotheses") if h["id"] == "H1")
    with bound_workspace(ws):
        build.rebuild(ctx, ws, hypothesis)
    assert state.CHOICE_NOT_APPLIED in _kinds(ws, "H1.population")
    assert broken["filter"] not in ws.get("programs")["H1"]["population"]
    assert ws.get(state.POPULATION)["H1"] == broken, "the record is kept"
    ws.put(state.POPULATION, {"H1": held}, state.Actor.code)
    with bound_workspace(ws):
        build.rebuild(ctx, ws, hypothesis)
    assert state.CHOICE_NOT_APPLIED not in _kinds(ws, "H1.population")
    assert held["filter"] in ws.get("programs")["H1"]["population"]


def test_the_lock_question_states_the_rows_and_whose_choice_they_are(tmp_path):
    ctx, ws, _ = _asked_about_us(tmp_path)
    assert _rows(ctx, ws)["ok"]
    with bound_workspace(ws):
        plan = plan_words(ws)
        words = workbench_question_words(ws, "")
    assert "  Rows: only Country in US, DE (" in plan and "rows read before the lock kept" in plan
    assert "the agent chose them" in plan
    assert AGENT_CHOICES in words
    assert "H1 rows: only Country in US, DE" in words and WHY_ROWS in words
    # positive control: the rows of H2 nobody chose are every row, said in words
    assert (
        f"Rows: every row of the table. It differs from the question: the question asks about "
        f"{WHO} (Country), and no level of the column was chosen, so no filter keeps them." in plan
    )
    assert "H2 rows:" not in words


def test_the_unset_population_is_named_once_at_the_first_lock(tmp_path):
    from logos_experiment_design.guards import _unasked

    _, ws, _ = _asked_about_us(tmp_path)
    with bound_workspace(ws):
        reminded = _unasked(ws)
    assert "population H1" in reminded and "set_population" in reminded["population H1"]
    assert "speaks for every row" in reminded["population H1"]
    # positive control: a run whose question names no population is not reminded of one
    (tmp_path / "plain").mkdir()
    _, plain, _ = _built(tmp_path / "plain")
    with bound_workspace(plain):
        assert not [name for name in _unasked(plain) if name.startswith("population")]


def _control_column(ws, hid="H1") -> str:
    with bound_workspace(ws):
        found = qualifying_controls(ws, hid)
    assert found, "the fixture has a column that can be a negative control"
    return found[0]


def _fork(ctx, ws, **args):
    """set_fork, whose argument ``name`` is also the first argument of ``world.call``."""
    held = next(t for t in design_tools() if t.tool.name == "set_fork")
    with bound_workspace(ws):
        return held.tool.run(ctx, held.tool.args(**args))


WHY_CONTROL = "the exposure cannot change this column, so a relation there would be a bias"
WHY_FORK = "it shows how much the result rests on adjusting for the country"


def test_a_negative_control_and_an_own_fork_outlive_a_rebuild_and_reach_the_plan(tmp_path):
    ctx, ws, _ = _built(tmp_path)
    column = _control_column(ws)
    control = world.call(
        ctx, ws, "set_negative_control", hypothesis_id="H1", column=column, reason=WHY_CONTROL
    )
    assert control["ok"], control
    kept = [c for c in ws.get("programs")["H1"]["covariates"] if c != "Country"]
    fork = _fork(
        ctx,
        ws,
        hypothesis_id="H1",
        name="no_country",
        change="the same design without Country in the adjustment",
        covariates=kept,
        reason=WHY_FORK,
    )
    assert fork["ok"] and fork["forks"] == ["no_country"], fork
    with bound_workspace(ws):
        build.rebuild_after_timing(ctx, ws)
    entry = ws.get("robustness")["H1"]
    assert entry["negative_control"] == {"variable": column, "reason": WHY_CONTROL}
    assert [f["name"] for f in entry["forks"]] == ["no_country"]
    assert entry["forks"][0]["program"]["covariates"] == kept
    with bound_workspace(ws):
        plan = assemble(ws)
        words = workbench_question_words(ws, "")
    assert plan.robustness["H1"]["negative_control"]["variable"] == column
    names = [f["name"] for f in plan.robustness["H1"]["forks"]]
    assert "no_country" in names and len(names) > 1, "code adds its own designs beside it"
    assert f"H1 negative control: {column}" in words and WHY_CONTROL in words
    assert "H1 comparison design 'no_country'" in words and WHY_FORK in words
    # positive control: a hypothesis nobody chose for keeps code's entry alone
    assert "negative_control" not in ws.get("robustness")["H2"]


def test_a_fork_that_changes_nothing_or_takes_a_code_name_is_refused(tmp_path):
    ctx, ws, _ = _built(tmp_path)
    same = list(ws.get("programs")["H1"]["covariates"])
    args = {"hypothesis_id": "H1", "change": "the same design once more", "reason": WHY_FORK}
    nothing = _fork(ctx, ws, name="same", covariates=same, **args)
    assert "changes nothing against the main program" in nothing["error"]
    reserved = _fork(ctx, ws, name="no_adjustment", covariates=[], **args)
    assert "code adds the forks named" in reserved["error"]
    assert ws.get("robustness")["H1"]["forks"] == []
    # positive control: a design that changes the adjustment is taken
    assert _fork(ctx, ws, name="bare", covariates=[], **args)["ok"]


def test_a_control_that_joins_the_adjustment_becomes_a_gap_and_returns(tmp_path):
    ctx, ws, _ = _built(tmp_path)
    column = _control_column(ws)
    assert world.call(
        ctx, ws, "set_negative_control", hypothesis_id="H1", column=column, reason=WHY_CONTROL
    )["ok"]
    covs = list(ws.get("programs")["H1"]["covariates"])
    hypothesis = next(h for h in ws.get("hypotheses") if h["id"] == "H1")
    # the design comes to adjust for the control column (the record a rebuild reads)
    why = "the design adjusts for the column, so it can no longer be a control of it"
    ws.put(
        state.ADJUSTMENT, {"H1": {"covariates": [*covs, column], "reason": why}}, state.Actor.code
    )
    family = ws.get(state.KEY)["families"]["H1"]
    with bound_workspace(ws):
        build.clear(ws, "H1")
        build.build_hypothesis(ctx, ws, hypothesis, family)
    assert column in ws.get("programs")["H1"]["covariates"]
    assert "negative_control" not in ws.get("robustness")["H1"]
    assert state.CHOICE_NOT_APPLIED in _kinds(ws, "H1.control")
    assert ws.get(state.CONTROL)["H1"]["variable"] == column, "the record is kept"
    # the adjustment goes back: the control applies again with no word from the agent
    ws.put(state.ADJUSTMENT, {}, state.Actor.code)
    with bound_workspace(ws):
        build.clear(ws, "H1")
        build.build_hypothesis(ctx, ws, hypothesis, family)
    assert ws.get("programs")["H1"]["covariates"] == covs
    assert ws.get("robustness")["H1"]["negative_control"]["variable"] == column
    assert state.CHOICE_NOT_APPLIED not in _kinds(ws, "H1.control")


def test_the_robustness_gap_closes_when_each_design_has_a_control_or_a_reason(tmp_path):
    ctx, ws, _ = _built(tmp_path)
    assert "robustness_not_done" in _kinds(ws, "robustness")
    none = "no column of this table is untouched by where people work, so none can be a control"
    for hid in ("H1", "H2"):
        assert world.call(ctx, ws, "set_negative_control", hypothesis_id=hid, reason=none)["ok"]
    assert "robustness_not_done" in _kinds(ws, "robustness"), "H3 has neither"
    assert world.call(ctx, ws, "set_negative_control", hypothesis_id="H3", reason=none)["ok"]
    assert "robustness_not_done" not in _kinds(ws, "robustness")
    assert ws.get("robustness")["H3"]["negative_control"] == {"none_reason": none}
    # positive control: the gap is recorded still and shows again when a design loses its part
    ws.put(
        state.CONTROL, {"H1": {"none_reason": none}, "H2": {"none_reason": none}}, state.Actor.code
    )
    with bound_workspace(ws):
        choices.apply_robustness(ws, "H3")
    assert "robustness_not_done" in _kinds(ws, "robustness")


def test_the_tiers_gap_closes_after_a_lock_and_rehearsal_and_opens_when_a_design_changes(
    tmp_path,
):
    ctx, ws, _ = _built(tmp_path)
    assert "tiers_not_done" in _kinds(ws, "tiers")
    assert world.call(ctx, ws, "lock_covariates")["ok"]
    assert "tiers_not_done" in _kinds(ws, "tiers"), "no rehearsal yet"
    rehearsed = world.call(ctx, ws, "rehearse")
    assert rehearsed["ok"] and set(rehearsed["rehearsed"]) == {"H1", "H2", "H3"}, rehearsed
    assert "tiers_not_done" not in _kinds(ws, "tiers")
    # a design that changes after its rehearsal opens the gap again
    hid = next(hid for hid, p in ws.get("programs").items() if p["covariates"])
    why = "the agent adjusts for nothing to show that a changed design is rehearsed again"
    assert world.call(ctx, ws, "set_adjustment", hypothesis_id=hid, covariates=[], reason=why)["ok"]
    assert "tiers_not_done" in _kinds(ws, "tiers")


def test_the_plan_states_the_rows_from_the_program_and_keeps_the_estimand_words_beside(tmp_path):
    """The estimand words of a hypothesis may name the people the question names while its
    program runs every row: the plan's population is what the program keeps."""
    ctx, ws, _ = _asked_about_us(tmp_path)
    assert _rows(ctx, ws)["ok"]
    described = ws.get("estimands")["H2"]["population"]
    with bound_workspace(ws):
        plan = assemble(ws)
        sap = render_sap(plan)
    by_id = {h["id"]: h for h in plan.hypotheses}
    unfiltered = by_id["H2"]
    assert unfiltered["estimand"]["population"] == "Every row of the table"
    assert unfiltered["estimand"]["population_described"] == described
    (differs,) = unfiltered["speaks_for"]["differs"]
    assert differs["kind"] == "not_filtered" and differs["column"] == "Country"
    assert f"- Speaks for: {unfiltered['speaks_for']['words']}" in sap
    # positive control: the rows the agent chose are the plan's population, with nothing to say
    chosen = by_id["H1"]
    assert chosen["estimand"]["population"] == "The rows where Country is one of US, DE"
    assert chosen["speaks_for"]["differs"] == []


def test_a_population_the_researcher_did_not_confirm_is_said_in_the_lock_question(tmp_path):
    snapshot = _snapshot()
    snapshot["question_map"] = [{"column": "Country", "kind": "population", "requirement": WHO}]
    _, ws, _ = _built(tmp_path, snapshot=snapshot)
    with bound_workspace(ws):
        plan = plan_words(ws)
    assert (
        f"Rows: every row of the table. It differs from the question: the question asks about "
        f"{WHO} (Country), and the researcher did not confirm which rows they are, so no filter "
        "keeps them." in plan
    )


def test_a_concept_the_hypothesis_measures_by_a_proxy_reaches_the_plan_and_the_lock(tmp_path):
    """The hypothesis stage writes how each concept is measured; the design states a proxy."""
    body = world.set_dict()
    first = body["hypotheses"][0]
    proxy = {"concept": "job satisfaction", "variable": first["outcome"][0], "fit": "proxy"}
    first["construct_fit"] = [proxy]
    _, ws, _ = _built(tmp_path, hypothesis_set=body)
    with bound_workspace(ws):
        plan = assemble(ws)
        words = plan_words(ws)
    by_statement = {h["statement"]: h for h in plan.hypotheses}
    said = by_statement[first["statement"]]["speaks_for"]
    assert said["measures"] == [proxy]
    stands = f"The column {proxy['variable']} stands in for job satisfaction (a proxy)"
    assert stands in said["words"] and stands in words
    # positive control: the hypotheses that carry no proxy state none
    others = [h for h in plan.hypotheses if h["statement"] != first["statement"]]
    assert others and not any((h.get("speaks_for") or {}).get("measures") for h in others)
