"""A hypothesis whose program does not compute on the twin, even after its repair, is set aside: the
plan locks with the others and states what was left out. The label of a decision rule follows from
the diagnosis, so the order of the items cannot leave a rule red."""

import pytest
from logos_engine.harness import Actor

from logos_experiment_design import items
from logos_experiment_design.plan import assemble
from logos_experiment_design.report.render import aside_lines, render_sap
from logos_experiment_design.tools import diagnosis
from logos_experiment_design.tools.aside import aside_gaps, record_aside
from logos_experiment_design.tools.lock import lock_question_words
from logos_experiment_design.workspace import aside_of, hypotheses_of, put
from tests.support import world
from tests.support.world import call


@pytest.fixture
def diagnosed(tmp_path):
    """A plan written up to the diagnosis; no hypothesis was diagnosed yet."""
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="design_diagnosis")
    return ctx, ws


def failing(monkeypatch, *ids: str) -> None:
    """The programs of ``ids`` do not compute on the twin; the others compute as they do."""
    real = diagnosis.compile_program

    def compile_program(program, card, frame, seed):
        if program.hypothesis_ids[0] in ids:
            return "too_few_rows"
        return real(program, card, frame, seed)

    monkeypatch.setattr(diagnosis, "compile_program", compile_program)


def repair(ctx, ws, hid):
    """A different program of ``hid`` (a declared fallback added), as a repair would write."""
    program = next(p for p in world.PROGRAMS if p["hypothesis_id"] == hid)
    fallback = [{"when": "not_converged", "use": "mean_difference"}]
    result = call(ctx, ws, "set_program", **{**program, "fallbacks": fallback})
    assert "error" not in result, result


def test_a_program_that_fails_once_is_not_set_aside(diagnosed, monkeypatch):
    ctx, ws = diagnosed
    failing(monkeypatch, "H3")
    assert "does not compute on the twin" in call(ctx, ws, "run_diagnosis")["error"]
    refused = call(ctx, ws, "set_aside", hypothesis_id="H3", reason="too few rows")
    assert "only one program of it has failed" in refused["error"]
    assert [h["id"] for h in hypotheses_of(ws)] == ["H1", "H2", "H3"]


def test_a_repaired_program_must_fail_again_before_the_hypothesis_is_set_aside(
    diagnosed, monkeypatch
):
    ctx, ws = diagnosed
    failing(monkeypatch, "H3")
    call(ctx, ws, "run_diagnosis")
    repair(ctx, ws, "H3")
    stale = call(ctx, ws, "set_aside", hypothesis_id="H3", reason="too few rows")
    assert "run run_diagnosis on its current program first" in stale["error"]
    call(ctx, ws, "run_diagnosis")
    assert len(ws.get("compile_status")["H3"]["failed_shas"]) == 2
    done = call(ctx, ws, "set_aside", hypothesis_id="H3", reason="the filter keeps no rows")
    assert done == {"ok": True, "set_aside": "H3", "new_primary": None}
    assert [h["id"] for h in hypotheses_of(ws)] == ["H1", "H2"]
    assert items.check_programs(ws).ok


def test_a_program_that_computes_is_not_set_aside(diagnosed):
    ctx, ws = diagnosed
    call(ctx, ws, "run_diagnosis")
    refused = call(ctx, ws, "set_aside", hypothesis_id="H2", reason="no reason")
    assert "computes on the twin" in refused["error"]


def _set_aside_h3(ctx, ws, monkeypatch):
    failing(monkeypatch, "H3")
    call(ctx, ws, "run_diagnosis")
    repair(ctx, ws, "H3")
    call(ctx, ws, "run_diagnosis")
    assert call(ctx, ws, "set_aside", hypothesis_id="H3", reason="the filter keeps no rows")["ok"]


def test_the_plan_states_the_hypothesis_as_set_aside_in_every_place(diagnosed, monkeypatch):
    ctx, ws = diagnosed
    _set_aside_h3(ctx, ws, monkeypatch)
    plan = assemble(ws)
    assert [h["id"] for h in plan.hypotheses] == ["H1", "H2"]
    assert [(s["id"], s["reason"], s["was_primary"]) for s in plan.set_aside] == [
        ("H3", "the filter keeps no rows", False)
    ]
    assert "H3" not in plan.robustness and "H3" not in plan.design_diagnosis["hypotheses"]
    sap = render_sap(plan)
    assert "Limitation: H3 is set aside; its program does not compute" in sap
    assert "the filter keeps no rows" in sap
    assert "H3" in lock_question_words(ws) and "Set aside: H3" in lock_question_words(ws)
    (gap,) = aside_gaps(ws)
    assert gap.startswith("hypothesis H3") and "the filter keeps no rows" in gap


def test_the_items_of_the_rest_are_met_after_a_hypothesis_is_set_aside(diagnosed, monkeypatch):
    ctx, ws = diagnosed
    _set_aside_h3(ctx, ws, monkeypatch)
    # the family has two hypotheses now, so the diagnoses are made again at the new level
    assert call(ctx, ws, "run_diagnosis").get("error") is None
    for item in ("programs", "decision_rules", "robustness", "design_diagnosis"):
        assert getattr(items, f"check_{item}")(ws).ok, item
    # only the validation and the forecasts of the hypotheses left are still to write
    assert [u.split(":")[0] for u in items.unmet(ws)] == ["external_validation", "forecasts"]


def test_a_primary_that_is_set_aside_gives_its_place_to_the_first_hypothesis_left(
    diagnosed, monkeypatch
):
    ctx, ws = diagnosed
    failing(monkeypatch, "H1")
    call(ctx, ws, "run_diagnosis")
    repair(ctx, ws, "H1")
    call(ctx, ws, "run_diagnosis")
    done = call(ctx, ws, "set_aside", hypothesis_id="H1", reason="it never computes")
    assert done["new_primary"] == "H2"
    assert [(h["id"], h["primary"]) for h in hypotheses_of(ws)] == [("H2", True), ("H3", False)]
    assert ws.get("programs")["H2"]["role"] == "primary"
    words = lock_question_words(ws)
    assert "It was the primary; the new primary is H2." in words
    assert "H2 (primary)" in words
    assert "It was the primary; the new primary is H2." in render_sap(assemble(ws))


def test_the_last_hypothesis_is_never_set_aside(diagnosed, monkeypatch):
    ctx, ws = diagnosed
    failing(monkeypatch, "H1", "H2", "H3")
    call(ctx, ws, "run_diagnosis")
    for hid in ("H1", "H2", "H3"):
        repair(ctx, ws, hid)
    call(ctx, ws, "run_diagnosis")
    assert call(ctx, ws, "set_aside", hypothesis_id="H1", reason="fails")["ok"]
    # H2 is the primary now: its program has another role, so it is diagnosed again; the role is
    # no repair, so the failed programs are still the two it had
    call(ctx, ws, "run_diagnosis")
    assert len(ws.get("compile_status")["H2"]["failed_shas"]) == 2
    assert call(ctx, ws, "set_aside", hypothesis_id="H2", reason="fails")["ok"]
    call(ctx, ws, "run_diagnosis")
    last = call(ctx, ws, "set_aside", hypothesis_id="H3", reason="fails")
    assert "last hypothesis" in last["error"]


def test_a_locked_plan_sets_nothing_aside(diagnosed, monkeypatch):
    ctx, ws = diagnosed
    failing(monkeypatch, "H3")
    call(ctx, ws, "run_diagnosis")
    repair(ctx, ws, "H3")
    call(ctx, ws, "run_diagnosis")
    put(ws, "lock", {"locked_by": "researcher"}, Actor.agent)
    assert "locked already" in call(ctx, ws, "set_aside", hypothesis_id="H3", reason="x")["error"]


def test_the_label_of_a_rule_follows_the_diagnosis_whatever_was_written_before(diagnosed):
    ctx, ws = diagnosed
    rules = {h: {**r, "label": "exploratory"} for h, r in ws.get("decision_rules").items()}
    put(ws, "decision_rules", rules, Actor.agent)
    result = call(ctx, ws, "run_diagnosis")
    assert {h: d["label_set_by_code"] for h, d in result["diagnosed"].items()} == {
        "H1": "confirmatory",
        "H2": "confirmatory",
        "H3": "confirmatory",
    }
    settled = ws.get("decision_rules")
    assert {r["label"] for r in settled.values()} == {"confirmatory"}
    assert all("diagnosed power" in r["label_reason"] for r in settled.values())
    assert items.check_decision_rules(ws).ok


def test_a_label_that_is_already_right_is_left_alone(diagnosed):
    ctx, ws = diagnosed
    before = ws.get("decision_rules")
    result = call(ctx, ws, "run_diagnosis")
    assert all("label_set_by_code" not in d for d in result["diagnosed"].values())
    assert ws.get("decision_rules") == before


def test_code_sets_aside_a_hypothesis_whose_second_program_fails_and_the_others_stay(
    diagnosed, monkeypatch
):
    ctx, ws = diagnosed
    failing(monkeypatch, "H3")
    call(ctx, ws, "run_diagnosis")
    repair(ctx, ws, "H3")
    call(ctx, ws, "run_diagnosis")
    assert items.check_design_diagnosis(ws).ok is False
    assert items.set_aside_undiagnosed(ws) is True
    assert [h["id"] for h in hypotheses_of(ws)] == ["H1", "H2"]
    assert any("H3" in line and "did not compute" in line for line in aside_gaps(ws))
    assert "H3" in lock_question_words(ws)
    assert items.set_aside_undiagnosed(ws) is False  # nothing is left to set aside


def test_code_keeps_a_hypothesis_after_one_failed_program(diagnosed, monkeypatch):
    ctx, ws = diagnosed
    failing(monkeypatch, "H3")
    call(ctx, ws, "run_diagnosis")
    assert items.set_aside_undiagnosed(ws) is False
    assert "H3" not in aside_of(ws)


def test_code_keeps_a_hypothesis_whose_diagnosis_is_only_stale_or_missing(diagnosed):
    ctx, ws = diagnosed
    assert items.check_design_diagnosis(ws).ok is False  # no diagnosis was run yet
    assert items.set_aside_undiagnosed(ws) is False
    assert len(hypotheses_of(ws)) == 3


def test_code_keeps_a_hypothesis_that_only_lacks_a_choice_of_the_agent(diagnosed, monkeypatch):
    ctx, ws = diagnosed
    call(ctx, ws, "run_diagnosis")
    monkeypatch.setattr(items, "tail_problems", lambda *_: ["H3: a tail choice is missing"])
    assert items.check_design_diagnosis(ws).ok is False
    assert items.set_aside_undiagnosed(ws) is False


def test_code_sets_aside_a_hypothesis_whose_finished_test_fails_a_check(diagnosed):
    ctx, ws = diagnosed
    call(ctx, ws, "run_diagnosis")
    stored = ws.get("diagnosis")
    capped = {**stored["H3"], "stopped_by_time_cap": True}
    capped["null"] = {**capped["null"], "replicates": 0, "false_positive_rate": 0.0, "mcse": 0.0}
    put(ws, "diagnosis", {**stored, "H3": capped})
    assert items.set_aside_undiagnosed(ws) is True
    record = aside_of(ws)["H3"]
    assert "no simulated table with no effect" in record["reason"]
    assert "time cap" in record["reason"]
    assert "did not pass" in aside_lines({"id": "H3", **record})


def test_the_lock_question_and_the_plan_say_a_diagnosis_stopped_at_its_time_cap(diagnosed):
    ctx, ws = diagnosed
    call(ctx, ws, "run_diagnosis")
    said = "stopped at its time cap"
    # positive control: a diagnosis that ran to the end says nothing of a cap
    assert said not in lock_question_words(ws)
    assert said not in render_sap(assemble(ws))
    stored = ws.get("diagnosis")
    capped = {**stored["H2"], "stopped_by_time_cap": True}
    capped["power"] = {**capped["power"], "reps": 37}
    capped["null"] = {**capped["null"], "replicates": 37}
    put(ws, "diagnosis", {**stored, "H2": capped})
    words = lock_question_words(ws)
    line = next(line for line in words.splitlines() if said in line)
    assert line.lstrip("- ").startswith("H2:")
    assert "37 of" in line and "simulated tables" in line and "less certain" in line
    assert "larger Monte Carlo error" in render_sap(assemble(ws))


def test_code_sets_nothing_aside_when_no_hypothesis_would_stay(diagnosed, monkeypatch):
    ctx, ws = diagnosed
    failing(monkeypatch, "H1", "H2", "H3")
    call(ctx, ws, "run_diagnosis")
    for hid in ("H1", "H2", "H3"):
        repair(ctx, ws, hid)
    call(ctx, ws, "run_diagnosis")
    assert items.set_aside_undiagnosed(ws) is False
    assert len(hypotheses_of(ws)) == 3


def test_the_new_primary_is_a_hypothesis_that_stays_when_code_sets_several_aside(
    diagnosed, monkeypatch
):
    ctx, ws = diagnosed
    primary = next(h["id"] for h in hypotheses_of(ws) if h.get("primary"))
    other, last = [h["id"] for h in hypotheses_of(ws) if h["id"] != primary]
    failing(monkeypatch, primary, other)
    call(ctx, ws, "run_diagnosis")
    for hid in (primary, other):
        repair(ctx, ws, hid)
    call(ctx, ws, "run_diagnosis")
    assert items.set_aside_undiagnosed(ws) is True
    assert [h["id"] for h in hypotheses_of(ws)] == [last]
    assert aside_of(ws)[primary]["new_primary"] == last
    assert aside_of(ws)[other]["new_primary"] is None
    assert ws.get("programs")[last]["role"] == "primary"
    assert ws.get("programs")[other].get("role") != "primary"


def test_the_plan_says_a_test_that_did_not_finish_and_not_that_a_program_failed(diagnosed):
    ctx, ws = diagnosed
    record_aside(ws, "H3", "code could not finish its test")
    assert aside_of(ws)["H3"]["failure"] == "not_diagnosed"
    lines = aside_lines({"id": "H3", **aside_of(ws)["H3"]})
    assert "did not finish" in lines and "does not compute" not in lines


def _student_h3(ws):
    put(
        ws,
        "hypotheses",
        [{**h, "origin": "student"} if h["id"] == "H3" else h for h in ws.get("hypotheses")],
    )


def test_neither_the_agent_nor_code_sets_aside_the_claim_the_student_stated(diagnosed, monkeypatch):
    ctx, ws = diagnosed
    _student_h3(ws)
    failing(monkeypatch, "H3")
    call(ctx, ws, "run_diagnosis")
    repair(ctx, ws, "H3")
    call(ctx, ws, "run_diagnosis")
    assert len(ws.get("compile_status")["H3"]["failed_shas"]) == 2  # a plain H3 is set aside now
    refused = call(ctx, ws, "set_aside", hypothesis_id="H3", reason="too few rows")
    assert "claim the student stated" in refused["error"]
    assert items.set_aside_undiagnosed(ws) is False
    assert [h["id"] for h in hypotheses_of(ws)] == ["H1", "H2", "H3"]
    assert aside_of(ws) == {}
