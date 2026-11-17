"""The workbench builds a valid design and a first answer in code: the family menu with its second
path, the choice of a family, the rival, the first answer on the exploration rows only, and the
checks that block the lock."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

from logos_engine.harness import Actor, bound_workspace

from logos_experiment_design import covariates, items
from logos_experiment_design.plan import assemble
from logos_experiment_design.report.render import render_sap
from logos_experiment_design.tools.lock import lock_refusal
from logos_experiment_design.workbench import build, families, state
from logos_experiment_design.workbench.prelude import prelude_workbench
from tests.support import world

SPLIT = {"exploration": 0.3, "confirmation": 0.5, "reserve": 0.2}


def _snapshot(fractions: dict | None = SPLIT, **options) -> dict:
    snapshot = world.snapshot_dict(**options)
    if fractions is not None:
        snapshot["split"]["fractions"] = dict(fractions)
    return snapshot


def _built(tmp_path: Path, *, snapshot=None, hypothesis_set=None, pick=None, drop_default=()):
    """A workbench run after its prelude; ``pick`` is the model's answer of the family call."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    ctx, ws = world.world(
        tmp_path,
        settings={"mode": "workbench"},
        snapshot=snapshot or _snapshot(),
        hypothesis_set=hypothesis_set,
    )
    for hid in drop_default:
        world.clear_default(ws, hid)
    asked: list[dict] = []

    def call(_ctx, _spec, **kwargs):
        asked.append(kwargs)
        if pick is None:
            return None
        return SimpleNamespace(output=families.Pick(families=pick))

    saved = families.call_blocking
    families.call_blocking = call
    try:
        with bound_workspace(ws):
            prelude_workbench(ctx, ws)
    finally:
        families.call_blocking = saved
    return ctx, ws, asked


def _gap_kinds(ws, field=None):
    return {g["kind"] for g in state.gaps_of(ws) if field is None or g["field"] == field}


def test_a_run_in_repair_mode_builds_nothing(tmp_path):
    ctx, ws = world.world(tmp_path, snapshot=_snapshot())
    with bound_workspace(ws):
        prelude_workbench(ctx, ws)
    assert ws.get(state.KEY) is None
    assert ws.get("programs") is None


def test_every_hypothesis_gets_a_valid_design_and_the_lock_is_not_refused(tmp_path):
    _, ws, _ = _built(tmp_path)
    assert state.on(ws)
    assert set(ws.get("programs")) == {"H1", "H2", "H3"}
    assert all(not found for found in items.workbench_problems(ws).values())
    assert lock_refusal(ws) is None
    for hid in ("H1", "H2", "H3"):
        assert ws.get("diagnosis")[hid]["golden"]["sha256"]


def test_the_first_answer_is_labelled_exploration_and_has_no_p_value(tmp_path):
    _, ws, _ = _built(tmp_path)
    answers = ws.get(state.FIRST_ANSWERS)
    assert set(answers) == {"H1", "H2", "H3"}
    for answer in answers.values():
        assert answer["label"] == "exploration"
        assert answer["ci_low"] < answer["estimate"] < answer["ci_high"]
        assert not any("p_value" in key or key == "p" for key in answer)
        assert 0 < answer["n_used"] <= answer["n_rows"]


def test_the_first_answer_job_names_no_part_but_the_exploration_split(tmp_path):
    ctx, ws, _ = _built(tmp_path)
    jobs = [j for j in ctx.sent if j.table.calls[0].op == "estimate"]
    # one first answer per hypothesis, and one more for each design that adjusts: the same
    # design tried with no adjustment
    adjusting = sum(1 for p in ws.get("programs").values() if p["covariates"])
    assert len(jobs) == 3 + adjusting
    for job in jobs:
        call = job.table.calls[0]
        assert "parts" not in call.args["split"] and "rows" not in call.args
        assert job.table.unsealed is False


def test_a_table_with_no_split_has_no_first_answer_and_a_named_gap(tmp_path):
    _, ws, _ = _built(tmp_path, snapshot=_snapshot(None, split_kind="none"))
    assert not ws.get(state.FIRST_ANSWERS)
    fields = {g["field"] for g in state.gaps_of(ws) if g["kind"] == state.NO_EXPLORATION_ROWS}
    assert fields == {"H1", "H2", "H3"}
    assert lock_refusal(ws) is None  # a gap, not a block


def test_a_split_with_no_exploration_fraction_gives_the_same_gap(tmp_path):
    _, ws, _ = _built(
        tmp_path, snapshot=_snapshot(None)
    )  # the world's split: confirmation, reserve
    assert state.NO_EXPLORATION_ROWS in _gap_kinds(ws, "H1")
    assert lock_refusal(ws) is None


def test_the_menu_lists_each_family_with_its_second_path(tmp_path):
    _, ws, _ = _built(tmp_path)
    menu = ws.get(state.MENU)
    for hid, options in menu.items():
        assert options, hid
        assert {o["second_path"] for o in options} <= {"covered", "computed_once"}
        paths = [o["second_path"] for o in options]  # covered comes before computed once
        assert paths == sorted(paths, key=lambda p: p != "covered")
    linear = [o for o in menu["H1"] if o["family"] == "linear_regression"]
    assert linear and linear[0]["second_path"] == "covered"


def test_the_model_picks_the_family_in_one_call_with_an_enum_per_hypothesis(tmp_path):
    pick = {"H1": "linear_regression", "H2": "linear_regression", "H3": "linear_regression"}
    _, ws, asked = _built(tmp_path, pick=pick)
    assert len(asked) == 1
    schema = asked[0]["finish"].parameters["properties"]["families"]["properties"]
    assert set(schema) == {"H1", "H2", "H3"}
    assert all("enum" in v for v in schema.values())
    assert "second path" in asked[0]["task"]
    assert state.FAMILY_NOT_CHOSEN not in _gap_kinds(ws)


def test_no_pick_takes_the_first_family_and_records_the_gap(tmp_path):
    _, ws, _ = _built(tmp_path, pick=None)
    first = {hid: options[0]["family"] for hid, options in ws.get(state.MENU).items()}
    assert ws.get(state.KEY)["families"] == first
    fields = {g["field"] for g in state.gaps_of(ws) if g["kind"] == state.FAMILY_NOT_CHOSEN}
    assert fields == set(first)


def test_a_family_computed_once_can_be_picked_and_the_sap_says_so(tmp_path):
    _, ws, _ = _built(tmp_path / "menu")
    once = [
        o["family"]
        for h in ws.get(state.MENU).values()
        for o in h
        if o["second_path"] == "computed_once"
    ]
    assert once, "no menu holds a family the recompute package does not cover"
    hid = next(
        h
        for h, opts in ws.get(state.MENU).items()
        if any(o["second_path"] == "computed_once" for o in opts)
    )
    family = next(
        o["family"] for o in ws.get(state.MENU)[hid] if o["second_path"] == "computed_once"
    )
    pick = {h: ws.get(state.MENU)[h][0]["family"] for h in ws.get(state.MENU)} | {hid: family}
    _, built, _ = _built(tmp_path / "pick", pick=pick)
    assert built.get("programs")[hid]["family"] == family
    sap = render_sap(assemble(built))
    assert "computed once" in sap and "no claim on it can be assessed as supported" in sap


def test_the_rival_column_joins_the_covariates_and_a_rival_with_no_column_is_a_named_gap(tmp_path):
    body = world.set_dict()
    body["hypotheses"][1]["inquiry"] = {
        "rivals": [
            {"kind": "confounder", "statement": "older people earn more", "columns": ["Age"]},
            {"kind": "selection", "statement": "who answers the survey", "columns": []},
        ]
    }
    _, ws, _ = _built(tmp_path, hypothesis_set=body, drop_default=("H2",))
    assert ws.get("programs")["H2"]["covariates"] == ["Age"]
    # the plan says why it adjusts for a column the default screen did not choose
    said = " ".join(covariates.limitation_texts(ws, "H2"))
    assert "The planned set also holds Age" in said and "confounder" in said
    # positive control: a hypothesis with no such column has no such sentence
    assert "The planned set also holds" not in " ".join(covariates.limitation_texts(ws, "H1"))
    gaps = [g for g in state.gaps_of(ws) if g["kind"] == "rival_without_column"]
    assert [g["field"] for g in gaps] == ["H2.rival2"]
    assert "who answers the survey" in gaps[0]["text"]


def test_a_red_design_check_blocks_the_lock(tmp_path):
    _, ws, _ = _built(tmp_path)
    broken = copy.deepcopy(ws.get("programs"))
    broken["H1"]["covariates"] = ["NotAColumn"]
    ws.put("programs", broken, Actor.code)
    assert items.workbench_problems(ws)["programs"]
    assert "programs" in (lock_refusal(ws) or "")


def _aged_rival(tmp_path):
    """A workbench run whose H2 names Age as a confounder on a timeline that does not place it."""
    body = world.set_dict()
    body["hypotheses"][1]["inquiry"] = {
        "rivals": [
            {"kind": "confounder", "statement": "older people earn more", "columns": ["Age"]}
        ]
    }
    snapshot = _snapshot()
    snapshot["timeline"] = world.confirmed_timeline({"Age": None})
    return _built(tmp_path, snapshot=snapshot, hypothesis_set=body, drop_default=("H2",))


def test_the_timing_question_lists_the_column_of_a_rival_and_before_puts_it_in(tmp_path):
    ctx, ws, _ = _aged_rival(tmp_path)
    assert "Age" not in ws.get("programs")["H2"]["covariates"]
    assert "rival_column_barred" in _gap_kinds(ws, "H2.rival1.Age")
    ctx.reply = ("researcher", "answer", "", {"Age": "before"})
    assert world.call(ctx, ws, "confirm_timing")["ok"]
    assert "- Age" in ctx.asked[-1]
    assert "Age" in ws.get("programs")["H2"]["covariates"]
    assert "rival_column_barred" not in _gap_kinds(ws, "H2.rival1.Age")
    rivals = next(h for h in assemble(ws).hypotheses if h["id"] == "H2")["rivals"]
    assert [r["handled"] for r in rivals] == [True]


def test_a_rival_column_the_exposure_could_have_changed_stays_out(tmp_path):
    ctx, ws, _ = _aged_rival(tmp_path)
    ctx.reply = ("researcher", "answer", "", {"Age": "changed"})
    assert world.call(ctx, ws, "confirm_timing")["ok"]
    assert "Age" not in ws.get("programs")["H2"]["covariates"]
    assert "rival_column_barred" in _gap_kinds(ws, "H2.rival1.Age")


def test_code_tries_each_adjusted_design_with_no_adjustment_and_the_plan_lists_it(tmp_path):
    ctx, ws, _ = _built(tmp_path)
    adjusted = [hid for hid, p in ws.get("programs").items() if p["covariates"]]
    assert adjusted, "the world has a design that adjusts"
    tried = ws.get(state.TRIED)
    assert set(tried) == set(adjusted)
    for hid in adjusted:
        (entry,) = tried[hid]
        assert entry["covariates"] == [] and entry["by"] == "code"
        assert entry["label"] == "exploration" and "p_value" not in entry
        assert entry["ci_low"] < entry["estimate"] < entry["ci_high"]
    plan = assemble(ws)
    listed = next(h for h in plan.hypotheses if h["id"] == adjusted[0])["tried_designs"]
    assert listed == tried[adjusted[0]]
    assert "Tried beside the plan" in render_sap(plan)
    # the tried design never reads a part other than the exploration rows
    for job in (j for j in ctx.sent if j.table.calls[0].op == "estimate"):
        assert "parts" not in job.table.calls[0].args["split"] and job.table.unsealed is False


def test_the_agent_tries_an_adjustment_and_the_plan_keeps_its_own(tmp_path):
    ctx, ws, _ = _built(tmp_path)
    hid = next(hid for hid, p in ws.get("programs").items() if len(p["covariates"]) > 1)
    before = copy.deepcopy(ws.get("programs")[hid])
    one = before["covariates"][:1]
    result = world.call(ctx, ws, "try_adjustment", hypothesis_id=hid, covariates=one)
    assert result["ok"], result
    assert result["tried"]["covariates"] == one and result["tried"]["by"] == "agent"
    assert ws.get("programs")[hid] == before
    assert [e["covariates"] for e in ws.get(state.TRIED)[hid]] == [[], one]
    # a column the design may not adjust for is refused with the reason
    refused = world.call(ctx, ws, "try_adjustment", hypothesis_id=hid, covariates=["NotAColumn"])
    assert "is not a column of the table" in refused["error"]
    outcome = before["outcome"][0]
    refused = world.call(ctx, ws, "try_adjustment", hypothesis_id=hid, covariates=[outcome])
    assert "the exposure or the outcome" in refused["error"]


def test_the_agent_sets_the_adjustment_with_a_reason_and_the_plan_says_so(tmp_path):
    ctx, ws, _ = _built(tmp_path)
    hid = next(hid for hid, p in ws.get("programs").items() if len(p["covariates"]) > 1)
    before = list(ws.get("programs")[hid]["covariates"])
    kept, dropped = before[:1], before[1:]
    reason = "the model does not compute with the other columns held fixed"
    result = world.call(
        ctx, ws, "set_adjustment", hypothesis_id=hid, covariates=kept, reason=reason
    )
    assert result["ok"] and result["covariates"] == kept, result
    assert ws.get("programs")[hid]["covariates"] == kept
    gap = next(g for g in state.gaps_of(ws) if g["kind"] == "adjustment_chosen")
    assert gap["field"] == hid and reason in gap["text"]
    assert all(name in gap["text"] for name in dropped)
    assert ws.get("diagnosis")[hid]["golden"]["sha256"], "the new design is diagnosed"
    # the choice holds when code builds the design again
    hypothesis = next(h for h in ws.get("hypotheses") if h["id"] == hid)
    with bound_workspace(ws):
        build.rebuild(ctx, ws, hypothesis)
    assert ws.get("programs")[hid]["covariates"] == kept
    # positive control: a column that may not adjust is refused and the plan keeps its set
    outcome = ws.get("programs")[hid]["outcome"][0]
    refused = world.call(
        ctx, ws, "set_adjustment", hypothesis_id=hid, covariates=[outcome], reason=reason
    )
    assert "the exposure or the outcome" in refused["error"]
    assert ws.get("programs")[hid]["covariates"] == kept


def test_a_program_that_does_not_compute_names_the_column_that_left_out_lets_it(monkeypatch):
    class Program(SimpleNamespace):
        def model_copy(self, update):
            return Program(**{**self.__dict__, **update})

    def fits(program, card, frame, seed):
        bad = "sparse" in program.covariates
        return {"estimate": {"not_computed": "separation"} if bad else {"value": 1.0}}

    monkeypatch.setattr(build, "golden", fits)
    words = build._without_one(Program(covariates=["age", "sparse"]), None, None, 1)
    assert "leaves out sparse" in words and "age" not in words.split("leaves out")[1]
    # positive control: when no single column is the cause, the words say so
    monkeypatch.setattr(build, "golden", lambda *a: {"estimate": {"not_computed": "x"}})
    assert "does not make it compute" in build._without_one(
        Program(covariates=["age", "sparse"]), None, None, 1
    )


def test_an_order_nobody_chose_is_a_gap_and_the_agent_sets_the_order_the_hypothesis_means(
    tmp_path,
):
    import math

    ctx, ws, _ = _built(tmp_path)
    hid, program = next(
        (hid, p)
        for hid, p in ws.get("programs").items()
        if p["family"] == "linear_regression" and p.get("reference_level")
    )
    gap = next(
        g for g in state.gaps_of(ws) if g["kind"] == "comparison_not_set" and g["field"] == hid
    )
    reference = program["reference_level"]
    exposure = program["exposure"][0]
    before = ws.get(state.FIRST_ANSWERS)[hid]["estimate"]
    # the gap names the order code took: "compares <compared> with <reference>"
    compared = gap["text"].split(" compares ", 1)[1].split(f" with {reference}", 1)[0]
    assert exposure in gap["text"] and compared != reference
    result = world.call(
        ctx,
        ws,
        "set_comparison",
        hypothesis_id=hid,
        compared=reference,
        reference=compared,
        reason="the hypothesis is about the larger group",
    )
    assert result["ok"] and result["reference_level"] == compared, result
    assert ws.get("programs")[hid]["reference_level"] == compared
    assert ("comparison_not_set", hid) not in {(g["kind"], g["field"]) for g in state.gaps_of(ws)}
    # the same rows read in the other order: the estimate changes sign and keeps its size
    after = ws.get(state.FIRST_ANSWERS)[hid]["estimate"]
    assert math.isclose(after, -before, rel_tol=1e-6), (before, after)
    # positive control: a group the column does not hold is refused and the order stays
    refused = world.call(
        ctx,
        ws,
        "set_comparison",
        hypothesis_id=hid,
        compared="Mars",
        reference=compared,
        reason="the hypothesis is about Mars",
    )
    assert "is not a group of" in refused["error"]
    assert ws.get("programs")[hid]["reference_level"] == compared


def test_a_confounder_is_read_by_the_column_the_hypothesis_stage_gave_it():
    from logos_experiment_design.tools.dag import confounders_of

    sentence = "Baseline illness severity may influence both support and recovery."
    hypothesis = {
        "confounders": [
            {"name": sentence, "column": "baseline_severity", "source": "dictionary"},
            {"name": "household income", "column": None, "source": "card"},
            {"variable": "WorkExp"},
        ]
    }
    # the measured column, not the sentence, so the design can adjust for it
    assert confounders_of(hypothesis) == ["baseline_severity", "household income", "WorkExp"]
    # positive control: a concept no column measures keeps its words and stays unmeasured
    assert sentence not in confounders_of(hypothesis)
    assert confounders_of({"confounders": []}) == []


def test_a_workbench_plan_carries_the_comparison_designs_of_code_and_its_timing_limit(tmp_path):
    _, ws, _ = _built(tmp_path)
    with bound_workspace(ws):
        plan = assemble(ws)
    adjusted = [h for h in plan.hypotheses if h["program"]["covariates"]]
    assert adjusted, "the world has at least one adjusted design"
    for h in adjusted:
        entry = plan.robustness[h["id"]]
        # the limit the execution stage reads to cap a claim whose timing nobody confirmed
        assert entry["timing_confirmed"] in (True, False) and entry["timing_source"]
        forks = {f["name"]: f for f in entry["forks"]}
        bare = next(f for f in forks.values() if f["program"]["covariates"] == [])
        assert bare["program"]["experiment_id"] != h["program"]["experiment_id"]
        assert bare["program"]["outcome"] == h["program"]["outcome"]
    # positive control: without the entry code writes, the plan carries no comparison design
    ws.put("robustness", {}, Actor.code)
    with bound_workspace(ws):
        assert assemble(ws).robustness == {}


def test_a_part_not_done_leaves_the_gaps_once_the_researcher_was_asked(tmp_path):
    _, ws, _ = _built(tmp_path)
    kinds = {g["kind"] for g in state.gaps_of(ws)}
    assert {"premortem_not_done", "forecasts_not_done", "tiers_not_done"} <= kinds
    ws.put("premortem", {"asked": True, "reasons": []}, Actor.user)
    kinds = {g["kind"] for g in state.gaps_of(ws)}
    # the question was put, so the plan holds the reply; the parts nobody asked about stay
    assert "premortem_not_done" not in kinds
    assert {"forecasts_not_done", "tiers_not_done"} <= kinds


def test_a_line_on_columns_code_left_out_stops_naming_a_column_the_plan_adjusts_for(tmp_path):
    from logos_experiment_design import timing

    _, ws, _ = _built(tmp_path)
    hid, held = next(
        (hid, row["covariates"][0]) for hid, row in ws.get("programs").items() if row["covariates"]
    )
    words = f"{timing.LEFT_OUT}: {held}, NeverAdjusted."
    line = {
        "kind": "under_bar",
        "column": f"{held}, NeverAdjusted",
        "names": [held, "NeverAdjusted"],
        "hypotheses": [hid],
        "decision": words,
        "reason": "No relation with the exposure was found.",
        "reopen": "answer the lock question with no",
    }
    ws.put(timing.KEY, {**(ws.get(timing.KEY) or {}), "decided_by_code": [line]}, Actor.code)
    with bound_workspace(ws):
        (read,) = [x for x in timing.decided_by_code(ws, hid) if x["kind"] == "under_bar"]
    assert read["column"] == "NeverAdjusted" and held not in read["decision"]
    assert "names" not in read and "hypotheses" not in read
    # every column of the line is adjusted for: the line is gone
    only = {**line, "column": held, "names": [held]}
    ws.put(timing.KEY, {**ws.get(timing.KEY), "decided_by_code": [only]}, Actor.code)
    with bound_workspace(ws):
        assert [x for x in timing.decided_by_code(ws, hid) if x["kind"] == "under_bar"] == []
    # positive control: a line whose columns the plan leaves out is read as it was written
    out = {**line, "column": "NeverAdjusted", "names": ["NeverAdjusted"], "decision": "kept"}
    ws.put(timing.KEY, {**ws.get(timing.KEY), "decided_by_code": [out]}, Actor.code)
    with bound_workspace(ws):
        (read,) = [x for x in timing.decided_by_code(ws, hid) if x["kind"] == "under_bar"]
    assert read["decision"] == "kept"


def test_a_first_answer_that_fails_names_the_column_that_stops_it_and_reaches_the_lock_reminder(
    tmp_path, monkeypatch
):
    from logos_contract.actions import ActionGroup, ActionType

    from logos_experiment_design import programs
    from logos_experiment_design.guards import workbench_guard
    from logos_experiment_design.tools.lock import LOCK_PLAN

    ctx, ws, _ = _built(tmp_path)
    hid = next(hid for hid, row in ws.get("programs").items() if len(row["covariates"]) > 1)
    with bound_workspace(ws):
        program = programs.current(ws, hid)
    stops = program.covariates[0]

    def estimate(_ctx, _ws, _split, _card, tried):
        if stops in tried.covariates:
            return {"label": "exploration", "reason": "separation"}
        return {"label": "exploration", "estimate": 1.0}

    monkeypatch.setattr(build, "_exploration_estimate", estimate)
    lock = ActionType(name=LOCK_PLAN, group=ActionGroup.pinned)
    with bound_workspace(ws):
        # positive control: with a first answer the reminder does not speak of it
        assert f"first answer {hid}" not in (workbench_guard(lock, {}) or "")
        build._first_answer(ctx, ws, hid, None, program)
        (gap,) = [g for g in state.gaps_of(ws) if g["kind"] == state.FIRST_ANSWER_NOT_COMPUTED]
        assert f"leaves out {stops} (one at a time)" in gap["text"]
        assert "the test would be spent with no result" in gap["text"]
        told = workbench_guard(lock, {})
        assert f"the design of {hid} gave no answer on the exploration rows" in told
        # once: the agent decides, and the next call is not held for it
        assert f"the design of {hid}" not in (workbench_guard(lock, {}) or "")
