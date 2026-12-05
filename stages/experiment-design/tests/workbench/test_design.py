"""The workbench builds a valid design and a first answer in code: the family menu with its second
path, the choice of a family, the rival, the first answer on the exploration rows only, and the
checks that block the lock."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from logos_analysis.verdict import verdict_at_alpha
from logos_contract.handoff_decisions import EXPOSURE_FORM, in_force
from logos_engine.decisions import researcher_answer
from logos_engine.harness import bound_workspace

from logos_experiment_design import ledger
from logos_experiment_design.plan import assemble
from logos_experiment_design.workbench import families, state
from logos_experiment_design.workbench.prelude import prelude_workbench
from tests.support import world

SPLIT = {"exploration": 0.3, "confirmation": 0.5, "reserve": 0.2}


def _snapshot(fractions: dict | None = SPLIT, **options) -> dict:
    snapshot = world.snapshot_dict(**options)
    if fractions is not None:
        snapshot["split"]["fractions"] = dict(fractions)
    return snapshot


def _built(
    tmp_path: Path, *, snapshot=None, hypothesis_set=None, pick=None, drop_default=(), chosen=()
):
    """A workbench run after its prelude; ``pick`` is the model's answer of the family call and
    ``chosen`` the hypotheses of the findings a confirmation round tests (none: the first round)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    ctx, ws = world.world(
        tmp_path,
        snapshot=snapshot or _snapshot(),
        hypothesis_set=hypothesis_set,
        chosen=chosen,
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


def test_an_ordered_exposure_of_several_levels_is_read_per_step_over_every_row(tmp_path):
    # H2 asks whether more satisfaction goes with more pay: JobSat is a 0 to 10 scale of numbers
    body = world.set_dict()
    for h in body["hypotheses"]:  # no hypothesis has JobSat as its outcome
        h["outcome"] = ["ConvertedCompYearly"]
        h["variables"] = [v if v != "JobSat" else "ConvertedCompYearly" for v in h["variables"]]
    h2 = body["hypotheses"][1]
    h2["exposure"] = ["JobSat"]
    h2["variables"] = ["JobSat", *[v for v in h2["variables"] if v != "RemoteWork"]]
    snapshot = _snapshot(measures={"JobSat": "ordinal"})
    pick = {"H1": "linear_regression", "H2": "linear_regression", "H3": "linear_regression"}
    ctx, ws, _ = _built(tmp_path, snapshot=snapshot, hypothesis_set=body, pick=pick)
    program = ws.get("programs")["H2"]
    assert ws.get("estimands")["H2"]["exposure"]["contrast"] == "per unit"
    assert program["exposure"] == ["JobSat"] and program["reference_level"] is None
    assert [f for f in program["population"] if f["variable"] == "JobSat"] == []
    assert {"kind": "scale_mean", "variables": ["JobSat"], "into": "JobSat", "levels": []} in (
        program["transforms"]
    )
    trend = ws.get(state.FIRST_ANSWERS)["H2"]
    # positive control: the agent's pair of two levels reads only the rows of those two
    world.call(
        ctx,
        ws,
        "set_comparison",
        hypothesis_id="H2",
        form="two_levels",
        compared="8",
        reference="7",
        reason="the hypothesis compares a high satisfaction with the usual one",
    )
    pair = ws.get("programs")["H2"]
    assert pair["reference_level"] == "7"
    assert [f["levels"] for f in pair["population"] if f["variable"] == "JobSat"] == [["7", "8"]]
    two = ws.get(state.FIRST_ANSWERS)["H2"]
    assert trend["n_rows"] == two["n_rows"] and trend["n_used"] > two["n_used"]
    # the question of whom to compare is asked for this exposure: its options pass the frame rules
    shown = world.call(ctx, ws, "show_levels", variables=["JobSat"])
    assert "error" not in shown
    ctx.reply = ("researcher", "per_step", "")
    answered = world.call(ctx, ws, "ask_comparison")
    assert answered.get("status") == "researcher", answered
    with bound_workspace(ws):
        form = researcher_answer(ledger.records(ws), EXPOSURE_FORM, "H2")
    assert form is not None and form.value["contrast"] == "per unit"


def test_an_ordered_text_exposure_pins_its_scores_in_the_main_and_fork(tmp_path):
    body = world.set_dict()
    h2 = body["hypotheses"][1]
    h2["exposure"] = ["OrgSize"]
    h2["variables"] = [
        "OrgSize",
        *[v for v in h2["variables"] if v not in ("RemoteWork", "OrgSize")],
    ]
    h2["covariates"] = [v for v in h2["covariates"] if v != "OrgSize"]
    h2["stratifiers"] = ["WorkExp"]
    snapshot = _snapshot(measures={"OrgSize": "ordinal"})
    scores = {"Small": 1.0, "Medium": 2.0, "Large": 4.0}
    row = next(v for v in snapshot["dictionary"] if v["column"] == "OrgSize")
    row["order_coding"] = {
        "status": "assumed",
        "labels": [{"label": label, "value": score} for label, score in scores.items()],
    }
    pick = {hid: "linear_regression" for hid in ("H1", "H2", "H3")}
    ctx, ws, _ = _built(tmp_path, snapshot=snapshot, hypothesis_set=body, pick=pick)
    assert ws.get("estimands")["H2"]["exposure"]["contrast"] == "per unit"
    forked = world.call(
        ctx,
        ws,
        "set_fork",
        hypothesis_id="H2",
        name="experienced workers",
        family="linear_regression",
        population=[{"variable": "WorkExp", "min": 10}],
        change="Use workers with more experience.",
        reason="Experience could change how company size relates to compensation.",
    )
    assert forked.get("ok"), forked
    with bound_workspace(ws):
        plan = assemble(ws)
    planned = next(h for h in plan.hypotheses if h["id"] == "H2")
    assert planned["stratifiers"] == ["WorkExp"]
    assert planned["program"]["transforms"][-1]["scores"] == scores
    fork = next(f for f in plan.robustness["H2"]["forks"] if f["name"] == "experienced workers")
    assert fork["program"]["transforms"][-1]["scores"] == scores
    assert ws.get(state.FIRST_ANSWERS)["H2"]["n_used"] > 0


def test_the_first_answer_is_labelled_exploration_and_has_no_p_value(tmp_path):
    _, ws, _ = _built(tmp_path)
    answers = ws.get(state.FIRST_ANSWERS)
    assert set(answers) == {"H1", "H2", "H3"}
    for answer in answers.values():
        assert answer["label"] == "exploration"
        assert answer["ci_low"] < answer["estimate"] < answer["ci_high"]
        assert not any("p_value" in key or key == "p" for key in answer)
        assert 0 < answer["n_used"] <= answer["n_rows"]


@pytest.mark.parametrize(
    ("prediction", "expected"), [("≈ 0", "inconclusive"), ("!= 0", "supported")]
)
def test_a_locked_question_with_no_margin_keeps_its_original_prediction(
    tmp_path, prediction, expected
):
    hypotheses = world.set_dict()
    hypotheses["hypotheses"][0]["prediction"] = prediction
    _, ws, _ = _built(tmp_path, hypothesis_set=hypotheses)
    hypothesis = assemble(ws).hypotheses[0]
    rule = hypothesis["decision_rule"]
    estimate = {
        "value": 2.0,
        "se": 0.2,
        "p_value": 1e-20,
        "ci_low": 1.61,
        "ci_high": 2.39,
        "ci90_low": 1.67,
        "ci90_high": 2.33,
    }
    assert (rule["direction"], rule["sesoi"]) == (prediction, None)
    assert verdict_at_alpha(estimate, hypothesis["interpretation"], rule) == expected


def test_a_plan_whose_adjustment_changed_carries_the_foreseen_claim_of_its_new_design(tmp_path):
    from logos_experiment_design.tools.family import ColumnGround, SetArgs, _set
    from logos_experiment_design.tools.workbench_rules import candidates_of

    ctx, ws, _ = _built(tmp_path)
    hid = next(h for h, p in ws.get("programs").items() if p["covariates"])
    with bound_workspace(ws):
        before = assemble(ws)
        # no adjustment: every candidate column has a role that leaves it out, and its reason
        roles = {
            c: ColumnGround(role="not-related", reason="the column is left out of this design")
            for c in candidates_of(ws, hid)
        }
        _set(ctx, SetArgs(hypothesis_id=hid, covariates=[], roles=roles, reason="x" * 30))
        after = assemble(ws)

    def claim(plan):
        found = next(h for h in plan.hypotheses if h["id"] == hid)
        return found["outlook"]["claim"]

    assert claim(after)["covariates"] == [] and claim(after)["value"]
    # positive control: the plan before the change foresaw the claim of its own design
    assert claim(before)["covariates"] != []
    fitted = next(h["program"] for h in after.hypotheses if h["id"] == hid)
    assert fitted["complete_on"]
    diagnosis = after.design_diagnosis
    release_id = diagnosis["hypotheses"][hid]["twin"]["releases"][0]
    release = next(r["args"] for r in diagnosis["releases"] if r["id"] == release_id)
    assert set(fitted["complete_on"]) <= {c["name"] for c in release["columns"]}
    assert set(release["rows"]["parts"]) == {"exploration", "reserve"}


def test_a_hypothesis_with_no_diagnosis_keeps_the_runs_confirmation_rows_in_the_plan(tmp_path):
    from logos_experiment_design.report.render import render_sap
    from logos_experiment_design.workspace import part_rows

    _, ws, _ = _built(tmp_path)
    with bound_workspace(ws):
        plan = assemble(ws)
        n = part_rows(ws, "confirmation", complete=True)
    hid = plan.hypotheses[0]["id"]
    diagnosed = plan.design_diagnosis
    undiagnosed = plan.model_copy(update={"design_diagnosis": {**diagnosed, "hypotheses": {}}})

    def cells(p):
        row = next(r for r in render_sap(p).splitlines() if r.startswith(f"| {hid} |"))
        return [c.strip() for c in row.strip("|").split("|")]

    assert n and diagnosed["split"]["n_confirmation"] == n
    assert cells(undiagnosed)[3] == str(n)


def test_confirmation_projection_keeps_the_complete_case_fraction(tmp_path):
    from logos_experiment_design.workbench.outlook import projected

    _, ws = world.world(tmp_path)
    ws.put("split", {"sizes": {"exploration": 400, "confirmation": 600}}, state.Actor.code)
    exploration = {"estimate": 0.5, "ci_low": 0.108, "ci_high": 0.892, "n_rows": 400}
    full = projected(ws, {**exploration, "n_used": 400})
    filtered = projected(ws, {**exploration, "n_used": 80})
    expected_se = 0.2 * (80 / 120) ** 0.5
    assert full["se"] == pytest.approx(expected_se, abs=1e-5)
    assert filtered["se"] == pytest.approx(expected_se, abs=1e-5)
    assert filtered["ci_low"] == pytest.approx(0.5 - 0.392 * (80 / 120) ** 0.5)


def test_the_first_answer_job_names_no_part_but_the_exploration_split(tmp_path):
    ctx, ws, _ = _built(tmp_path)
    jobs = [j for j in ctx.sent if j.table.calls[0].op == "estimate"]
    # one first answer per hypothesis, and two more for each design that adjusts: the same
    # design with no adjustment, and with the wide set
    adjusting = sum(1 for p in ws.get("programs").values() if p["covariates"])
    assert len(jobs) == 3 + 2 * adjusting
    for job in jobs:
        call = job.table.calls[0]
        assert "parts" not in call.args["split"] and "rows" not in call.args
        assert job.table.unsealed is False


def test_a_family_computed_once_can_be_picked_and_the_sap_says_so(tmp_path):
    # H3 asks about a nominal outcome (EdLevel), so its menu offers mcnemar, which no second path
    # covers
    body = world.set_dict()
    h3 = body["hypotheses"][2]
    h3["outcome"] = ["EdLevel"]
    h3["variables"] = [v if v != "JobSat" else "EdLevel" for v in h3["variables"]]
    _, ws, _ = _built(tmp_path / "menu", hypothesis_set=body)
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
    _, built, _ = _built(tmp_path / "pick", hypothesis_set=body, pick=pick)
    assert built.get("programs")[hid]["family"] == family
    item = next(i for i in assemble(built).hypotheses if i["id"] == hid)
    assert item["second_path"] == "computed_once"


def test_the_twin_of_an_outcome_a_transform_makes_reads_the_column_the_transform_reads(tmp_path):
    from logos_engine.harness import Actor

    from logos_experiment_design.workbench import build

    ctx, ws, _ = _built(tmp_path)
    program = ws.get("programs")["H1"]
    scored = {
        **program,
        "outcome": ["JobSat_score"],
        "transforms": [
            *program["transforms"],
            {"kind": "zscore", "variables": ["JobSat"], "levels": [], "into": "JobSat_score"},
        ],
    }
    ws.put("programs", {**ws.get("programs"), "H1": scored}, Actor.code)
    state.drop_gaps(ws, "diagnosis_not_done", "H1")
    with bound_workspace(ws):
        made = build._light_diagnosis(ctx, ws, "H1")
    assert made is not None
    held = [g for g in state.stored_gaps(ws) if g["field"] == "H1"]
    assert "diagnosis_not_done" not in {g["kind"] for g in held}
    assert ws.get("diagnosis")["H1"]["golden"]["estimate"].get("not_computed") is None
    twin = ws.get("diagnosis")["H1"]["twin"]  # the light twin states its fidelity and its reach
    assert twin["fidelity"]
    assert twin["scope"]["depth"] == "light" and twin["scope"]["cannot_check"]


def test_a_covariate_that_a_transform_renames_into_the_outcome_is_refused(tmp_path):
    """The outcome under another name (JobSat -> JobSat_score) may not also adjust the estimate."""
    from logos_experiment_design import programs

    _, ws, _ = _built(tmp_path)
    program = ws.get("programs")["H1"]
    scored = {
        **program,
        "outcome": ["JobSat_score"],
        "transforms": [
            *program["transforms"],
            {"kind": "scale_mean", "variables": ["JobSat"], "levels": [], "into": "JobSat_score"},
        ],
    }
    own = [c for c in program["covariates"] if c != "JobSat"]
    clean = programs.problems(ws, "H1", {**scored, "covariates": own})
    # positive control: the same program without the source column adds no problem
    assert programs.problems(ws, "H1", {**scored, "covariates": [*own, "JobSat"]}) != clean
    assert len(programs.problems(ws, "H1", {**scored, "covariates": [*own, "JobSat"]})) == (
        len(clean) + 1
    )


def test_a_confounder_role_stands_only_on_a_confirmed_order_and_every_adjusted_column_has_a_ground(
    tmp_path,
):
    """An agent's role confounder is a proposed one while nobody confirmed the column came before
    the exposure; each column the plan adjusts for states its role, who gave it, its ground and
    whether its order is confirmed."""
    from logos_experiment_design import timing

    ctx, ws, _ = _built(tmp_path)
    grounds = timing.covariate_grounds(ws, "H1")
    assert grounds  # positive control: the default set adjusts for some column
    for row in grounds.values():
        assert {"role", "by", "ground", "timing"} <= set(row)
        if row["role"] == "confounder":
            assert row["timing"] == "confirmed"
    opened = next(iter(grounds))
    earlier = grounds[opened]
    world.open_timeline(ws, opened)
    if earlier["by"] == "code":  # a ground that rests on the timeline goes when the timeline does
        assert timing.covariate_grounds(ws, "H1")[opened]["ground"] != earlier["ground"]
    assert ledger.role_words(ws, "H1", opened, "confounder") == ledger.PROPOSED_CONFOUNDER
    assert timing.covariate_grounds(ws, "H1")[opened]["timing"] != "confirmed"


def test_a_design_that_does_not_adjust_still_asks_the_timing_of_a_column_related_to_its_exposure(
    tmp_path, monkeypatch
):
    """A hypothesis whose family does not adjust is not left out of the timing question: the
    related column is ranked for the researcher, and the lock question says it stays unadjusted."""
    from logos_experiment_design import timing
    from logos_experiment_design.families import ADJUSTING
    from logos_experiment_design.tools.lock import confirm_words
    from logos_experiment_design.workspace import mapping

    ctx, ws, _ = _built(tmp_path)
    program = mapping(ws, "programs")["H1"]
    plain = next(f for f in _all_families() if f not in {a.value for a in ADJUSTING})
    ws.put("programs", {**ws.get("programs"), "H1": {**program, "family": plain}}, state.Actor.code)
    column = "ZZ_unplaced"
    with bound_workspace(ws):
        assert column not in {r.column for r in timing.ranked_columns(ws)}  # control
        monkeypatch.setattr(
            timing, "impact_of", lambda _ws, hid: {column: 0.01} if hid == "H1" else {}
        )
        assert "H1" in next(r for r in timing.ranked_columns(ws) if r.column == column).hypotheses
        assert timing.unadjusted_columns(ws, "H1") == [column]
        assert column in confirm_words(ws)


def _all_families():
    from logos_experiment_design.families import _F

    return [f.value for f in _F]


def _rate_world(
    tmp_path,
    claim_type="association",
    *,
    measures=None,
    family="linear_regression",
    drop=(),
    raw_pair=False,
    outcome="ConvertedCompYearly",
):
    """H2 asks whether more satisfaction goes with more pay; the question is about satisfaction per
    year of experience, which no column holds."""
    body = world.set_dict()
    for h in body["hypotheses"]:  # no hypothesis has JobSat as its outcome
        h["outcome"] = ["ConvertedCompYearly"]
        h["variables"] = [v if v != "JobSat" else "ConvertedCompYearly" for v in h["variables"]]
    h2 = body["hypotheses"][1]
    h2["outcome"] = [outcome]
    if outcome == "RemoteWork":
        body["hypotheses"][0]["exposure"] = ["WorkExp"]
    h2["variables"] = list(dict.fromkeys([*h2["variables"], outcome]))
    h2["exposure"] = ["JobSat", "WorkExp"] if raw_pair else ["JobSat"]
    h2["variables"] = ["JobSat", *[v for v in h2["variables"] if v != "RemoteWork"]]
    h2["claim_type"] = claim_type
    if claim_type == "causal":
        h2["covariates"] = ["OrgSize", "Age"]
    pick = {"H1": "linear_regression", "H2": family, "H3": "linear_regression"}
    snapshot = _snapshot(measures=measures) if measures else None
    return _built(tmp_path, snapshot=snapshot, hypothesis_set=body, pick=pick, drop_default=drop)


@pytest.mark.parametrize("claim_type", ["association", "causal"])
@pytest.mark.parametrize(
    ("raw_pair", "outcome", "event"),
    [
        (False, "ConvertedCompYearly", None),
        (True, "ConvertedCompYearly", None),
        (True, "RemoteWork", "Remote"),
        (True, "RemoteWork", None),
        (True, "EdLevel", "Master"),
        (True, "EdLevel", None),
    ],
)
def test_a_derived_exposure_is_the_exposure_of_the_plan_and_the_lock_lists_it_as_the_agents(
    tmp_path, claim_type, raw_pair, outcome, event
):
    """The agent derives the exposure of H2 as a ratio: the estimand, the program and the plan name
    the derived column, the program holds the transform, and the lock question lists the choice as
    the agent's, with its reason."""
    from logos_contract.handoff_decisions import in_force

    from logos_experiment_design.plan import lock_for

    ctx, ws, _ = _rate_world(tmp_path, claim_type, raw_pair=raw_pair, outcome=outcome)
    if event is not None:
        ws.put(state.EVENTS, {**(ws.get(state.EVENTS) or {}), "H2": event}, state.Actor.code)
    into, why = "JobSat_per_year", "the claim is about satisfaction for each year worked"
    send = {"hypothesis_id": "H2", "kind": "ratio", "variables": ["JobSat", "WorkExp"]}
    send["into"] = into
    # positive control: a name the table already has is refused and nothing changes
    refused = world.call(ctx, ws, "derive_variable", **{**send, "into": "WorkExp"}, reason=why)
    assert "error" in refused and ws.get("derived_choices") is None
    if raw_pair:
        assert ws.get("programs").get("H2") is None
        assert ws.get(state.MENU)["H2"] == []
        # A failed first design must not publish partial estimands or disturb other hypotheses.
        prior = {
            name: ws.get(name)
            for name in (
                "estimands",
                "protocols",
                "dags",
                "programs",
                "robustness",
                "decision_rules",
                "diagnosis",
                state.FIRST_ANSWERS,
                state.TRIED,
                state.KEY,
                state.MENU,
                "families",
                "measures",
                state.GAPS,
                state.EVENT_OPTIONS,
                state.EVENTS,
            )
        }
        shifts = ws.get("unit_shifts")
        ws.put(
            "unit_shifts",
            [{"column": "JobSat", "by": "Country", "levels": ["US"]}],
            state.Actor.code,
        )
        failed = world.call(ctx, ws, "derive_variable", **send, reason=why)
        assert "error" in failed
        assert ws.get("derived_choices").get("H2") is None
        for name, value in prior.items():
            assert ws.get(name) == value, name
        ws.put("unit_shifts", shifts, state.Actor.code)
    else:
        assert ws.get("programs")["H2"]["exposure"] == ["JobSat"]
    made = world.call(ctx, ws, "derive_variable", **send, reason=why)
    if outcome == "EdLevel" and event is None:
        assert "error" in made
        assert ws.get("programs").get("H2") is None
        assert "H2" not in (ws.get(state.EVENTS) or {})
        return
    assert "error" not in made, made
    program = ws.get("programs")["H2"]
    assert program["exposure"] == [into]
    if outcome != "ConvertedCompYearly":
        labels = ws.get(state.EVENT_OPTIONS)["H2"]
        assert event in labels if event is not None else len(labels) == 2
        assert ws.get(state.EVENTS)["H2"] == (event if event is not None else labels[-1])
        assert program["family"] == "logistic_regression"
        if event is None:
            assert any(
                g["kind"] == state.EVENT_NOT_CHOSEN and g["field"] == "H2"
                for g in state.stored_gaps(ws)
            )
        if len(labels) == 2:
            assert program["event_level"] == ws.get(state.EVENTS)["H2"]
        else:
            assert program["event_level"] == "1"
    assert ws.get("estimands")["H2"]["exposure"] == {"variable": into, "contrast": "per unit"}
    assert {"kind": "ratio", "variables": ["JobSat", "WorkExp"], "into": into} in [
        {k: t[k] for k in ("kind", "variables", "into")} for t in program["transforms"]
    ]
    assert ws.get(state.FIRST_ANSWERS)["H2"].get("estimate") is not None
    assert not [g for g in state.stored_gaps(ws) if g["kind"] == "design_not_built"]
    if claim_type == "causal":
        dag = ws.get("dags")["H2"]
        assert [into, outcome] in [list(e) for e in dag["edges"]]
        assert "WorkExp" not in dag["adjustment_set"] and "JobSat" not in dag["adjustment_set"]
    with bound_workspace(ws):
        record = in_force(ledger.records(ws), EXPOSURE_FORM, "H2")
        listed = {r["id"]: r for r in ledger.plan_records(ws)}
        plan = assemble(ws)
        lock = lock_for(ws, plan, "researcher", "2026-01-01T00:00:00Z")
    assert (record.by, record.value) == ("agent", "ratio") and why in record.reason
    assert listed[record.id]["by"] == "agent" and listed[record.id]["subject"] == "H2"
    item = next(h for h in plan.hypotheses if h["id"] == "H2")
    assert item["program"]["exposure"] == [into] and lock.program_hash
    # Invalid and repeated requests leave the derived program and its family consistent.
    menu = ws.get(state.MENU)["H2"]
    refused = world.call(ctx, ws, "derive_variable", **{**send, "into": "WorkExp"}, reason=why)
    assert "error" in refused
    repeated = world.call(ctx, ws, "derive_variable", **send, reason=why)
    assert "error" not in repeated, repeated
    assert ws.get("programs")["H2"] == program
    assert ws.get(state.MENU)["H2"] == menu
    removed = world.call(ctx, ws, "derive_variable", **send, reason=why, remove=True)
    if raw_pair:
        # Removing the ratio cannot produce a raw design: the valid ratio is restored.
        assert "error" in removed
        assert ws.get("programs")["H2"] == program
        assert ws.get(state.MENU)["H2"] == menu
        assert ws.get(state.KEY)["families"]["H2"] == program["family"]
        assert ws.get("derived_choices")["H2"]["into"] == into
        if outcome == "RemoteWork" and event is None:
            assert any(
                g["kind"] == state.EVENT_NOT_CHOSEN and g["field"] == "H2"
                for g in state.stored_gaps(ws)
            )
    else:
        assert "error" not in removed, removed
        assert ws.get("programs")["H2"]["exposure"] == ["JobSat"]


def test_a_derived_exposure_takes_the_menu_of_a_scale_and_the_family_that_no_longer_fits_goes(
    tmp_path,
):
    """H2 is built on an ordered exposure with a family of two groups; the derived column is a
    number on a scale, so the menu offers the families of a scale, code takes the first of them in
    place of the family that cannot read a number, and takes the raw column's menu back when the
    derived column is taken away."""
    from logos_experiment_design.families import takes_number

    ctx, ws, _ = _rate_world(
        tmp_path, measures={"JobSat": "ordinal"}, family="mean_difference", drop=("H2",)
    )
    assert ws.get("programs")["H2"]["family"] == "mean_difference"  # control: it was on the menu
    into = "JobSat_per_year"
    send = {
        "hypothesis_id": "H2",
        "kind": "ratio",
        "variables": ["JobSat", "WorkExp"],
        "into": into,
    }
    why = "the claim is about satisfaction for each year worked"
    made = world.call(ctx, ws, "derive_variable", **send, reason=why)
    assert "error" not in made, made
    menu = {o["family"] for o in ws.get(state.MENU)["H2"]}
    program = ws.get("programs")["H2"]
    assert menu and all(takes_number(f) for f in menu)
    assert program["exposure"] == ["JobSat_per_year"] and program["family"] in menu
    assert any(
        g["kind"] == state.FAMILY_NOT_CHOSEN and g["field"] == "H2" for g in state.stored_gaps(ws)
    )
    assert "error" not in world.call(ctx, ws, "derive_variable", **send, reason=why, remove=True)
    assert "mean_difference" in {o["family"] for o in ws.get(state.MENU)["H2"]}
    assert ws.get("programs")["H2"]["exposure"] == ["JobSat"]


@pytest.mark.parametrize(
    ("answers", "rules", "built", "locked"),
    [
        # the researcher read the 0s of a covariate as missing: code sets the rule from the answer
        # and the lock adds their own line; a column of words has no number to read
        (
            [{"column": "WorkExp", "codes": [0.0]}, {"column": "Age", "codes": [0.0]}],
            [{"variable": "WorkExp", "codes": [0.0], "source": "suspect_code:WorkExp"}],
            [("code", "standing")],
            [("code", "standing"), ("researcher", "confirmed")],
        ),
        # control: no answer to read as missing, no rule and no record
        ([], [], [], []),
    ],
)
def test_a_code_the_researcher_read_as_missing_is_a_rule_of_the_locked_program(
    tmp_path, answers, rules, built, locked
):
    from logos_contract.handoff_decisions import ROWS_KEPT

    from logos_experiment_design.workspace import put

    ctx, ws = world.world(tmp_path)
    put(ws, "missing_code_answers", answers)

    def lines():
        return [
            (r.by, r.status)
            for r in ledger.records(ws)
            if r.kind == ROWS_KEPT and r.subject == "H1:codes:WorkExp"
        ]

    world.fill(ctx, ws, until="levels")
    assert ws.get("programs")["H1"].get("missing_codes", []) == rules
    assert lines() == built
    world.fill(ctx, ws, until="lock", resume="levels")
    assert "error" not in world.lock(ctx, ws)
    assert lines() == locked
    with bound_workspace(ws):
        held = next(h for h in assemble(ws).hypotheses if h["id"] == "H1")["program"]
    assert held.get("missing_codes", []) == rules


def test_only_a_missing_answer_with_a_number_is_a_code_read_as_missing():
    from logos_experiment_design.prelude import _missing_code_answers

    def said(column, values):
        return {"kind": "suspect_code", "column": column, "answer": {"values": values}}

    body = {
        "confirmations": [
            said("bmi", {"0": "missing", "99": "keep"}),
            said("age", {"0": "keep"}),
            said("glucose", {"zero": "missing"}),
            {"kind": "outcome_floor", "column": "g3", "answer": {"status": "exclude"}},
        ]
    }
    assert _missing_code_answers(body) == [{"column": "bmi", "codes": [0.0]}]


def test_a_covariate_the_hypothesis_states_starts_the_set_or_is_held_out_with_a_reason(tmp_path):
    from logos_experiment_design import covariates
    from logos_experiment_design.workspace import hypothesis_of, variables_of

    body = world.set_dict()
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
    _, plain = world.world(tmp_path / "a", snapshot=_snapshot(), hypothesis_set=body, chosen=())
    h2 = hypothesis_of(plain, "H2")
    ends = h2["exposure"][0]
    # a column code's own default leaves out: stated, it still starts the set
    extra = next(
        c
        for c in variables_of(plain)
        if c not in covariates.default_of(plain, "H2")
        and covariates.held_out_reason(plain, h2, c) is None
        and c not in covariates.stated_of(plain, h2)
    )
    body["hypotheses"][1]["covariates"] = [extra, ends]
    _, ws = world.world(tmp_path / "b", snapshot=_snapshot(), hypothesis_set=body, chosen=())
    record = covariates.record_of(ws, "H2")
    held = {item["column"]: item["why"] for item in record["held_out"]}
    assert record["stated"] == [extra, ends]
    assert extra in record["chosen"] and extra not in held
    assert held[ends] == "it is the exposure or the outcome of this hypothesis"
    assert ends not in record["chosen"]
    assert any(ends in line for line in covariates.limitation_texts(ws, "H2"))


def test_the_agent_orders_a_text_exposure_the_card_gives_no_order_for(tmp_path):
    body = world.set_dict()
    h2 = body["hypotheses"][1]
    h2["exposure"] = ["OrgSize"]
    h2["variables"] = [
        "OrgSize",
        *[v for v in h2["variables"] if v not in ("RemoteWork", "OrgSize")],
    ]
    h2["covariates"] = [v for v in h2["covariates"] if v != "OrgSize"]
    snapshot = _snapshot(measures={"OrgSize": "ordinal"})
    pick = {hid: "linear_regression" for hid in ("H1", "H2", "H3")}
    ctx, ws, _ = _built(tmp_path, snapshot=snapshot, hypothesis_set=body, pick=pick)
    scale = ["Small", "Medium", "Large"]
    refused = world.call(
        ctx,
        ws,
        "set_comparison",
        hypothesis_id="H2",
        form="per_step",
        order=["Small", "Large"],
        reason="company size runs from small to large",
    )
    assert refused.get("ok") is not True, refused
    done = world.call(
        ctx,
        ws,
        "set_comparison",
        hypothesis_id="H2",
        form="per_step",
        order=scale,
        reason="company size runs from small to large",
    )
    assert done.get("ok"), done
    transform = ws.get("programs")["H2"]["transforms"][-1]
    assert transform["scores"] == {"Small": 1.0, "Medium": 2.0, "Large": 3.0}
    with bound_workspace(ws):
        plan = assemble(ws)
    shown = next(h for h in plan.hypotheses if h["id"] == "H2")
    assert shown["program"]["transforms"][-1]["scores"] == transform["scores"]
    with bound_workspace(ws):
        ledger.sync(ws, "H2")
        record = in_force(ledger.records(ws), EXPOSURE_FORM, "H2")
    assert "Small < Medium < Large" in record.reason
    assert record.by == "agent"
