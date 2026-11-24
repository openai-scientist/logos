"""The workbench builds a valid design and a first answer in code: the family menu with its second
path, the choice of a family, the rival, the first answer on the exploration rows only, and the
checks that block the lock."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from logos_engine.harness import Actor, bound_workspace

from logos_experiment_design.plan import assemble
from logos_experiment_design.report.render import render_sap
from logos_experiment_design.timing import UNCONFIRMED_FORK
from logos_experiment_design.workbench import families, state
from logos_experiment_design.workspace import hypothesis_of, put
from tests.support import world

SPLIT = {"exploration": 0.3, "confirmation": 0.5, "reserve": 0.2}


def _snapshot(fractions: dict | None = SPLIT, **options) -> dict:
    snapshot = world.snapshot_dict(**options)
    if fractions is not None:
        snapshot["split"]["fractions"] = dict(fractions)
    return snapshot


def _built(tmp_path: Path, *, snapshot=None, hypothesis_set=None, pick=None, drop_default=()):
    """A workbench run after its prelude; ``pick`` is the model's answer of the family call."""
    from logos_experiment_design.workbench.prelude import prelude_workbench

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


@pytest.mark.parametrize(
    ("restricted", "covered"),
    [
        (None, {"Country", "EdLevel"}),
        ("sensitive", {"EdLevel"}),
        ("too many levels", {"EdLevel"}),
        ("too few complete", set()),
    ],
)
def test_local_workbench_rehearsal_release_covers_planned_timing_forks(
    tmp_path, restricted, covered
):
    from logos_experiment_design.workbench import build

    snapshot = _snapshot()
    snapshot["split"] = {"kind": "none", "fractions": {"confirmation": 1.0}}
    ctx, ws, _ = _built(tmp_path, snapshot=snapshot)
    ctx.params["dataset"]["storage"] = "local"
    # Country and EdLevel have unconfirmed timing and are outside the selected main adjustment.
    extra = {"Country", "EdLevel"}
    world.open_timeline(ws, *sorted(extra))
    world.judge_unplaced(ws, *sorted(extra))
    ws.put(
        state.ADJUSTMENT,
        {"H1": {"covariates": ["WorkExp"], "by": "agent", "reason": "Use years of experience."}},
        Actor.code,
    )
    snapshot = ws.get("snapshot")
    if restricted == "sensitive":
        snapshot = {**snapshot, "sensitive_columns": {"Country": "location"}}
    elif restricted == "too many levels":
        profile = {"columns": {"Country": {"levels_not_listed": 31}}}
        snapshot = {**snapshot, "table_profile": profile}
    elif restricted == "too few complete":
        host = ctx.jobs

        def sparse_joint_release(request):
            answer = host(request)
            (call,) = request.table.calls
            names = {c["name"] for c in call.args.get("columns", []) if isinstance(c, dict)}
            if call.op == "relations" and extra <= names:
                return answer.model_copy(update={"table": [{**answer.table[0], "complete": 90}]})
            return answer

        ctx.jobs = sparse_joint_release
    put(ws, "snapshot", snapshot, Actor.code)
    jobs_before = len(ctx.sent)
    with bound_workspace(ws):
        build.rebuild(ctx, ws, hypothesis_of(ws, "H1"))
        plan = assemble(ws)
    h1 = next(h for h in plan.hypotheses if h["id"] == "H1")
    assert extra.isdisjoint(h1["program"]["covariates"])
    forks = {f["name"]: f["program"] for f in plan.robustness["H1"]["forks"]}
    assert extra <= set(forks[UNCONFIRMED_FORK]["covariates"])
    diagnosis = plan.design_diagnosis
    (release_id,) = diagnosis["hypotheses"]["H1"]["twin"]["releases"]
    release = next(r for r in diagnosis["releases"] if r["id"] == release_id)
    assert release["node_job_id"]
    assert extra & set(release["columns"]) == covered
    assert extra & set(release["args"]["related"]) == covered
    assert "JobSat" not in release["args"]["related"]
    assert release["args"]["population"] == [] and "rows" not in release["args"]
    calls = [call for job in ctx.sent[jobs_before:] for call in job.table.calls]
    assert sum(call.op == "relations" and call.args == release["args"] for call in calls) == 1
    if restricted:
        assert any(restricted in gap["text"] for gap in plan.open_gaps if gap["field"] == "H1")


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


def test_the_first_answer_is_labelled_exploration_and_has_no_p_value(tmp_path):
    _, ws, _ = _built(tmp_path)
    answers = ws.get(state.FIRST_ANSWERS)
    assert set(answers) == {"H1", "H2", "H3"}
    for answer in answers.values():
        assert answer["label"] == "exploration"
        assert answer["ci_low"] < answer["estimate"] < answer["ci_high"]
        assert not any("p_value" in key or key == "p" for key in answer)
        assert 0 < answer["n_used"] <= answer["n_rows"]


def test_a_plan_whose_adjustment_changed_carries_the_foreseen_claim_of_its_new_design(tmp_path):
    from logos_experiment_design.tools.family import SetArgs, _set

    ctx, ws, _ = _built(tmp_path)
    hid = next(h for h, p in ws.get("programs").items() if p["covariates"])
    with bound_workspace(ws):
        before = assemble(ws)
        _set(ctx, SetArgs(hypothesis_id=hid, covariates=[], reason="x" * 30))
        after = assemble(ws)

    def claim(plan):
        found = next(h for h in plan.hypotheses if h["id"] == hid)
        return found["outlook"]["claim"]

    assert claim(after)["covariates"] == [] and claim(after)["value"]
    # positive control: the plan before the change foresaw the claim of its own design
    assert claim(before)["covariates"] != []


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
