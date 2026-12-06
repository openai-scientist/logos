"""An outcome of more than two labels whose hypothesis is about one of them (spec 12): logistic
regression is on its menu, the model names the label, and the program reads that label against
all the others together through a binarize transform. Code never guesses the label."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from logos_engine.harness import bound_workspace

from logos_experiment_design.workbench import families, state
from logos_experiment_design.workbench.prelude import prelude_workbench
from tests.support import world

SPLIT = {"exploration": 0.3, "confirmation": 0.5, "reserve": 0.2}
#: EdLevel holds three labels: Secondary, Bachelor and Master.
OUTCOME = "EdLevel"


def _set() -> dict:
    """The fixture's set with H2 about one level of education: work experience against EdLevel."""
    body = world.set_dict()
    h2 = body["hypotheses"][1]
    h2["exposure"] = ["WorkExp"]
    h2["outcome"] = [OUTCOME]
    h2["variables"] = ["WorkExp", OUTCOME]
    return body


def _built(tmp_path: Path, answer):
    """A workbench run whose family call answers ``answer(menus, events)`` (None: no answer)."""
    return _world(tmp_path, answer)[1]


def _world(tmp_path: Path, answer):
    """The run context and the workspace of ``_built``."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    snapshot = world.snapshot_dict()
    snapshot["split"]["fractions"] = dict(SPLIT)
    ctx, ws = world.world(tmp_path, snapshot=snapshot, hypothesis_set=_set())

    def call(_ctx, _spec, **_kwargs):
        menus = ws.get(state.MENU) or {}
        events = ws.get(state.EVENT_OPTIONS) or {}
        out = answer({h: m for h, m in menus.items() if m}, events)
        return None if out is None else SimpleNamespace(output=out)

    saved = families.call_blocking
    families.call_blocking = call
    try:
        with bound_workspace(ws):
            prelude_workbench(ctx, ws)
    finally:
        families.call_blocking = saved
    return ctx, ws


def _pick_logistic(menus, events):
    picked = {
        h: next((o["family"] for o in m if o["family"] == "logistic_regression"), m[0]["family"])
        for h, m in menus.items()
    }
    named = {h: ("Master" if len(labels) > 2 else labels[-1]) for h, labels in events.items()}
    return families.Pick(families=picked, events=named)


def test_a_three_label_outcome_reads_the_named_label_against_the_others(tmp_path):
    ws = _built(tmp_path, _pick_logistic)
    labels = (ws.get(state.EVENT_OPTIONS) or {}).get("H2")
    assert labels is not None and sorted(labels) == ["Bachelor", "Master", "Secondary"]
    assert any(o["family"] == "logistic_regression" for o in ws.get(state.MENU)["H2"])
    program = ws.get("programs")["H2"]
    assert program["family"] == "logistic_regression"
    into = f"{OUTCOME} = Master"
    assert program["outcome"] == [into]
    assert program["event_level"] == "1"
    made = [
        {k: t.get(k) for k in ("kind", "variables", "levels", "into")}
        for t in program["transforms"]
    ]
    assert {"kind": "binarize", "variables": [OUTCOME], "levels": ["Master"], "into": into} in made
    assert not [g for g in state.stored_gaps(ws) if g["field"] == "H2" and g["kind"] == "no_family"]
    first = (ws.get("first_answers") or {})["H2"]
    assert first["metric"] == "log_odds_ratio" and first["estimate"] is not None
    # the estimand says what the program does: the named label against the other two
    summary = ws.get("estimands")["H2"]["summary_measure"]
    assert summary == (
        f"the log odds ratio that {OUTCOME} is Master, against all its other labels together "
        "(Bachelor, Secondary)"
    ) or summary == (
        f"the log odds ratio that {OUTCOME} is Master, against all its other labels together "
        "(Secondary, Bachelor)"
    )
    assert "higher outcome level" not in summary


def test_a_label_named_against_leaves_the_rows_of_the_third_label_out(tmp_path):
    def against_bachelor(menus, events):
        pick = _pick_logistic(menus, events)
        return pick.model_copy(update={"against": {"H2": ["Bachelor"]}})

    whole = (_built(tmp_path / "rest", _pick_logistic).get("first_answers") or {})["H2"]
    ws = _built(tmp_path / "against", against_bachelor)
    program = ws.get("programs")["H2"]
    binarize = next(t for t in program["transforms"] if t["kind"] == "binarize")
    assert binarize["levels"] == ["Master"] and binarize["against"] == ["Bachelor"]
    first = (ws.get("first_answers") or {})["H2"]
    # positive control: read against both other labels, the Secondary rows count too
    assert first["estimate"] is not None and 0 < first["n_used"] < whole["n_used"]
    summary = ws.get("estimands")["H2"]["summary_measure"]
    assert summary == f"the log odds ratio that {OUTCOME} is Master, against Bachelor"


def test_with_no_answer_no_label_of_several_is_guessed(tmp_path):
    ws = _built(tmp_path, lambda _menus, _events: None)
    program = (ws.get("programs") or {}).get("H2")
    assert program is None or program["family"] != "logistic_regression"
    assert "H2" not in (ws.get(state.EVENTS) or {})
    gaps = [g for g in state.stored_gaps(ws) if g["field"] == "H2"]
    assert any(g["kind"] == state.EVENT_NOT_CHOSEN and "'Master'" in g["text"] for g in gaps), gaps


def test_the_family_call_shows_what_the_hypothesis_says_of_its_outcome(tmp_path):
    asked: list[str] = []

    def answer(menus, events):
        return _pick_logistic(menus, events)

    tmp_path.mkdir(parents=True, exist_ok=True)
    snapshot = world.snapshot_dict()
    snapshot["split"]["fractions"] = dict(SPLIT)
    body = _set()
    h2 = body["hypotheses"][1]
    h2["statement"] = "Stated by the student: exposure WorkExp, outcome EdLevel; expects more."
    h2["claim_key"] = "experience|master_degree|>0"
    h2["draft_estimand"] = {
        **(h2.get("draft_estimand") or {}),
        "student_quote": "Who holds a Master?",
    }
    ctx, ws = world.world(tmp_path, snapshot=snapshot, hypothesis_set=body)

    def call(_ctx, _spec, **kwargs):
        asked.append(kwargs["task"])
        menus = ws.get(state.MENU) or {}
        return SimpleNamespace(
            output=answer({h: m for h, m in menus.items() if m}, ws.get(state.EVENT_OPTIONS) or {})
        )

    saved = families.call_blocking
    families.call_blocking = call
    try:
        with bound_workspace(ws):
            prelude_workbench(ctx, ws)
    finally:
        families.call_blocking = saved
    task = asked[0]
    assert "the outcome the hypothesis speaks of: master degree" in task
    assert "the researcher's question: Who holds a Master?" in task
    assert "read against the label you name" in task


def test_the_margin_reads_the_share_of_the_named_label_in_the_column_it_comes_from(tmp_path):
    from logos_experiment_design.tools import margin

    ctx, ws = _world(tmp_path, _pick_logistic)
    with bound_workspace(ws):
        found = margin.event_share(ctx, ws, "H2")
        lines = margin._points_lines(ws, "H2", *found)
    assert found is not None and found[0] == "Master" and 0 < found[1] < 1
    assert f"{OUTCOME} = Master" in lines[0]


def test_a_margin_in_points_is_converted_once_however_often_the_design_is_built(tmp_path):
    from logos_experiment_design import ledger
    from logos_experiment_design.tools import margin
    from logos_experiment_design.workbench import build
    from logos_experiment_design.workspace import hypothesis_of, mapping

    ctx, ws = _world(tmp_path, _pick_logistic)
    out = world.call(
        ctx,
        ws,
        "set_margin",
        proposals=[
            {
                "hypothesis_id": "H2",
                "source": "own",
                "value": 2.6,
                "unit": "percentage points",
                "reason": "x" * 25,
            }
        ],
    )
    assert out["results"][0]["decided_by"] == "agent"
    with bound_workspace(ws):
        share = margin.event_share(ctx, ws, "H2")
        assert share is not None
        expected = float(f"{margin.points_to_log_odds(share[1], 2.6):.4g}")
        # positive control: the first build reads the points as a log odds ratio
        assert mapping(ws, "decision_rules")["H2"]["sesoi"] == expected
        for _ in range(3):
            build.rebuild(ctx, ws, hypothesis_of(ws, "H2"))
            ledger.sync_all(ws)
        assert mapping(ws, "decision_rules")["H2"]["sesoi"] == expected
        assert ledger.margin_in_force(ws, "H2").value == 2.6


def test_an_own_margin_in_log_odds_is_read_as_log_odds_not_as_points(tmp_path):
    from logos_experiment_design.tools import margin
    from logos_experiment_design.workspace import mapping

    ctx, ws = _world(tmp_path, _pick_logistic)
    own = {"hypothesis_id": "H2", "source": "own", "value": 0.1175, "reason": "x" * 25}
    # with no unit the value is refused: read as points it is a margin far below the one meant
    out = world.call(ctx, ws, "set_margin", proposals=[own])
    assert "error" in out["results"][0]
    with bound_workspace(ws):
        assert mapping(ws, "decision_rules")["H2"]["sesoi"] is None
    out = world.call(ctx, ws, "set_margin", proposals=[{**own, "unit": "log odds ratio"}])
    assert out["results"][0]["decided_by"] == "agent"
    with bound_workspace(ws):
        share = margin.event_share(ctx, ws, "H2")
        assert share is not None
        # the stated size goes to points at two digits and back, so it returns near 0.1175
        sesoi = mapping(ws, "decision_rules")["H2"]["sesoi"]
        assert abs(sesoi - 0.1175) < 0.006, sesoi
        assert sesoi > 10 * margin.points_to_log_odds(share[1], 0.1175)
