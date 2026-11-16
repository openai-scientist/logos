"""After the unseal code tests each rival explanation the plan names: a confounder the plan adjusts
for is dropped, a step on the way is added, a cause no column measures reads the E-value, and a
rival the rows cannot test says why. Every test is post hoc and computed once, and none changes a
verdict, a grade or an assessment."""

import pytest

from logos_execution import handoff
from logos_execution.report.student import check_lines
from logos_execution.tools import interpret
from logos_execution.workspace import listing, plan_of, put
from tests.support import world

RIVALS = [
    {"statement": "age shapes both", "kind": "confounder", "columns": ["age"], "handled": True},
    {"statement": "site carries it", "kind": "mediator", "columns": ["site"], "handled": False},
    {
        "statement": "a cause no column measures",
        "kind": "confounder",
        "columns": [],
        "handled": False,
    },
    {"statement": "y came first", "kind": "reverse_order", "columns": [], "handled": False},
    {"statement": "y drives itself", "kind": "confounder", "columns": ["y"], "handled": False},
]


@pytest.fixture(scope="module")
def w(tmp_path_factory):
    return world.build(tmp_path_factory.mktemp("rivals"))


def _unsealed(w, rivals):
    ctx, ws = world.prepared(w)
    raw = plan_of(ws).model_dump(mode="json")
    raw["hypotheses"][0]["rivals"] = rivals
    put(ws, "plan", raw)
    assert world.call(ctx, ws, "request_unseal")["ok"]
    return ctx, ws


@pytest.fixture(scope="module")
def tested(w):
    return _unsealed(w, RIVALS)


def test_each_rival_of_the_plan_gets_the_test_its_kind_and_columns_allow(tested):
    _, ws = tested
    found = {e["rival"]["statement"]: e for e in listing(ws, "rival_tests")}
    assert [e["id"] for e in listing(ws, "rival_tests")] == [f"H1.rival{i}" for i in range(1, 6)]
    without, with_ = found["age shapes both"], found["site carries it"]
    assert (without["test"], without["covariates"]) == ("without", [])
    assert (with_["test"], with_["covariates"]) == ("with", ["age", "site"])
    for entry in (without, with_):
        assert entry["result"]["kind"] == "post_hoc" and entry["result"]["estimate"] is not None
        assert entry["planned"] == ws.get("results")["H1-main"]["estimate"]
        assert entry["computed_once"]
    assert found["a cause no column measures"]["evalue"] == ws.get("evalues")["H1"]
    assert found["y came first"]["test"] == "not_testable"
    assert found["y drives itself"]["test"] == "gap"
    assert "exposure or the outcome" in found["y drives itself"]["reason"]


def test_a_step_on_the_way_named_with_its_whole_path_is_tested_on_the_step(w):
    ctx, ws = world.prepared(w)
    program = plan_of(ws).model_dump(mode="json")["hypotheses"][0]["program"]
    path = ["site", *program["exposure"], *program["outcome"]]
    rival = {"statement": "x works through site", "kind": "mediator", "columns": path}
    _, ws = _unsealed(w, [{**rival, "handled": False}])
    (entry,) = listing(ws, "rival_tests")
    assert (entry["test"], entry["covariates"]) == ("with", ["age", "site"])
    assert entry["result"]["estimate"] is not None


def test_a_rival_test_changes_no_verdict_grade_or_assessment(w, tested):
    _, ws = tested
    _, plain = _unsealed(w, [])
    assert listing(plain, "rival_tests") == []
    for name in ("verdicts", "grades", "flags"):
        assert ws.get(name) == plain.get(name)
    # the assessment reads the plan's rivals, never the tests after the unseal
    _, own = _unsealed(w, RIVALS)
    layered = handoff.layered_verdicts(own)
    put(own, "rival_tests", [])
    assert handoff.layered_verdicts(own) == layered


def test_the_assessment_names_the_open_rivals_and_the_e_value(tested):
    _, ws = tested
    main = next(v for v in handoff.layered_verdicts(ws) if v["experiment_id"] == "H1-main")
    reason = main["assessment"]["reason"]
    assert "rivals_open" in main["assessment"]["codes"]
    assert "site carries it (a step on the way)" in reason
    assert "y came first (the reverse order)" in reason
    point = ws.get("evalues")["H1"]["point"]
    assert f"a risk ratio of at least {point:.3g}" in reason
    assert "age shapes both" not in reason


def test_the_student_report_and_the_interpretation_read_each_rival_test(tested):
    ctx, ws = tested
    bundle = handoff.build_bundle(ws)
    text = "\n".join(check_lines(bundle, plan_of(ws)))
    assert "- Claim assessment: supported." in text
    assert "- Rival: site carries it (a step on the way). Test: with site added" in text
    assert "Post hoc and computed once" in text
    assert "- Rival: y came first (the reverse order). Test: not testable on these rows" in text
    records = interpret.records_of(ws)["H1"]
    assert records["H1.rival2"]["kind"] == "rival"
    assert "site carries it" in records["H1.rival2"]["text"]


def test_explore_refuses_a_family_the_scan_cannot_fit_and_says_what_to_scan(w):
    ctx, ws = _unsealed(w, RIVALS)
    raw = plan_of(ws).model_dump(mode="json")
    raw["hypotheses"][0]["program"]["family"] = "logistic_regression"
    put(ws, "plan", raw)
    refused = world.call(ctx, ws, "explore", hypothesis_id="H1")
    assert "uses the family logistic_regression" in refused["error"]
    assert "scan H2 instead" in refused["error"]
    assert "read rival_tests" in refused["error"]


def test_a_rival_test_that_raises_is_a_gap_and_the_unseal_still_judges(w, monkeypatch):
    from logos_execution import rivals

    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(rivals, "program_result", broken)
    _, ws = _unsealed(w, RIVALS)
    found = {e["rival"]["statement"]: e for e in listing(ws, "rival_tests")}
    assert found["site carries it"]["test"] == "gap"
    assert found["site carries it"]["reason"] == "the test raised RuntimeError"
    assert {v["experiment_id"] for v in ws.get("verdicts")} >= {"H1-main", "H2-main"}
    # positive control: without the fault the same rival is computed
    monkeypatch.undo()
    _, fine = _unsealed(w, RIVALS)
    assert listing(fine, "rival_tests")[1]["test"] == "with"
