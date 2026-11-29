"""The test of each rival the plan names reads what the design stage locked and computes nothing of
its own: the locked design's result with its predictions, the design stage's reason that the table
cannot tell the rival, or an entry that says the plan holds no test."""

import pytest
from logos_contract.handoff import AnalysisPlan

from logos_execution.rivals import KEY, run_rival_tests
from tests.data.builders import program

ESTIMATE = {"value": 0.5, "ci_low": 0.1, "ci_high": 0.9, "metric": "mean_difference"}
FORK = {"estimate": {**ESTIMATE, "value": 0.2}}
PREDICTS = {"hypothesis": "the estimate stays", "rival": "the estimate falls to zero"}
DESIGNED = {"fork": "no_z", "experiment_id": "H1-fork-1", "predicts": PREDICTS}
EVALUE = {"point": 2.0}


class Held:
    """The part of the workspace the module reads: ``get`` and ``put``."""

    def __init__(self, plan, **objects):
        self.objects = {"plan": plan.model_dump(mode="json"), **objects}

    def get(self, name):
        return self.objects.get(name)

    def put(self, name, value, actor=None, **_):
        self.objects[name] = value


def _plan(rival):
    main = program().model_dump(mode="json")
    return AnalysisPlan(
        id="plan", version=1, hypotheses=[{"id": "H1", "program": main, "rivals": [rival]}]
    )


@pytest.mark.parametrize(
    ("rival", "results", "test", "keys"),
    [
        (
            {"kind": "mediator", "statement": "acts through z", "test": DESIGNED},
            {"H1-main": {"estimate": ESTIMATE}, "H1-fork-1": FORK},
            "designed",
            {"fork", "experiment_id", "predicts", "planned", "result", "computed_once"},
        ),
        (
            {"kind": "mediator", "statement": "acts through z", "test": DESIGNED},
            {"H1-main": {"estimate": ESTIMATE}},
            "gap",
            {"reason"},
        ),
        (
            {"kind": "selection", "statement": "one site", "test": {"none": "no column of it"}},
            {},
            "not_testable",
            {"reason"},
        ),
        (
            {"kind": "mediator", "statement": "acts through z", "test": DESIGNED},
            {"H1-fork-1": FORK},
            "gap",
            {"reason"},
        ),
        (
            {"kind": "confounder", "statement": "unmeasured", "test": {"none": "no column of it"}},
            {},
            "not_testable",
            {"reason", "evalue"},
        ),
        ({"kind": "selection", "statement": "one site", "columns": ["s"]}, {}, "gap", {"reason"}),
        ({"kind": "confounder", "statement": "unmeasured"}, {}, "evalue", {"evalue"}),
    ],
    ids=[
        "designed",
        "locked test without a result",
        "no main estimate",
        "reason and E-value",
        "reason",
        "no test",
        "unmeasured cause",
    ],
)
def test_each_rival_reads_what_the_plan_locked_for_it(rival, results, test, keys):
    held = Held(_plan(rival), results=results, evalues={"H1": EVALUE})
    run_rival_tests(held)
    (entry,) = held.objects[KEY]
    assert entry["test"] == test
    assert keys <= set(entry)
    if test == "designed":
        assert entry["result"] == FORK and entry["planned"] == ESTIMATE
        assert entry["predicts"] == PREDICTS


def test_a_missing_main_estimate_and_a_missing_locked_result_are_told_apart():
    rival = {"kind": "mediator", "statement": "acts through z", "test": DESIGNED}
    reasons = []
    for results in ({"H1-main": {"estimate": ESTIMATE}}, {"H1-fork-1": FORK}):
        held = Held(_plan(rival), results=results)
        run_rival_tests(held)
        reasons.append(held.objects[KEY][0]["reason"])
    assert reasons[0] != reasons[1]


@pytest.mark.parametrize(
    ("interval", "region"),
    [((2.2, 5.0), "hypothesis"), ((-0.3, 0.4), "rival"), ((-0.3, 2.5), "unresolved")],
)
def test_a_locked_contrast_reads_the_region_the_interval_fell_in(interval, region):
    contrast = {
        "quantity": "estimate",
        "unit": "points",
        "rows": "confirmation",
        "hypothesis": {"low": 2.0, "high": None, "expected": 4.0},
        "rival": {"low": -0.5, "high": 0.5, "expected": 0.0},
    }
    told = {**DESIGNED, "contrast": contrast}
    low, high = interval
    fork = {"estimate": {**ESTIMATE, "ci_low": low, "ci_high": high}}
    rival = {"kind": "mediator", "statement": "acts through z", "test": told}
    held = Held(_plan(rival), results={"H1-main": {"estimate": ESTIMATE}, "H1-fork-1": fork})
    run_rival_tests(held)
    (entry,) = held.objects[KEY]
    assert entry["test"] == "designed" and entry["region"] == region
    # a plan that locked no regions reads none (positive control for the absence)
    bare = Held(
        _plan({**rival, "test": DESIGNED}),
        results={"H1-main": {"estimate": ESTIMATE}, "H1-fork-1": fork},
    )
    run_rival_tests(bare)
    assert "region" not in bare.objects[KEY][0]
