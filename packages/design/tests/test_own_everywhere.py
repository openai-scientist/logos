"""What a study needs and the standard does not have is written for it, in every question that fits
models: a model, a step, a metric. The rehearsal says if it works; no list says what is allowed."""

import pytest

from logos_design import fill
from logos_design.model import OwnMethod
from logos_design.own import code_problems
from logos_design.runfn import source
from tests.seeded_designs import clean_plans, tables
from tests.test_dry_run import _run

FACTORY = {
    "tree": "from sklearn.tree import DecisionTree{kind} as Tree\n"
    "    return Tree(max_depth=3, random_state=seed)",
    "mixture": "from sklearn.mixture import GaussianMixture\n"
    "    return GaussianMixture(3, random_state=seed)",
    "squash": "from sklearn.preprocessing import PowerTransformer\n    return PowerTransformer()",
}
COST = "def score(y, prediction):\n    return abs(y - prediction).sum()"


def _way(ident, kind, **more):
    return OwnMethod(id=ident, kind=kind, label=ident, learns=True, why="The study needs it.",
                     **more)  # fmt: skip


def _tried(tmp_path, qtype, ways, **chosen):
    _, question, data, decisions = next(x for x in clean_plans() if x[0] == qtype)
    filled = fill(question, data, decisions.model_copy(update={"own_methods": ways, **chosen}))
    assert not [p.message for p in filled.problems if p.code == "OWN_METHOD_INVALID"]
    v = filled.protocol.validation.model_copy(update={"tuning": "none"})
    protocol = filled.protocol.model_copy(update={"validation": v})
    text = source(protocol)
    for ident, body in FACTORY.items():
        kind = "Classifier" if data.outcome_kind == "binary" else "Regressor"
        text = text.replace(f'raise NotImplementedError("Implement {ident}")',
                            body.format(kind=kind))  # fmt: skip
    table = tables()[{"cluster": "gpa", "forecast": "sales"}.get(qtype, "bank")]
    dry, _ = _run(tmp_path, protocol, table, text)
    return protocol, dry


@pytest.mark.parametrize(("qtype", "way", "arms"), [
    ("forecast", _way("tree", "model"), None),
    ("cluster", _way("mixture", "model"), None),
    ("ablation", _way("squash", "step"), ["own:squash"]),
])  # fmt: skip
def test_a_method_of_the_study_runs_in_every_question_that_fits_models(tmp_path, qtype, way, arms):
    protocol, dry = _tried(tmp_path, qtype, [way], **({"arms": arms} if arms else {}))
    assert any(f"own:{way.id}" in (c.model, *c.steps) for c in protocol.matrix)
    assert dry.status == "passed", [p.message for p in dry.problems]


def test_a_metric_of_the_study_scores_the_models_and_says_its_better_side(tmp_path):
    cost = _way("calls_wasted", "metric", code=COST, lower_is_better=True)
    protocol, dry = _tried(tmp_path, "compare_methods", [cost], primary_metric="calls_wasted")
    assert dry.status == "passed", [p.message for p in dry.problems]
    assert protocol.analysis.primary_metric == "calls_wasted"
    assert not protocol.analysis.rule.higher_is_better
    why = next(c.why for c in protocol.choices if c.field == "primary_metric")
    assert why.startswith("calls_wasted: The study needs it.")


def test_a_metric_that_puts_a_mixed_up_answer_above_the_right_one_is_told(tmp_path):
    turned = _way("calls_wasted", "metric", code=COST)
    _, dry = _tried(tmp_path, "compare_methods", [turned], primary_metric="calls_wasted")
    assert dry.status == "failed"
    assert any("the right answers score 0" in p.message for p in dry.problems)


@pytest.mark.parametrize(("line", "free"), [
    ("from patsy import dmatrix", True), ("import warnings", True), ("import lifelines", True),
    ("import os", False), ("from pathlib import Path", False), ("import harness", False),
])  # fmt: skip
def test_a_library_is_free_and_only_what_reaches_files_or_programs_is_not(line, free):
    code = f"{line}\ndef estimate(rows, y, group, adjust_for):\n    return 0.0, 1.0, None"
    assert (code_problems(_way("way", "estimator", code=code)) == []) is free
