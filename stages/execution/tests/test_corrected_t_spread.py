"""The corrected resampled t over the folds of repeated k-fold: its interval must be as wide as
the estimates spread. Two models that know nothing compared in ROC AUC on 1000 rows, 5 folds of
5 repeats: counted over all 25 folds, the interval implied a spread of 0.031 where the estimates
spread 0.037, and held 0 in 354 of 400 studies (the bench's calibration). Read with the degrees
of freedom of one repeat, it holds its 95%."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
rankdata = pytest.importorskip("scipy.stats").rankdata
StratifiedKFold = pytest.importorskip("sklearn.model_selection").StratifiedKFold

from logos_execution.evidence import corrected_t  # noqa: E402


def _auc(y, score):
    ranks = rankdata(score)
    yes = y.sum()
    return (ranks[y == 1].sum() - yes * (yes + 1) / 2) / (yes * (len(y) - yes))


def _study(rng):
    """The fold differences of a model that learns on noise against a constant one (AUC 0.5)."""
    x = rng.normal(size=(1000, 5))
    y = (rng.random(1000) < 0.113).astype(int)
    found = []
    for repeat in range(5):
        for train, test in StratifiedKFold(5, shuffle=True, random_state=repeat).split(x, y):
            yes, no = x[train][y[train] == 1], x[train][y[train] == 0]
            found.append(_auc(y[test], x[test] @ (yes.mean(0) - no.mean(0))) - 0.5)
    return found


def test_the_interval_over_repeated_folds_is_as_wide_as_the_estimates_spread():
    rng = np.random.default_rng(0)
    read = [corrected_t(_study(rng), 1 / 4, repeats=5) for _ in range(300)]
    estimates = np.array([e.estimate for e in read])
    bounds = np.array([e.interval() for e in read])
    implied = np.sqrt(np.mean(((bounds[:, 1] - bounds[:, 0]) / (2 * 1.959964)) ** 2))
    assert implied >= 0.95 * estimates.std(ddof=1)
    assert np.mean((bounds[:, 0] <= 0) & (bounds[:, 1] >= 0)) >= 0.93


def test_the_degrees_of_freedom_are_those_of_one_repeat():
    diffs = [0.01, 0.03, -0.02, 0.02, 0.00] * 5
    assert corrected_t(diffs, 1 / 4, repeats=5).df == 4
    assert corrected_t(diffs[:5], 1 / 4).df == 4


def _predict_protocol():
    from logos_design import fill
    from logos_design.model import ColumnFact, DataFacts, Decisions, Deviation, QuestionFacts

    data = DataFacts(
        handoff_schema_version="1.2", workspace_id="ws", data_version_id="dv",
        clean_version_id="cv", clean_sha256="a" * 64, rows=500, outcome="y",
        outcome_kind="binary", positive_class="yes",
        columns=[ColumnFact(name="y", role="outcome"), ColumnFact(name="x1")],
        constraints=[], readiness="exploration", looks=[], published=True,
    )  # fmt: skip
    question = QuestionFacts(
        object_id="q-1", version=1, status="approved", question_type="predict",
        text="Can x1 predict y?", looked="before", hypothesis={"id": "H1"},
    )  # fmt: skip
    decisions = Decisions(
        level="exploration", outcome="y", primary_metric="roc_auc", sesoi=0.01,
        known_before="Only the column list.", sesoi_basis="practical", sesoi_source="A test.",
    )  # fmt: skip
    quick = [Deviation(field="validation.tuning", standard_value="small_random_search",
                       value="none", reason="A test of Execution, not of the tuning.")]  # fmt: skip
    return fill(question, data, decisions, deviations=quick).protocol


def test_the_repeats_are_counted_on_the_folds_both_models_scored():
    """20 differences over 4 repeats (the reference lacks the fifth): 4 degrees of freedom, not
    the 3 the compared model's 5 repeats would give."""
    from logos_execution.plan import pairs
    from logos_execution.results import read

    protocol = _predict_protocol()
    compared, reference = pairs(protocol)[0]
    rng = np.random.default_rng(1)

    def folds(repeats):
        return [{"repeat": r, "fold": f, "roc_auc": float(rng.random())}
                for r in range(repeats) for f in range(5)]  # fmt: skip

    scores = {"configs": {c.id: folds(5) for c in protocol.matrix}}
    scores["configs"][reference] = folds(4)
    facts = {"rows": 500, "splits": [{"train": 400, "test": 100}] * 25}
    result = read(protocol, design="D", member="H1", part="development", facts=facts,
                  scores=scores)  # fmt: skip
    item = next(i for i in result.items if (i.compared, i.reference) == (compared, reference))
    assert len(item.evidence.values) == 20 and item.evidence.df == 4
