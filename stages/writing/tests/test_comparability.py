"""A prior study's result stands beside this study's only on a measure the Writing Bank's metric
entries show to be comparable, and two analyses of one data set are not independent evidence.

The stored run v129 set Andika Putra (2025), who reported recall for the dropout class, beside a
gain in recall at 20% flagged, and its paper said the two studies "share the data set, outcome and
metric": code matched the word "recall" in both. The bank's entry for recall says it does not
support "performance at another threshold"."""

from __future__ import annotations

from types import SimpleNamespace

from logos_writing.cards import CardAtom
from logos_writing.comparability import classify, metric_ref, same_data
from logos_writing.synthesis import (
    Attribute,
    Comparison,
    SynthesisPlan,
    annotate,
    comparable_results,
    plan_problems,
)
from logos_writing.verbalize import comparison_bounds_sentence

from .support.data import bank_metrics
from .test_argument_steps import PKG, RECALL, STATEMENTS_OF_RUN, _atom

METRICS = bank_metrics()

DATA = _atom(
    "card-andika",
    "andikaputra2025",
    1,
    "The public dataset “Predict Students’ Dropout and Academic Success” (n = 4,424).",
    kind="data",
)
METRIC_ATOM = _atom(
    "card-andika",
    "andikaputra2025",
    1,
    "Accuracy, precision/recall/F1score for the dropout class, balanced accuracy, and ROC-AUC.",
    kind="metrics",
)


def _ref(text: str):
    return metric_ref(text, METRICS)


def test_recall_and_recall_at_k_compare_in_direction_only():
    mine, theirs = _ref("Recall at 20% flagged"), _ref("recall for the dropout class")
    assert (mine.entry_id, mine.point) == ("met.recall-at-k", "20%")
    assert (theirs.entry_id, theirs.scope) == ("met.recall", "dropout")
    classed = classify(mine, theirs, METRICS)
    assert classed.comparability == "direction"
    assert "Recall" in classed.reason


def test_the_same_metric_at_the_same_point_compares_in_size():
    classed = classify(_ref("recall at 20% flagged"), _ref("recall at 20% flagged"), METRICS)
    assert classed.comparability == "size"


def test_a_class_scoped_recall_and_a_macro_recall_compare_in_direction_only():
    classed = classify(_ref("recall for the dropout class"), _ref("macro recall"), METRICS)
    assert classed.comparability == "direction"


def test_odds_ratios_adjusted_for_different_sets_compare_in_direction_only():
    mine, theirs = _ref("log_odds_ratio of Target = Dropout"), _ref("an odds ratio of 0.62")
    assert mine.entry_id == theirs.entry_id == "met.odds-ratio"
    assert classify(mine, theirs, METRICS).comparability == "direction"
    assert classify(mine, theirs, METRICS, same_adjustment=True).comparability == "size"


def test_a_metric_the_bank_does_not_name_is_unclear_and_never_compared():
    classed = classify(_ref("Recall at 20% flagged"), _ref("the students' persistence"), METRICS)
    assert classed.comparability == "unclear"


def test_the_word_or_never_names_an_odds_ratio():
    assert _ref("dropout or graduation").entry_id is None


def test_the_source_side_is_read_from_the_quote_not_the_card_summary():
    summary_only = CardAtom(
        "CARD:card-x.finding1", "card-x", "x2020", "finding", "recall rose to 0.8", ""
    )
    assert comparable_results([summary_only], STATEMENTS_OF_RUN, PKG, METRICS) == []


def test_without_bank_metrics_in_the_frame_no_result_is_compared():
    assert comparable_results([RECALL], STATEMENTS_OF_RUN, PKG) == []
    assert comparable_results([RECALL], STATEMENTS_OF_RUN, PKG, []) == []


def test_the_stored_runs_recall_card_is_compared_in_direction_only():
    pairs = comparable_results([RECALL], STATEMENTS_OF_RUN, PKG, METRICS)
    assert pairs and {p["comparability"] for p in pairs} == {"direction"}
    assert all(p["source"] == "andikaputra2025" for p in pairs)


def _comparison(**kw) -> Comparison:
    base = {
        "card_id": "card-andika",
        "hypothesis_id": "H1",
        "attributes": [
            Attribute(attribute="dataset", atom_id=DATA.atom_id, same=True),
            Attribute(attribute="outcome", atom_id=DATA.atom_id, same=True),
            Attribute(attribute="metric", atom_id=METRIC_ATOM.atom_id, same=True),
        ],
        "finding": RECALL.atom_id,
        "direction": "same",
        "relation": "additional_support",
        "statement_id": "CMP1",
    }
    return Comparison(**(base | kw))


def test_the_plan_records_the_metric_as_code_classified_it():
    plan = annotate(
        SynthesisPlan(comparisons=[_comparison()]), [RECALL, DATA, METRIC_ATOM], PKG, METRICS
    )
    (c,) = plan.comparisons
    assert c.comparability == "direction"
    metric = next(a for a in c.attributes if a.attribute == "metric")
    assert metric.same is False
    assert c.comparable  # compared, in direction only
    assert "this study" in c.metric_words


def test_a_locked_comparison_on_an_unrelated_metric_is_refused():
    # The bank relates the RMSE to no measure recall at k stands beside.
    f1 = _atom("card-andika", "andikaputra2025", 2, "The RMSE of the predicted grade was 0.31.")
    plan = annotate(
        SynthesisPlan(comparisons=[_comparison(finding=f1.atom_id)]), [f1, DATA], PKG, METRICS
    )
    keys = {"card-andika": "andikaputra2025"}
    told = plan_problems(plan, [f1, DATA], keys, {"H1"}, {("card-andika", "H1"): "CMP1"})
    assert any("another measure" in t for t in told)


def test_another_measure_of_the_same_performance_compares_in_direction_only():
    """The area under the ROC curve and recall at k are different measures; the bank relates
    both to recall. A prior result on one stands beside this study's on the other in direction,
    and the reason says their values are never set against each other."""
    by_name = {m["id"]: m for m in METRICS}
    assert "met.roc-auc" not in by_name["met.recall-at-k"]["related"]
    auc = metric_ref("ROC-AUC values were 0.836 and 0.917.", METRICS)
    mine = metric_ref("Recall at 20% flagged", METRICS)
    classed = classify(mine, auc, METRICS)
    assert classed.comparability == "direction"
    assert "the bank relates to Recall" in classed.reason
    assert (
        classify(mine, metric_ref("The RMSE was 0.31.", METRICS), METRICS).comparability == "none"
    )


def test_the_bounds_sentence_names_the_metric_difference_and_the_shared_data():
    plan = annotate(
        SynthesisPlan(comparisons=[_comparison()]), [RECALL, DATA, METRIC_ATOM], PKG, METRICS
    )
    (c,) = plan.comparisons
    said = comparison_bounds_sentence(c, "andikaputra2025")
    assert said is not None
    assert "share the data set, outcome and metric" not in said
    # The difference in measure is said by the two measures' names, in running case.
    assert said.startswith("Recall")
    assert "in that study and recall at 20% flagged in this one are different measures" in said
    assert "compared in direction, not in size" in said
    assert "not independent evidence" in said
    # What the source's sentences do not state is never said to be unreported by the study.
    assert "does not report" not in said


def _data(**kw):
    base = {"name": "data.csv", "citation": None, "doi": None, "uri": "", "version": None}
    return SimpleNamespace(**(base | kw))


def test_a_card_on_the_same_repository_dataset_is_flagged_same_data():
    named = _data(name="Predict Students' Dropout and Academic Success")
    assert same_data([DATA.quote], [named]) == "same"


def test_a_card_without_a_quoted_data_atom_is_unclear():
    named = _data(name="Predict Students' Dropout and Academic Success")
    assert same_data([], [named]) == "unclear"


def test_a_record_that_names_no_data_set_leaves_it_unclear():
    unnamed = _data(citation="none: own unpublished data", doi="none: own unpublished data")
    assert same_data([DATA.quote], [unnamed]) == "unclear"
