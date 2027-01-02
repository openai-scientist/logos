"""A gap the sources the paper read already answer goes back to be worded again.

RUN-011B: the gap said it was not known whether first-semester curricular units approved predict
the outcome in this data set, while the abstract of Praptomo (2026), which the stage had read, on
that data set, named those units among the most influential predictors."""

from __future__ import annotations

from types import SimpleNamespace

from logos_writing.gapcheck import GapRead, candidates, contradicted_gaps, read_problems

GAP = (
    "Prior studies reported that first-semester GPA and credit hours were associated with "
    "persistence; whether first-semester curricular units approved predict the later outcome "
    "category in this dataset is not known among the studies reviewed."
)
PRAPTOMO = SimpleNamespace(
    key="praptomo2026",
    abstract=(
        "This study predicts student dropout and academic success with XGBoost. SHAP analysis "
        "identified the number of curricular units approved in the second and first semesters, "
        "tuition-fee status, course, second-semester grade, and age at enrollment among the most "
        "influential predictors."
    ),
    quotes=[],
)
OTHER = SimpleNamespace(
    key="zajac2023", abstract="Mental health was linked to dropout in Australia.", quotes=[]
)
SHAP = "identified the number of curricular units approved in the second and first semesters"


def _ask(answer: GapRead, calls: list):
    def ask(ctx, name, **kw):
        calls.append((name, kw["task"]))
        return answer, kw["check"](answer, True)

    return ask


CTX = SimpleNamespace(settings=SimpleNamespace(verify_model_role="verify"))


def test_only_source_sentences_that_share_the_gaps_terms_are_read():
    given = candidates(GAP, [PRAPTOMO, OTHER])
    assert given and all(g["source"] == "praptomo2026" for g in given)
    assert any("curricular units approved" in g["sentence"] for g in given)


def test_a_gap_a_reviewed_source_answers_is_sent_back_with_the_source_sentence():
    calls: list = []
    said = GapRead(answered=True, source="praptomo2026", quote=SHAP, why="same data set")
    found = contradicted_gaps(_ask(said, calls), CTX, {"GAP1": GAP}, [PRAPTOMO, OTHER])
    assert found == [
        {"statement_id": "GAP1", "source": "praptomo2026", "sentence": SHAP, "why": "same data set"}
    ]
    assert calls[0][0] == "gap-read-GAP1"


def test_a_gap_no_source_answers_passes():
    said = GapRead(answered=False)
    assert contradicted_gaps(_ask(said, []), CTX, {"GAP1": GAP}, [PRAPTOMO]) == []


def test_a_basis_sentence_not_in_the_source_is_ignored():
    invented = GapRead(answered=True, source="praptomo2026", quote="units approved predict dropout")
    given = candidates(GAP, [PRAPTOMO])
    assert read_problems(invented, given)
    assert contradicted_gaps(_ask(invented, []), CTX, {"GAP1": GAP}, [PRAPTOMO]) == []


def test_a_gap_with_no_sentence_to_read_against_asks_nothing():
    calls: list = []
    assert contradicted_gaps(_ask(GapRead(answered=False), calls), CTX, {"G": GAP}, [OTHER]) == []
    assert calls == []
