"""A plan the source contradicts gives way to the source.

v129: the reader of the whole paper rewrote a sentence to say that Andika Putra (2025) used
another target definition, and the rewrite was refused because the synthesis plan recorded the
outcome as the same for both. The record stands above the plan: when the source's own sentence
shows the plan wrong, the plan is revised with that sentence as its basis, and the rewrite is read
again against it."""

from __future__ import annotations

from types import SimpleNamespace

from logos_writing.revision import (
    AttributeRead,
    apply_revisions,
    dispute_of,
    read_problems,
    rebound,
    reconcile,
)
from logos_writing.synthesis import Attribute, Comparison, SynthesisPlan
from logos_writing.verbalize import comparison_bounds_sentence

from .test_argument_steps import PKG, RECALL, _atom

TARGET = _atom(
    "card-andika",
    "andikaputra2025",
    1,
    "The original three-class target was simplified to a binary target, dropout against "
    "non-dropout, including students still enrolled.",
    kind="data",
)
KEYS = {"card-andika": "andikaputra2025"}
REFUSED = (
    "the section would have a fault it did not have: discussion-3: it sets andikaputra2025 apart "
    "from this study on its outcome (“but … target”), which the plan records as the same for "
    "both: say the two share it, or say nothing of it"
)


def _plan(same_outcome: bool = True) -> SynthesisPlan:
    return SynthesisPlan(
        comparisons=[
            Comparison(
                card_id="card-andika",
                hypothesis_id="H1",
                attributes=[
                    Attribute(attribute="dataset", atom_id=TARGET.atom_id, same=True),
                    Attribute(attribute="outcome", atom_id=TARGET.atom_id, same=same_outcome),
                    Attribute(attribute="metric", atom_id=RECALL.atom_id, same=False),
                ],
                finding=RECALL.atom_id,
                direction="same",
                relation="additional_support",
                statement_id="CMP1",
                comparability="direction",
            )
        ]
    )


def _frame(plan: SynthesisPlan):
    return SimpleNamespace(
        synthesis=plan,
        card_keys=KEYS,
        atoms=[RECALL, TARGET],
        evidence=SimpleNamespace(pkg=PKG),
        plan_revisions=[],
    )


def _ctx():
    return SimpleNamespace(settings=SimpleNamespace(verify_model_role="verify"))


def _ask(answer: AttributeRead, calls: list):
    def ask(ctx, name, **kw):
        calls.append(name)
        left = kw["check"](answer, True)
        return answer, left

    return ask


def test_a_refusal_for_parting_with_the_plan_names_the_source_and_the_attribute():
    assert dispute_of(REFUSED) == ("andikaputra2025", "outcome")
    assert dispute_of("the section would have a fault it did not have: other") is None
    assert dispute_of(None) is None


def test_a_fix_the_plan_blocks_is_taken_when_the_source_contradicts_the_plan():
    frame, calls = _frame(_plan()), []
    said = AttributeRead(
        answer="different",
        basis="simplified to a binary target, dropout against non-dropout",
        why="this study excludes still-enrolled students",
    )
    revision = reconcile(_ask(said, calls), _ctx(), frame, REFUSED, "discussion-3", 1)
    assert revision is not None and calls == ["plan-read-1-discussion-3"]
    outcome = next(a for a in frame.synthesis.comparisons[0].attributes if a.attribute == "outcome")
    assert outcome.same is False


def test_a_fix_the_plan_blocks_is_refused_when_the_source_agrees_with_the_plan():
    frame = _frame(_plan())
    said = AttributeRead(answer="same", basis="simplified to a binary target, dropout against")
    assert reconcile(_ask(said, []), _ctx(), frame, REFUSED, "discussion-3", 1) is None
    assert frame.synthesis == _plan()


def test_an_answer_without_words_of_the_source_is_not_taken():
    unquoted = AttributeRead(answer="different", basis="they used another outcome")
    assert read_problems(unquoted, TARGET.quote)
    assert reconcile(_ask(unquoted, []), _ctx(), _frame(_plan()), REFUSED, "d-3", 1) is None


def test_the_metric_and_the_data_set_are_never_read_again():
    on_metric = REFUSED.replace("on its outcome", "on its metric")
    calls: list = []
    said = AttributeRead(answer="different", basis="simplified to a binary target, dropout")
    assert reconcile(_ask(said, calls), _ctx(), _frame(_plan()), on_metric, "d-3", 1) is None
    assert calls == []


def test_a_plan_revision_is_recorded_with_its_basis():
    frame = _frame(_plan())
    said = AttributeRead(answer="different", basis="simplified to a binary target, dropout")
    revision = reconcile(_ask(said, []), _ctx(), frame, REFUSED, "discussion-3", 2)
    record = revision.as_json()
    assert record["attribute"] == "outcome" and record["was_same"] and not record["now_same"]
    assert record["basis"] == said.basis and record["round_no"] == 2
    # Every later reader reads the plan as revised.
    assert apply_revisions(_plan(), [record]) == frame.synthesis


def test_the_sentence_code_wrote_from_the_plan_follows_the_revision():
    from logos_writing.paper import DraftParagraph, Paper, Sentence, WrittenSection

    before, after = _plan(), _plan(same_outcome=False)
    old = comparison_bounds_sentence(before.comparisons[0], "andikaputra2025")
    new = comparison_bounds_sentence(after.comparisons[0], "andikaputra2025")
    assert old and new and old != new
    paper = Paper(
        title="",
        abstract="",
        keywords=[],
        sections=[
            WrittenSection(
                section_id="discussion",
                heading="Discussion",
                paragraphs=[
                    DraftParagraph(
                        paragraph_id="discussion-3",
                        sentences=[Sentence(text="A sentence."), Sentence(text=old, origin="code")],
                    )
                ],
            )
        ],
    )
    out = rebound(paper, before, after, KEYS)
    texts = [s.text for s in out.paragraph("discussion-3").sentences]
    assert texts == ["A sentence.", new]


def test_a_draft_or_the_final_gate_refused_for_parting_with_the_plan_is_read_the_same_way():
    from logos_writing.revision import settle_disputes

    frame, calls = _frame(_plan()), []
    said = AttributeRead(
        answer="different",
        basis="simplified to a binary target, dropout against non-dropout",
        why="this study excludes still-enrolled students",
    )
    problems = ["paragraph discussion-2: too long", f"discussion-3.s2: {REFUSED}"]
    made = settle_disputes(_ask(said, calls), _ctx(), frame, problems, "final")
    # only the refusal that parts with the plan is read, and its revision is recorded
    assert len(made) == 1 and calls == ["plan-read-0-final"]
    assert frame.plan_revisions and frame.plan_revisions[0]["attribute"] == "outcome"
    assert settle_disputes(_ask(said, calls), _ctx(), frame, ["too long"], "final") == []
