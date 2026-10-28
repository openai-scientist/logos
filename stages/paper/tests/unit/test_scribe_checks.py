"""What the checks of a Scribe text refuse. Each case changes one sentence of a manuscript that
every check accepts, so the accepted text is the positive control of every refusal."""

import pytest

from logos_paper import pack
from logos_paper.sections import BY_ID, gaps, refusals
from logos_paper.tools import store
from logos_paper.workspace import context_of, manuscript_of
from tests.support.manuscript import ONLINE, TEXTS
from tests.support.study import workspace


@pytest.fixture(scope="module")
def ws():
    return workspace()


@pytest.fixture(scope="module")
def context(ws):
    return context_of(ws)


def _changed(section: str, old: str, new: str) -> str:
    text = TEXTS[section]
    assert text.count(old) == 1, old
    return text.replace(old, new)


@pytest.mark.parametrize("section", list(TEXTS))
def test_the_careful_manuscript_is_refused_nowhere_and_lacks_nothing(section, context):
    assert refusals(BY_ID[section], TEXTS[section], context) == []
    assert gaps(BY_ID[section], TEXTS[section], context) == []


REFUSED = [
    (
        "a typed number",
        "results.narrative",
        "was {{ref:H1.estimate}} points (interval",
        "was 0.27 points (interval",
        "it types the number(s) 0.27",
    ),
    (
        "a strength word for a trivial result",
        "results.narrative",
        "so the difference is too small to matter",
        "so the difference is substantial",
        "'substantial' does not fit H1",
    ),
    (
        "a causal verb on observational data",
        "abstract",
        "Fully remote developers reported job satisfaction",
        "Fully remote work increases job satisfaction by",
        "the data are observational",
    ),
    (
        "significance for a hypothesis whose gate was closed",
        "discussion.key",
        "exploratory H2 is inconclusive: the gatekeeping",
        "exploratory H2 is significant: the gatekeeping",
        "its gate was closed",
    ),
    (
        "confirmation of an exploratory hypothesis",
        "discussion.interpretation",
        "The pay difference of H2 does not settle the question",
        "The pay difference of H2 was confirmed but does not settle the question",
        "it is an exploratory hypothesis",
    ),
    (
        "a candidate not called a candidate",
        "discussion.interpretation",
        "An exploratory candidate, a different difference in pay in one country, was not "
        "confirmed on the reserve rows.",
        "A different difference in pay in one country appeared on the reserve rows.",
        "a sentence about C1 must say it is",
    ),
    (
        "a printed result without its claim",
        "abstract",
        "{{claim:H3}}Daily and weekly",
        "Daily and weekly",
        "it prints {{ref:H3.estimate}}, a result of H3, so it needs {{claim:H3}}",
    ),
    (
        "a claim of no effect for an equivalent result",
        "results.narrative",
        "with no difference larger than the margin ({{fig:F4}})",
        "with no effect on satisfaction ({{fig:F4}})",
        "does not fit H3",
    ),
    (
        "a support word that states a result without its claim",
        "conclusion",
        "Pay and AI tool use gave inconclusive or equivalent results.",
        "These results support remote work.",
        "states a result; add the {{claim:ID}}",
    ),
    (
        "a cite without its quote",
        "introduction",
        "{{cite:" + ONLINE + "#effect1}}. In",
        "{{cite:" + ONLINE + "}}. In",
        "names no quote",
    ),
    (
        "a cite of a quote the card does not hold",
        "introduction",
        "{{cite:" + ONLINE + "#effect1}}. In",
        "{{cite:" + ONLINE + "#effect9}}. In",
        "the card has no quote 'effect9'",
    ),
    (
        "a card that is not in the literature base",
        "introduction",
        "{{cite:" + ONLINE + "#effect1}}. In",
        "{{cite:card-p-unknown#effect1}}. In",
        "{{cite:card-p-unknown#effect1}} is not known",
    ),
    (
        "a fact that is not in the table",
        "results.narrative",
        "{{ref:H1.sesoi}} points, so",
        "{{ref:H1.margin}} points, so",
        "{{ref:H1.margin}} is not known",
    ),
    (
        "a figure the pack does not hold",
        "results.narrative",
        "({{fig:F4}})",
        "({{fig:F9}})",
        "{{fig:F9}} is not known",
    ),
    (
        "markup",
        "conclusion",
        "Pay and AI tool use",
        "Pay and **AI** tool use (<b>see</b>)",
        "the text it holds HTML",
    ),
    (
        "a causal verb after a negator of another clause",
        "conclusion",
        "Pay and AI tool use gave inconclusive or equivalent results.",
        "{{claim:H1}}Without adjustment, remote work raises job satisfaction.",
        "the data are observational",
    ),
    (
        "a causal verb after 'without'",
        "conclusion",
        "Pay and AI tool use gave inconclusive or equivalent results.",
        "{{claim:H1}}Without exception remote work raises job satisfaction.",
        "the data are observational",
    ),
    (
        "a percent unit after a fact that prints its percent sign",
        "abstract",
        "about {{ref:H2.percent}} higher yearly pay",
        "about {{ref:H2.percent}} percent higher yearly pay",
        "{{ref:H2.percent}} prints '29%' with its percent sign",
    ),
    (
        "a point of another section",
        "conclusion",
        "{{claim:H1}}In this",
        "{{point:S5}}{{claim:H1}}In this",
        "{{point:S5}} is not known",
    ),
]


@pytest.mark.parametrize(
    ("section", "old", "new", "expected"),
    [case[1:] for case in REFUSED],
    ids=[case[0] for case in REFUSED],
)
def test_a_text_that_breaks_a_rule_is_refused_with_the_reason(section, old, new, expected, context):
    found = refusals(BY_ID[section], _changed(section, old, new), context)
    assert any(expected in problem for problem in found), found


ACCEPTED = [
    (
        "a negated support word",
        "conclusion",
        "Pay and AI tool use gave inconclusive or equivalent results.",
        "{{claim:H2}}The pay data do not support a difference larger than the margin.",
    ),
    (
        "a strength word that is not about a result",
        "introduction",
        "AI coding tools are newer still",
        "AI coding tools are newer still, and a strong assumption is needed to compare them",
    ),
    (
        "an absence word followed by its margin",
        "discussion.key",
        "showed no difference in job satisfaction larger than",
        "showed no effect on job satisfaction larger than",
    ),
]


@pytest.mark.parametrize(
    ("section", "old", "new"), [case[1:] for case in ACCEPTED], ids=[c[0] for c in ACCEPTED]
)
def test_a_text_close_to_a_refused_one_is_accepted(section, old, new, context):
    assert refusals(BY_ID[section], _changed(section, old, new), context) == []


def test_coverage_gaps_are_reported_but_do_not_refuse(context):
    text = _changed("discussion.limitations", "{{point:L13}}", "")
    assert refusals(BY_ID["discussion.limitations"], text, context) == []
    assert gaps(BY_ID["discussion.limitations"], text, context) == [
        "discussion.limitations lacks the points L13"
    ]
    short = "{{claim:H1}}Remote work goes with a difference too small to matter."
    assert any("words; it needs" in g for g in gaps(BY_ID["conclusion"], short, context))
    abstract = TEXTS["abstract"].replace("Results:", "Findings:")
    assert any("labels" in g for g in gaps(BY_ID["abstract"], abstract, context))


def test_store_keeps_an_accepted_text_and_nothing_of_a_refused_one(monkeypatch):
    monkeypatch.setattr(pack, "compile_pdf", lambda tex, files: (b"%PDF-1.5", ""))
    monkeypatch.setattr(pack, "_cache", {})
    fresh = workspace()
    refused = store(fresh, "conclusion", "In 2025, 312 developers answered.")
    assert refused["stored"] is False and "312" in refused["problems"][0]
    assert manuscript_of(fresh) == {}
    stored = store(fresh, "conclusion", TEXTS["conclusion"])
    assert stored["stored"] is True and stored["still_lacks"] == []
    assert manuscript_of(fresh) == {"conclusion": TEXTS["conclusion"]}
    assert "title" in stored["unwritten_sections"]
