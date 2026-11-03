"""The sections of the report that teach: how the study was done, how to read the results and what
to do next. Every line comes from fixed words and the facts of the run."""

import re

import pytest
from logos_contract.handoff import ConfirmationTier, EvidenceBundle

from logos_execution.report.render import (
    _VERDICT_MEANING,
    _next_lines,
    _read_lines,
    _road_lines,
    results_md,
)
from tests.report import scenario
from tests.report import support as s

SPLIT = {
    "method": "by_unit",
    "unit_column": "respondent",
    "parts": {"confirmation": 800, "exploration": 0, "reserve": 200},
}
#: Words that state a cause; the report states associations only.
CAUSAL = re.compile(
    r"\b(causes?|caused|causing|because of|due to|leads? to|results? in|makes?|drives?)\b", re.I
)


def section(text: str, title: str) -> str:
    return text.split(f"## {title}", 1)[1].split("\n## ", 1)[0]


def with_verdict(bundle: EvidenceBundle, word: str, flags: list[str]) -> EvidenceBundle:
    verdicts = [{**v, "verdict": word, "flags": flags} for v in bundle.verdicts]
    return bundle.model_copy(update={"verdicts": verdicts})


def test_the_road_comes_right_after_what_the_study_found_and_lists_what_happened():
    bundle, _ = scenario.bundle()
    text = results_md(bundle, s.plan(), SPLIT)
    assert text.index("## What this study found") < text.index("## How this study was done")
    assert text.index("## How this study was done") < text.index("## Summary")
    road = section(text, "How this study was done")
    assert "locked before any result was opened" in road and "preregistration" in road
    assert "800 rows for the planned analyses and 200 rows kept back" in road
    assert "once for each respondent" in road and "hold-out split" in road
    assert "family of 3 hypotheses" in road and "Holm" in road
    assert "second data file" in road and "external validation" in road
    assert "matched exactly" in road and "computational reproducibility" in road
    assert all(line.startswith("- ") for line in road.strip().splitlines())


def test_a_step_that_did_not_happen_is_not_listed_or_is_stated_as_not_done():
    bundle, _ = scenario.bundle()
    road = "\n".join(_road_lines(bundle, s.plan(), None))
    assert "rows kept back" not in road  # no recorded split: no line
    no_reserve = {**SPLIT, "parts": {"confirmation": 1000, "exploration": 0, "reserve": 0}}
    road = "\n".join(_road_lines(bundle, s.plan(), no_reserve))
    assert "no rows were kept back" in road and "hold-out split" not in road
    robustness = [e for e in bundle.robustness if e.get("kind") != "validation"]
    bare = bundle.model_copy(update={"robustness": robustness, "replicator_report": {}})
    road = "\n".join(_road_lines(bare, s.plan(), SPLIT))
    assert "No check on a second data file ran" in road and "external validation" not in road
    assert "The replicator did not run" in road


def test_a_second_file_that_gave_another_verdict_is_named():
    bundle, _ = scenario.bundle()
    robustness = [
        {**e, "verdict": "contradicted"} if e.get("kind") == "validation" else e
        for e in bundle.robustness
    ]
    road = "\n".join(
        _road_lines(bundle.model_copy(update={"robustness": robustness}), s.plan(), None)
    )
    assert "the verdict differed for H1" in road


def test_the_reading_guide_defines_only_the_verdict_words_of_this_report():
    bundle, _ = scenario.bundle()
    text = results_md(bundle, s.plan())
    guide = section(text, "How to read these results")
    shown = {v["verdict"] for v in bundle.verdicts if v["experiment_id"].endswith("-main")}
    for word in _VERDICT_MEANING:
        assert (f"- {word.capitalize()}:" in guide) == (word in shown), word
    assert "Interval." in guide and "Margin." in guide
    main = next(r for r in bundle.confirmatory_results if r["experiment_id"] == "H1-main")
    assert f"the estimate is {main['estimate']['value']:.4g}" in guide
    assert "smaller than 0.5 in either direction" in guide  # the margin of the plan


@pytest.mark.parametrize("word", list(_VERDICT_MEANING))
def test_every_verdict_gets_a_definition_and_no_sentence_states_a_cause(word):
    bundle, _ = scenario.bundle()
    changed = with_verdict(bundle, word, ["adjustment_dependent"])
    text = "\n".join(
        [*_road_lines(changed, s.plan(), SPLIT), *_read_lines(changed, s.plan())]
        + _next_lines(changed, s.plan())
    )
    assert f"- {word.capitalize()}:" in text
    assert not CAUSAL.search(text) and chr(0x2014) not in text


def test_a_lead_that_held_becomes_a_hypothesis_to_lock_and_a_weaker_one_does_not():
    bundle, _ = scenario.bundle()
    tiers = {c.claim_key: c.confirmation_tier for c in bundle.candidates}
    assert ConfirmationTier.reserve in tiers.values()
    assert ConfirmationTier.unsealed_touched in tiers.values()
    nxt = "\n".join(_next_lines(bundle, s.plan()))
    assert "Write a new hypothesis about remotework*country and jobsat" in nxt
    assert "lock it before you test it on new data" in nxt
    assert "remotework*orgsize" not in nxt


def test_an_adjustment_dependent_flag_becomes_a_question_and_equivalent_is_explained():
    bundle, _ = scenario.bundle()
    flagged = with_verdict(bundle, "equivalent", ["adjustment_dependent"])
    nxt = "\n".join(_next_lines(flagged, s.plan()))
    assert "the answer changes with the variables adjusted for" in nxt
    assert "measured before" in nxt and "could lie on the path" in nxt
    assert "not a failure" in nxt
    plain = with_verdict(bundle, "supported", [])
    assert "could lie on the path" not in "\n".join(_next_lines(plain, s.plan()))


def test_a_report_with_nothing_to_suggest_says_so():
    bundle, _ = scenario.bundle(candidates=[])
    nxt = "\n".join(_next_lines(with_verdict(bundle, "supported", []), s.plan()))
    assert "Nothing in this report calls for a new hypothesis" in nxt


@pytest.mark.parametrize("word", list(_VERDICT_MEANING))
def test_each_verdict_says_what_the_researcher_may_and_may_not_write(word):
    bundle, _ = scenario.bundle()
    found = section(
        results_md(with_verdict(bundle, word, []), s.plan(), SPLIT), "What this study found"
    )
    assert found.count("You may write: ") >= 1 and "You may not write: " in found


def test_a_supported_verdict_does_not_say_the_interval_is_merely_not_inside_the_margin():
    meaning = _VERDICT_MEANING["supported"]
    assert "not inside the margin" not in meaning
    assert "does not lie wholly inside the margin" in meaning
    assert "does not say the effect is large" in meaning
