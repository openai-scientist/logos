"""Focused behaviour checks for the pure helpers behind the execution tools."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from logos_execution.tools import choose, describe, interpret
from tests.data.builders import program


def test_choose_parses_distinct_in_range_numbers_and_rejects_invalid_lists():
    assert choose.parse_numbers("pick 2, 1 and 2", 3) == [2, 1]
    assert choose.parse_numbers("none", 3) is None
    assert choose.parse_numbers("1 and 4", 3) is None


def test_choose_extracts_top_level_imports_in_first_seen_order():
    code = """
import numpy as np
from scipy import stats
import numpy.linalg
from .local import thing
"""
    assert choose.imports_of(code) == ["numpy", "scipy"]
    assert choose.imports_of("if (") == []


def test_choose_formats_short_text_and_card_reasons_without_cutting_sentences():
    assert choose._short(None) == "-"
    assert choose._short(4) == "4"
    assert choose._short(1.2345) == "1.23"
    assert choose._cut("  one   short sentence. ") == "one short sentence."
    long_text = "First sentence " + "word " * 50 + ". Second sentence stays out."
    first_sentence = " ".join(("First sentence " + "word " * 50 + ".").split())
    assert choose._cut(long_text) == first_sentence
    assert "Second sentence" not in choose._cut(long_text)
    assert choose._card_reasons("  enough   room  ") == "enough room"
    clipped = choose._card_reasons("word " * 80)
    assert clipped.endswith("...")
    assert len(clipped) <= choose._CARD_REASONS


@pytest.mark.parametrize(
    ("stored", "plan_program", "expected"),
    [
        (
            {
                "approach": choose.tree.REGISTRY,
                "program": {"family": "linear", "method_version": "v2", "covariates": ["age"]},
            },
            None,
            {
                "approach": "registry",
                "family": "linear",
                "family_version": "v2",
                "covariates": ["age"],
            },
        ),
        (
            {
                "approach": "code",
                "code": "import numpy\nfrom scipy import stats",
                "code_sha256": "abc",
                "extra_columns": ["site"],
                "input_version": "input-1",
            },
            {"family": "linear"},
            {
                "approach": "code",
                "columns": ["site"],
                "input_version": "input-1",
                "imports": ["numpy", "scipy"],
            },
        ),
    ],
)
def test_choose_describes_the_method_stored_on_a_node(stored, plan_program, expected):
    found = choose.method_of(stored, plan_program)
    for key, value in expected.items():
        assert found[key] == value


def test_choose_risk_summary_only_exposes_failure_scenarios():
    risks = [
        {"failure_scenario": "the adjustment may be post-treatment", "evidence": "evidence"},
        {"failure_scenario": "", "evidence": "the second computation failed"},
    ]
    assert choose._risks(risks) == {
        "reader_risks": ["the adjustment may be post-treatment", "the second computation failed"]
    }
    assert choose._risks([]) == {}


def test_describe_difference_uses_welch_or_normal_interval_and_rejects_missing_error():
    first = {"value": 1.0, "se": 0.2, "df": 12}
    other = {"value": 1.5, "se": 0.3, "df": 18}
    welch = describe.difference(first, other)
    assert welch is not None
    assert welch["value"] == pytest.approx(0.5)
    assert welch["se"] == pytest.approx(0.360555, rel=1e-5)
    assert welch["basis"] == "welch_t"
    normal = describe.difference(
        {"value": 1.0, "ci_low": 0.6, "ci_high": 1.4},
        {"value": 2.0, "ci_low": 1.6, "ci_high": 2.4},
    )
    assert normal is not None and normal["basis"] == "normal"
    assert describe.difference({"value": 1.0, "ci_low": 1.0, "ci_high": 1.0}, other) is None


def test_describe_groups_screen_reports_only_groups_that_pass_the_minimum_cell():
    frame = pd.DataFrame({"group": ["a"] * 6 + ["b"] * 6, "y": range(12)})
    analysis = SimpleNamespace(frame=frame)
    args = describe.DescribeArgs(hypothesis_id="H1", view="groups", by="group")
    answer = describe._groups(analysis, program(), args, "group", min_cell=5)
    assert answer["hypothesis_id"] == "H1"
    assert answer["rows_in_groups_shown"] == 12
    assert {row["label"] for row in answer["table_one"]["groups"]} == {"a", "b"}


def test_describe_level_refuses_missing_level_or_program_columns_before_fitting():
    analysis = SimpleNamespace(frame=pd.DataFrame({"site": ["north"] * 5, "y": range(5)}))
    context = (None, None, None)
    args = describe.DescribeArgs(hypothesis_id="H1", view="level", by="site")
    assert describe._level(None, analysis, program(), context, args, "site", 5)["error"]
    with_level = args.model_copy(update={"level": "north"})
    missing = describe._level(None, analysis, program(), context, with_level, "missing", 5)
    assert "not a column" in missing["error"]
    exposure = describe._level(None, analysis, program(), context, with_level, "group", 5)
    assert "exposure or the outcome" in exposure["error"]


def test_interpret_text_checks_numbers_words_strength_and_empty_text():
    facts = {"v.H1.value": 0.4}
    found = interpret._text_found(
        "H1 answer",
        "The supported result causes 0.4 change.",
        {"answer"},
        facts,
        causal=False,
        strong=False,
    )
    rules = {rule for rule, _ in found}
    assert {interpret.NUMBER, interpret.WORDS, interpret.STRENGTH} <= rules
    assert (
        interpret._text_found("H1 answer", "", set(), facts, causal=False)[0][0] == interpret.TEXT
    )
    assert interpret._suggest("0.4", facts) == ["{{v.H1.value}}"]
    assert interpret._suggest("not-a-number", facts) == []


@pytest.mark.parametrize(
    ("text", "allowed", "expected"),
    [
        ("the result is supported", False, "supported"),
        ("the result is not supported", False, None),
        ("the result is proven", True, "proven"),
        ("chưa được xác nhận", False, None),
        ("chứng minh", False, "chứng minh"),
    ],
)
def test_interpret_detects_only_prohibited_claim_strength_words(text, allowed, expected):
    assert interpret.strong_word(text, allowed) == expected


def test_interpret_difference_and_columns_describe_comparison_changes():
    main = {"covariates": ["age", "site"], "family": "linear", "alpha": 0.05}
    fork = {"covariates": ["age", "income"], "family": "logistic", "alpha": 0.05}
    detail = interpret.difference_from(main, fork)
    assert "kept from the main program: age" in detail
    assert "dropped: site" in detail and "added: income" in detail
    assert 'family is "logistic"' in detail
    assert interpret.difference_from(None, fork) == ""
    assert interpret._columns(
        {
            "program": {"exposure": ["x"], "outcome": ["y"], "covariates": ["age"]},
            "rivals": [{"columns": ["site"]}],
        }
    ) == {"x", "y", "age", "site"}


def test_interpret_study_facts_text_and_leave_one_out_are_concrete():
    card = {
        "card_id": "card-1",
        "title": "A small study",
        "design": {"value": "cohort"},
        "appraisal": {"risk_of_bias": "low", "population_match": True},
        "effects": [
            {
                "exposure": "x",
                "outcome": "y",
                "direction": "positive",
                "kind": "estimate",
                "measure": "difference",
                "value": 0.4,
                "ci_low": 0.1,
                "ci_high": 0.7,
            }
        ],
    }
    assert interpret._study_facts(card) == [
        ("lit.card-1.e0.value", 0.4, "difference"),
        ("lit.card-1.e0.ci_low", 0.1, "difference"),
        ("lit.card-1.e0.ci_high", 0.7, "difference"),
    ]
    text = interpret._study_text(card)
    assert "A small study" in text and "{{lit.card-1.e0.value}}" in text
    result = {
        "unmeasured_confounding": {
            "without": {
                "fits": [
                    {"left_out": "age", "kept": ["site"]},
                    {"covariate": "site", "kept": [], "gap": "too few rows"},
                ]
            }
        }
    }
    leave_one_out = interpret._leave_one_out("H1", result, "H1-main")
    assert leave_one_out is not None
    assert "without age" in leave_one_out and "not computed, too few rows" in leave_one_out


def test_interpret_publication_helpers_filter_blocking_findings_and_parts():
    reading = {
        "hypothesis_id": "H1",
        "answer": {"text": "answer", "refs": ["r1"]},
        "left_out": {"size": "not needed"},
        "not_published": [{"part": "H1 explanations[0] (chance)", "reason": "bad ref"}],
    }
    assert interpret._nothing(["no result"]) == {"readings": [], "findings": ["no result"]}
    assert interpret._blocking({"findings": ["wording to review: x", "blocking"]}) == ["blocking"]
    assert interpret._dropped(reading, interpret._GROUPS[2]) == reading["not_published"]
    assert interpret._passes(reading, interpret._GROUPS[0])
    assert interpret._holds(reading, interpret._GROUPS[0])
    assert not interpret._holds(reading, interpret._GROUPS[2])
