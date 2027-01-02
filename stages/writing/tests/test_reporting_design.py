"""The reporting checklists of a study include the standards the Writing Bank ties to its design:
a records study the bank ties to STROBE answers STROBE whatever its claim."""

from __future__ import annotations

import re
from types import SimpleNamespace

from logos_writing.package.reporting import standards_for
from logos_writing.steps.common import design_standards


def _spec(claim_kind: str, methods=("observational_evaluation",)):
    return SimpleNamespace(
        claim_kind=claim_kind, classification=SimpleNamespace(methods=list(methods), design=None)
    )


def test_the_designs_standard_is_answered_beside_those_the_record_names():
    assert standards_for(_spec("predictive")) == ("TRIPOD+AI",)
    assert standards_for(_spec("predictive"), ["std.strobe"]) == ("TRIPOD+AI", "STROBE")
    # one the record already names is not listed twice
    assert standards_for(_spec("associative"), ["STROBE statement"]) == ("STROBE",)


def test_the_standards_follow_the_design_chosen_at_the_frame_else_the_plans():
    bank = SimpleNamespace(
        collections={
            "designs": [{"id": "rd.records", "standards": ["std.strobe"]}],
            "standards": [{"id": "std.strobe", "name": "STROBE"}],
        },
        designs={},
    )
    pkg = SimpleNamespace(
        protocol=SimpleNamespace(
            specification=SimpleNamespace(classification=SimpleNamespace(design="rd.records"))
        )
    )
    assert design_standards(bank, pkg) == ["STROBE"]
    assert design_standards(None, pkg) == []


def test_the_checklist_finds_population_outcome_and_inputs_by_the_records_own_names():
    """No topic's words: what counts as naming the outcome or the inputs comes from the record,
    so a study of another field is read the same way."""
    import json

    from logos_contract.artifacts import ExperimentResultPackage

    from logos_writing.package.reporting import (
        RESOLVERS,
        _input_words,
        _outcome_words,
        _population_words,
    )

    from .support.data import erp_bytes, f2_regression_bytes

    for raw in (erp_bytes(), f2_regression_bytes()):
        pkg = ExperimentResultPackage.model_validate(json.loads(raw))
        spec = pkg.protocol.specification
        c = SimpleNamespace(pkg=pkg)
        held = getattr(spec, "outcome", None)
        outcome = (getattr(held, "source_columns", None) or [""])[0]
        if outcome and len(outcome) > 3:
            assert outcome.lower() in _outcome_words(c).replace("\\", "")
        first_input = spec.inputs[0].name if spec.inputs else ""
        word = next((w for w in first_input.split() if len(w) > 3 and w.isalpha()), "")
        if word:
            assert word.lower() in _input_words(c)
        assert isinstance(_population_words(c), str)
    for item in ("population", "outcome", "inputs", "external_text", "intended_use"):
        assert item in RESOLVERS


def test_no_resolver_of_the_checklist_holds_a_topics_words():
    import inspect

    from logos_writing.package import reporting

    source = inspect.getsource(reporting).lower()
    for word in ("students", "dropout", "graduate", "enrolment", "semester", "tutor"):
        assert f"|{word}" not in source and f"({word}" not in source


def test_who_the_answer_is_for_and_where_it_may_not_hold_are_found_in_plain_words():
    """The merged paper said both, and the checklist called both missing."""
    from logos_writing.package.reporting import REACH, RESOLVERS

    said = {
        "methods": "The answer is meant for analysts who act on predicted probabilities.",
        "limitations": "The results may not carry over to other data.",
    }

    class Text:
        def find(self, pattern, sections=(), without=()):
            return next(
                (f"{s}-1.s1" for s in sections if re.search(pattern, said.get(s, ""), re.I)), None
            )

    assert RESOLVERS["intended_use"](Text(), None)[0] == "reported"
    assert RESOLVERS["external_text"](Text(), None)[0] == "reported"
    assert not re.search(REACH, "The sealed rows were read once.", re.I)
