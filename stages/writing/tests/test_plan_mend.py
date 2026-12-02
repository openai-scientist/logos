"""A plan built again because a hard rule fails is told what fails and mends only that; a section
that discusses the results is planned and written from the values it may print."""

from __future__ import annotations

import json
from types import SimpleNamespace

from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.evidence import build_evidence
from logos_writing.steps.common import ledger_lines
from logos_writing.steps.contracts import Planner
from logos_writing.tokens import VALUE_KINDS

from .support.data import erp_bytes


def _planner(replanned):
    planner = object.__new__(Planner)
    planner.sections = [{"section_id": s} for s in ("results", "discussion", "limitations")]
    planner.ctx = SimpleNamespace(checkpoint=lambda: None)
    planner.show = lambda out: None

    def section(sec, *, call, revise=None, **_):
        replanned.append((sec["section_id"], call, revise))
        sid = sec["section_id"]
        return [{"section_id": sid, "paragraph_id": f"{sid}-1", "mended": True}], []

    planner.section = section
    return planner


PLAN = [
    {"section_id": "results", "paragraph_id": "results-1"},
    {"section_id": "discussion", "paragraph_id": "discussion-1"},
    {"section_id": "limitations", "paragraph_id": "limitations-1"},
]


def test_only_the_sections_a_failing_rule_names_are_planned_again_told_what_fails():
    replanned = []
    failing = [
        {"rule": "slot-coverage", "locator": "discussion", "note": "slot prior studies: none"},
        {"rule": "paragraph-anchors", "locator": "results-1", "note": "points at no value"},
    ]
    out, _ = _planner(replanned).mend(PLAN, [], failing)
    assert [(sid, call) for sid, call, _ in replanned] == [
        ("discussion", "contracts-discussion-mend"),
        ("results", "contracts-results-mend"),
    ]
    told = dict((sid, revise) for sid, _, revise in replanned)
    assert told["discussion"] == (
        [PLAN[1]],
        ["slot-coverage: slot prior studies: none"],
    )
    # the section no rule names stands as it was, in the order of the plan
    assert [p["section_id"] for p in out] == ["results", "discussion", "limitations"]
    assert "mended" not in out[2]


def test_a_mend_that_breaks_more_rules_is_not_taken():
    planner = _planner([])
    planner.section = lambda sec, **_: (
        [{"section_id": "discussion", "x": 1}],
        ["discussion: a", "discussion: b"],
    )
    out, gaps = planner.mend(PLAN, ["discussion: a"], [{"rule": "r", "locator": "discussion"}])
    assert out == PLAN and gaps == ["discussion: a"]


def test_a_rule_that_names_no_section_leaves_the_mend_to_a_rebuild():
    assert _planner([]).mend(PLAN, [], [{"rule": "r", "locator": ""}]) is None


def test_a_discussing_section_reads_only_the_values_it_may_print():
    evidence = build_evidence(ExperimentResultPackage.model_validate(json.loads(erp_bytes())))
    every = ledger_lines(evidence)
    some = next(k for k, e in evidence.ledger.items() if e.kind in VALUE_KINDS)
    mine = ledger_lines(evidence, {some})
    keys = [line.split(" = ", 1)[0] for line in mine]
    assert some in keys and len(mine) < len(every)
    # an entry that is not a value (a verdict, a claim) stays readable, unless it is part of a
    # value the section may not print (the count a share is taken over goes with the share)
    for k, e in evidence.ledger.items():
        base = k.rsplit(".", 1)[0]
        of = evidence.ledger.get(base) if base != k else None
        if e.kind in VALUE_KINDS or not any(line.startswith(f"{k} = ") for line in every):
            continue
        assert (k in keys) == (of is None or of.kind not in VALUE_KINDS or base == some)
    assert ledger_lines(evidence, None) == every
