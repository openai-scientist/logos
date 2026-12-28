"""Every declared code the platform's own sentences name has its words."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import get_args

import logos_dataset.explain as explain
import logos_dataset.findings as findings
import logos_dataset.suite as suite
import logos_design.brief as brief
import logos_question.objects  # noqa: F401 - declares the record kinds of the question stage
from logos_data.kinds import NOT_PROBLEMS, WORDS
from logos_data.phase_plan import STATE_WORDS, STATES
from logos_dataset.steps import CATALOGUE, CODE, STEP_WORDS
from logos_design.model import Decisions
from logos_design.parts import SENSITIVITY
from logos_design.rules import TEXTS, Conclusion
from logos_design.standard import load
from logos_execution.decide import Kind
from logos_execution.words import VERDICT
from logos_question.feasibility import OUTCOME_CHECKS


def _kinds_made() -> set[str]:
    """The finding kinds the checks can write: every literal their code gives to ``make`` or
    ``_flagged``, and those the plain sentences are written for."""
    made = set(explain.SENTENCES)
    for module in (suite, findings):
        for node in ast.walk(ast.parse(Path(module.__file__).read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") in ("make", "_flagged"):
                second = node.args[1] if len(node.args) > 1 else None
                if isinstance(second, ast.Constant) and isinstance(second.value, str):
                    made.add(second.value)
    return made


def _declared() -> dict[str, tuple[set[str], set[str]]]:
    """Each vocabulary of codes a person can meet: what is declared, and what has words."""
    standard = load().data["sensitivity"]
    checks = {k for v in standard.values() if isinstance(v, list) for k in v}
    return {
        "finding kinds": (_kinds_made() | set(NOT_PROBLEMS), set(WORDS)),
        "checks": (
            set(findings.CHECKS),
            {*WORDS, *findings.CHECK_WORDS, *OUTCOME_CHECKS, "careless", "mcd", "weights"},
        ),
        "steps": ({*CATALOGUE, CODE}, set(STEP_WORDS)),
        "conclusions": (set(get_args(Conclusion)), set(TEXTS)),
        "answers": (set(get_args(Kind)), set(VERDICT)),
        "other analyses": (
            checks | set(standard["why"]) | set(standard["confirmation_replaces"].values()),
            set(SENSITIVITY),
        ),
        "phase states": (set(STATES), set(STATE_WORDS)),
        "decisions of a plan": (
            {f for f in Decisions.model_fields if "_" in f}
            - {"sesoi_unknown", "own_method_confirmations"},
            {*brief._LABELS, *brief._WITH_SIZE},
        ),
    }


def test_every_declared_code_a_person_can_meet_has_words():
    missing = {name: sorted(codes - said) for name, (codes, said) in _declared().items()}
    assert {k: v for k, v in missing.items() if v} == {}
    said = [
        w
        for d in (WORDS, STEP_WORDS, SENSITIVITY, findings.CHECK_WORDS, OUTCOME_CHECKS)
        for w in d.values()
    ]
    assert [w for w in said if "_" in w] == []
