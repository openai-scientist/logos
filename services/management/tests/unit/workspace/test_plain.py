"""What a person reads holds no code: every declared code has its words, and the door that puts
them in leaves the person's own table alone."""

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
from logos_data.objects import Method
from logos_data.phase_plan import STATE_WORDS, STATES
from logos_dataset.handoff import ConstraintKind
from logos_dataset.steps import CATALOGUE, CODE, STEP_WORDS
from logos_design.model import DataStrategy, Decisions, MissingPlan, QuestionType
from logos_design.parts import PLATFORM_METHOD, SENSITIVITY
from logos_design.rules import TEXTS, Conclusion
from logos_design.standard import load
from logos_execution.decide import Kind
from logos_question.families import CLAIMS
from logos_question.feasibility import OUTCOME_CHECKS
from logos_question.objects import QuestionSource

from management.workspace import plain
from management.workspace.execution.results import ANSWERS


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
    states = {
        *get_args(ConstraintKind),
        *CLAIMS,
        *get_args(QuestionSource),
        *get_args(Method),
        *get_args(QuestionType),
        *get_args(DataStrategy.model_fields["part"].annotation),
        *get_args(MissingPlan.model_fields["primary"].annotation),
        PLATFORM_METHOD,
    }
    return {
        "finding kinds": (_kinds_made() | set(NOT_PROBLEMS), set(WORDS)),
        "checks": (
            set(findings.CHECKS),
            {*WORDS, *findings.CHECK_WORDS, *OUTCOME_CHECKS, "careless", "mcd", "weights"},
        ),
        "steps": ({*CATALOGUE, CODE}, set(STEP_WORDS)),
        "conclusions": (set(get_args(Conclusion)), set(TEXTS)),
        "answers": (set(get_args(Kind)), set(ANSWERS)),
        "other analyses": (
            checks | set(standard["why"]) | set(standard["confirmation_replaces"].values()),
            set(SENSITIVITY),
        ),
        "phase states": (set(STATES), set(STATE_WORDS)),
        "states in a sentence": ({s for s in states if "_" in s}, set(plain.CODES)),
        "decisions of a plan": (
            {f for f in Decisions.model_fields if "_" in f}
            - {"sesoi_unknown", "own_method_confirmations"},
            {*brief._LABELS, *brief._WITH_SIZE},
        ),
    }


def test_every_declared_code_a_person_can_meet_has_words():
    missing = {name: sorted(codes - said) for name, (codes, said) in _declared().items()}
    assert {k: v for k, v in missing.items() if v} == {}
    said = [w for d in (WORDS, STEP_WORDS, SENSITIVITY, plain.CODES) for w in d.values()]
    assert [w for w in said if "_" in w] == []


def test_a_record_id_in_a_sentence_is_read_as_what_it_is():
    unread = [k for k in plain._records() if plain.name(k) == k and len(k) > 12]
    assert unread == []
    assert plain.say("Two prices are off (finding-0123456789abcdef, run-0123456789abcdef).") == (
        "Two prices are off."
    )
    assert plain.say("It rests on cleanversion-0123456789abcdef.") == (
        "It rests on the recorded clean version of the data."
    )


def test_the_door_says_codes_in_words_and_leaves_the_persons_table_and_the_data_fields_alone():
    card = {
        "text": "It is better_meaningful by hac_week; trim_upper and carat_spline hold.",
        "values": ["map_values here", 3],
        "kind": "map_values",
        "basis": "to_missing here",
        "rows": [["Codes", "the value 'not_settled' in the column in_fold"]],
        "id": "run-0123456789abcdef",
    }
    said = plain.say(card, columns=["trim_upper", "in_fold"], more={"hac_week": "Errors by week"})
    assert said == {
        **card,
        "text": "It is better by a meaningful amount by Errors by week; trim_upper and "
        "carat_spline hold.",
    }
