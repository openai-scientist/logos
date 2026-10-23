"""Hard rules stated in a prompt, each with the code that enforces it (and the reverse).

``tests/unit/test_prompt_rules.py`` asserts every phrase is in its prompt. ``check`` names the
function that enforces the rule; a rule marked ``content`` becomes a concern, never a rejection.
"""

from typing import NamedTuple


class Rule(NamedTuple):
    phrase: str
    check: str


DESCRIBE = (
    Rule("Use only the variable names given in the card.", "describe.field_errors: unknown name"),
    Rule("description: at most 300 characters.", "describe.field_errors: description length"),
    Rule("concept: at most 60 characters.", "describe.field_errors: concept length"),
    Rule("label: only for a variable that has no label.", "describe.apply_model: keeps a label"),
    Rule(
        "Propose measure ordinal only for a text variable that is nominal, single, "
        "and has no many_levels flag.",
        "describe.field_errors: measure case",
    ),
    Rule(
        "order must list every listed non-missing value exactly once",
        "describe.check_order: permutation",
    ),
    Rule("role: input, target or none.", "describe.field_errors: role value"),
    Rule("Do not change a field listed in locked", "describe.apply_model: skips locked fields"),
    Rule("open_questions: at most 3 entries.", "describe.new_questions: truncates"),
    Rule(
        "Each open question has 2 or 3 options with different ids, and recommended is the id "
        "of one of them.",
        "describe.check_open_question: option count, ids, recommended",
    ),
    Rule(
        "effect is one of missing, blank_is_zero, keep, note.",
        "describe.check_open_question: effect",
    ),
    Rule(
        "Effect missing and effect blank_is_zero need exactly one variable.",
        "describe.check_open_question: one variable",
    ),
    Rule(
        "Do not ask what the card already answers, or what is listed under Settled with the "
        "researcher.",
        "describe.new_questions: settled, content",
    ),
)

DESCRIBE_DATASET = (
    Rule("unit_of_observation: what one row is, at most 120 characters", "describe.check_dataset"),
    Rule("description: what the dataset holds, at most 500 characters", "describe.check_dataset"),
)

PROPOSE = (
    Rule("Write at most {{max_questions}} questions.", "propose.ask_questions: truncates"),
    Rule("ids are Q1, Q2, ... each used once.", "propose.check_question: unique ids"),
    Rule("Each text has at least 12 characters.", "propose.check_question: text length"),
    Rule(
        "family is one of difference, association, prediction.",
        "propose.check_question: family",
    ),
    Rule(
        "Use exact variable names from the list in outcome, predictors and covariates.",
        "propose.check_question: known names",
    ),
    Rule(
        "Write text in plain words with the variables' concepts, never their names",
        "propose.plain_text: a name in text becomes its concept",
    ),
    Rule(
        "Outcome and predictors must be different variables.",
        "propose.check_question: outcome and predictors disjoint",
    ),
    Rule(
        "Never use identifier, free-text or possible-PII variables.",
        "propose.concerns: card.concerns, content",
    ),
    Rule(
        "A multi-response variable may be a predictor or covariate, never the outcome.",
        "propose.concerns: card.concerns as_outcome, content",
    ),
    Rule(
        "In rationale, say how the question serves the researcher's intent.",
        "propose.concerns: missing rationale, content",
    ),
    Rule(
        "Prefer variables with few missing values.",
        "propose.run: order by matches, concerns, n_complete",
    ),
    Rule(
        "A difference question needs a scale or ordinal outcome and a nominal or ordinal "
        "predictor with 2 to 10 listed levels.",
        "propose.family_concerns: content",
    ),
)
