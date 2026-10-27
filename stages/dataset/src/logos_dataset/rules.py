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
    Rule("unit: at most 40 characters.", "describe.field_errors: unit length"),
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
        "Use exact variable names from the list in variables: every variable the question is "
        "about.",
        "propose.check_question: known names",
    ),
    Rule(
        "Write text in plain words with the variables' concepts, never their names",
        "propose.plain_text: a name in text becomes its concept",
    ),
    Rule(
        "Never use identifier, free-text or possible-PII variables.",
        "propose.concerns: card.concerns, content",
    ),
    Rule(
        "In rationale, say how the question serves the researcher's intent.",
        "propose.concerns: missing rationale, content",
    ),
    Rule(
        "Prefer variables with few missing values.",
        "propose.run: order by matches, concerns, n_complete",
    ),
)


# The engine prompt: ``check`` is ``module:function`` under ``logos_dataset``.
ENGINE = (
    Rule(
        "A count between 1 and min_cell minus 1 is never shown.", "tools.common:small_counts_hidden"
    ),
    Rule("A source that is not the primary has a licence", "items:check_sources"),
    Rule("An exposure or covariate has a time axis", "items:check_dictionary"),
    Rule(
        "Every numeric column except a key has a unit with a source mark", "items:check_dictionary"
    ),
    Rule(
        "A column that only numbers the rows (1..N) is not a key across sources.",
        "tools.dictionary:_refusal",
    ),
    Rule(
        "Use the mark codebook only when a codebook was read for the dataset.",
        "tools.common:has_codebook",
    ),
    Rule("Every question column is covered by at least one check.", "items:check_data_checks"),
    Rule(
        "Every numeric exposure, outcome or covariate has a range check with min and max",
        "items:check_data_checks",
    ),
    Rule(
        "A question variable (exposure or outcome) needs a plausible range",
        "tools.cleaning:_record_no_rule",
    ),
    Rule(
        "never sets a value of a question variable (exposure or outcome) to missing",
        "data.recipe:recipe_refusal",
    ),
    Rule(
        "Every validity anomaly has a recipe step or a plan requirement.",
        "items:check_cleaning_recipe",
    ),
    Rule("A gap has no column.", "tools.question:_map_refusal"),
    Rule(
        "The map has at least one exposure and one outcome requirement.", "items:check_question_map"
    ),
    Rule("a validation source is never joined", "tools.sources:join_refusal"),
    Rule(
        "A join on row numbering or on a key a table lacks is refused.",
        "tools.sources:join_refusal",
    ),
    Rule("Every question column has a pair or a recorded absence", "items:check_harmonisation"),
    Rule("is at least harmonise_min_overlap", "items:check_harmonisation"),
    Rule("A verdict of not_fit goes to the researcher.", "tools.fitness:_hint"),
)
