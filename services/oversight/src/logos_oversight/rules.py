"""Hard rules stated in the PI prompts, each with the code that enforces it.

``tests/test_prompt_rules.py`` asserts every phrase is in its prompt and every ``check`` resolves.
``check`` is ``module:function`` under ``logos_oversight``. A rule marked ``content`` is a judgment
of the model that code cannot verify; the prompt gives it as guidance.
"""

from typing import NamedTuple


class Rule(NamedTuple):
    prompt: str
    phrase: str
    check: str


RULES = (
    Rule(
        "constitution",
        "A consultation holds at most 4 notes, from `write_note` and `notebook` together.",
        "guards:_check_notebook",
    ),
    Rule(
        "constitution",
        "A note is not empty and has at most 600 characters.",
        "guards:note_problem",
    ),
    Rule(
        "constitution",
        "A note holds no digit outside a `{{record:<id>}}` or `{{claim:<claim key>}}` token",
        "notes:note_problem",
    ),
    Rule(
        "stage_outcome",
        "Code refuses a claim key it does not know.",
        "facts:proposal_refusal",
    ),
    Rule(
        "stage_outcome",
        "Code refuses `replicate` unless every named claim has a supported verdict",
        "facts:proposal_refusal",
    ),
    Rule(
        "stage_outcome",
        "`reason` must say why.",
        "facts:proposal_refusal",
    ),
    Rule(
        "stage_outcome",
        "Every open blocking finding id goes in `known_risks`",
        "facts:unlisted_gaps",
    ),
    Rule(
        "stage_outcome",
        "Choose at least two items, or every item when the stage offers fewer than two.",
        "guards:check",
    ),
    Rule(
        "stage_outcome",
        "`note` must say why you depart from the suggested step.",
        "guards:_check_evidence",
    ),
    Rule(
        "stage_outcome",
        "Every directive listed in the context goes in `directives_applied`",
        "guards:_check_directives",
    ),
    Rule(
        "stage_outcome",
        "add a `handoff` line that names the item id and its blocking finding id",
        "guards:check",
    ),
    Rule(
        "charter",
        "Code rejects `confirmatory` for the intents `explain` and `explore_dataset`.",
        "guards:check",
    ),
    Rule(
        "charter",
        "In `auto` mode it must be empty (code rejects questions in `auto` mode).",
        "guards:_check_open_questions",
    ),
    Rule(
        "charter",
        "`open_questions`: only in `light` mode, at most 5.",
        "guards:_check_open_questions",
    ),
    Rule(
        "close",
        "Code rejects a report that leaves an amendment out.",
        "guards:_check_close",
    ),
    Rule(
        "close",
        "Name each id separately (R1, R2, R3), never as a range",
        "guards:_check_close",
    ),
    Rule(
        "close",
        "every primary record_id must be cited by some claim",
        "guards:_check_claims",
    ),
    Rule(
        "close",
        "An `empirical` claim must cite at least one `result`.",
        "guards:_check_claims",
    ),
    Rule(
        "close",
        "A quote that is not in the abstract is rejected.",
        "guards:_check_claims",
    ),
    Rule(
        "close",
        "you may not add or remove a proposal, and code refuses a ranking that does.",
        "facts:ranking_refusal",
    ),
    Rule("close", "A reason line holds no digit.", "facts:ranking_refusal"),
    Rule("close", "Argue the order with rank_next_research before you decide", "content"),
    Rule(
        "close",
        "A list you do not rank stays in the order code built",
        "deliberation:ranked_next_research",
    ),
    # The charter has no field for the question, so code keeps the case's problem as it is; how
    # the charter reads a proposal is the model's judgment.
    Rule("charter", "Never treat a proposal as the researcher's question", "content"),
    Rule("close", "Do not oversell.", "content"),
    Rule("constitution", "Do not repeat its work or nitpick wording.", "content"),
)
