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
        "Only a problem that revising this stage can fix justifies `send_back` or `rerun`",
        "guards:_check_actionable",
    ),
    Rule(
        "stage_outcome",
        "`send_back` and `rerun` must cite at least one `record_id` from those records in `note`.",
        "guards:_check_evidence",
    ),
    Rule(
        "stage_outcome",
        "`note` must say why you depart from the suggested step.",
        "guards:_check_evidence",
    ),
    Rule(
        "stage_outcome",
        "list an `accept` option (the subset) in `options_considered` and say in `why_not`",
        "guards:_check_subset",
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
        "stage_outcome",
        "Do not choose an item only because the engine ranked it first.",
        "content",
    ),
    Rule("stage_outcome", "Ask only for changes the stage can make.", "content"),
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
    Rule("close", "Do not oversell.", "content"),
    Rule("constitution", "Do not repeat its work or nitpick wording.", "content"),
)
