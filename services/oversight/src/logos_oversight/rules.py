"""Hard rules stated in the PI prompts, each with the code that enforces it.

A rule is the harness's one rule concept, ``HarnessRule``: its words as the prompt gives them, the
function that checks it and its kind. ``tests/test_prompt_rules.py`` asserts every phrase is in its
prompt and every check exists (``HarnessRule.ref``). A check here is the guard that enforces the
rule where it sits, with the arguments of that place (a note, a decision, a request); the guards
return what they refuse as an observation to the agent, so ``violations`` does not run them. A
``guidance`` rule is a judgment of the model that code cannot verify; the prompt gives it as
guidance and it has no check.
"""

from logos_engine.harness.rules import HarnessRule

from logos_oversight import deliberation, facts, guards, notes

#: Each rule with the name of the prompt that states it.
RULES: tuple[tuple[str, HarnessRule], ...] = (
    (
        "constitution",
        HarnessRule(
            "A consultation holds at most 4 notes, from `write_note` and `notebook` together.",
            guards._check_notebook,
        ),
    ),
    (
        "constitution",
        HarnessRule("A note is not empty and has at most 600 characters.", notes.note_problem),
    ),
    (
        "constitution",
        HarnessRule(
            "A note holds no digit outside a `{{record:<id>}}` or `{{claim:<claim key>}}` token",
            notes.note_problem,
        ),
    ),
    (
        "stage_outcome",
        HarnessRule("Code refuses a claim key it does not know.", facts.proposal_refusal),
    ),
    (
        "stage_outcome",
        HarnessRule(
            "Code refuses `replicate` unless every named claim has a supported verdict",
            facts.proposal_refusal,
        ),
    ),
    ("stage_outcome", HarnessRule("`reason` must say why.", facts.proposal_refusal)),
    (
        "stage_outcome",
        HarnessRule("Every open blocking finding id goes in `known_risks`", facts.unlisted_gaps),
    ),
    (
        "stage_outcome",
        HarnessRule(
            "Choose at least two items, or every item when the stage offers fewer than two.",
            guards.check,
        ),
    ),
    (
        "stage_outcome",
        HarnessRule(
            "`note` must say why you depart from the suggested step.", guards._check_evidence
        ),
    ),
    (
        "stage_outcome",
        HarnessRule(
            "Every directive listed in the context goes in `directives_applied`",
            guards._check_directives,
        ),
    ),
    (
        "stage_outcome",
        HarnessRule(
            "add a `handoff` line that names the item id and its blocking finding id",
            guards.check,
        ),
    ),
    (
        "charter",
        HarnessRule(
            "Code rejects `confirmatory` for the intents `explain` and `explore_dataset`.",
            guards.check,
        ),
    ),
    (
        "charter",
        HarnessRule(
            "In `auto` mode it must be empty (code rejects questions in `auto` mode).",
            guards._check_open_questions,
        ),
    ),
    (
        "charter",
        HarnessRule(
            "`open_questions`: only in `light` mode, at most 5.", guards._check_open_questions
        ),
    ),
    (
        "close",
        HarnessRule("Code rejects a report that leaves an amendment out.", guards._check_close),
    ),
    (
        "close",
        HarnessRule("Name each id separately (R1, R2, R3), never as a range", guards._check_close),
    ),
    (
        "close",
        HarnessRule(
            "Code refuses a report sentence that says what the records do not hold.",
            guards._check_close_sources,
        ),
    ),
    (
        "close",
        HarnessRule("every primary record_id must be cited by some claim", guards._check_claims),
    ),
    (
        "close",
        HarnessRule("An `empirical` claim must cite at least one `result`.", guards._check_claims),
    ),
    (
        "close",
        HarnessRule("A quote that is not in the abstract is rejected.", guards._check_claims),
    ),
    (
        "close",
        HarnessRule(
            "you may not add or remove a proposal, and code refuses a ranking that does.",
            facts.ranking_refusal,
        ),
    ),
    ("close", HarnessRule("A reason line holds no digit.", facts.ranking_refusal)),
    (
        "close",
        HarnessRule("Argue the order with rank_next_research before you decide", kind="guidance"),
    ),
    (
        "close",
        HarnessRule(
            "A list you do not rank stays in the order code built",
            deliberation.ranked_next_research,
        ),
    ),
    # The charter has no field for the question, so code keeps the case's problem as it is; how
    # the charter reads a proposal is the model's judgment.
    (
        "charter",
        HarnessRule("Never treat a proposal as the researcher's question", kind="guidance"),
    ),
    ("close", HarnessRule("Do not oversell.", kind="guidance")),
    (
        "constitution",
        HarnessRule("Do not repeat its work or nitpick wording.", kind="guidance"),
    ),
)
