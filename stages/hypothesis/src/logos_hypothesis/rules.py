"""Hard rules stated in a prompt, each with the code that enforces it.

``tests/unit/test_prompt_rules.py`` asserts every phrase is in its prompt and every ``check``
resolves. ``check`` is ``module:function`` under ``logos_hypothesis``. A rule marked ``content``
is a judgment the model makes; code cannot verify it, so the prompt gives it as guidance.
"""

from typing import NamedTuple


class Rule(NamedTuple):
    phrase: str
    check: str


ENGINE = (
    Rule(
        "Search and screening use only a locked protocol.",
        "evidence.screening:_screen",
    ),
    Rule(
        "only columns of its dictionary.",
        "evidence.protocol:_refusal",
    ),
    Rule(
        "run_search takes only search strings of the protocol.",
        "evidence.search:_run_search",
    ),
    Rule("A source that failed has no finding", "evidence.search:check_search_log"),
    Rule("If kappa stays below the target", "evidence.screening:check_screening"),
    Rule("After max_search_rounds rounds no round runs", "evidence.search:_run_search"),
    Rule("The PRISMA counts come from code.", "evidence.search:build_prisma"),
    Rule(
        "Each quote is copied from the abstract and each number is in its quote.",
        "evidence.cards:card_problems",
    ),
    Rule("appraise every card.", "evidence.appraisal:check_appraisal"),
    Rule("Counts, gaps and testability come from code", "evidence.evidence_map:build_map"),
    Rule(
        "sits on one cell of the evidence map, and every card it cites is in that cell",
        "hypotheses:hypothesis_problems",
    ),
    Rule(
        "makes a claim (exposure, outcome, prediction) that no other hypothesis makes",
        "hypotheses:check_hypotheses",
    ),
    Rule(
        "names at least one confounder, and every confounder cites cards that exist",
        "hypotheses:hypothesis_problems",
    ),
    Rule(
        'A claim_type "causal" is an effect under stated assumptions',
        "hypotheses:hypothesis_problems",
    ),
    Rule(
        "has a draft estimand with population, exposure contrast, outcome and summary measure,"
        " none empty",
        "hypotheses:hypothesis_problems",
    ),
    Rule(
        "has a falsification with a text and a zone of two values (an open end is null) and a unit",
        "hypotheses:hypothesis_problems",
    ),
    Rule(
        "lists exposure and outcome columns of the dictionary (covariates too), and its cell is "
        "testable with the dataset",
        "hypotheses:hypothesis_problems",
    ),
    Rule(
        "select_set with at least two known hypotheses that make distinct claims",
        "hypotheses:_set_problems",
    ),
)

CARDS = (
    Rule(
        "population, setting, design and sample_size each have a value and a quote.",
        "evidence.cards:card_problems",
    ),
    Rule(
        "A quote is copied from the abstract word for word.",
        "evidence.cards:card_problems",
    ),
    Rule(
        "value, ci_low and ci_high are numbers that appear in that effect's quote.",
        "evidence.cards:card_problems",
    ),
    Rule(
        "use no other key.",
        "evidence.cards:card_problems",
    ),
)

APPRAISAL = (
    Rule(
        "The appraisals have exactly the card_ids of the task",
        "evidence.appraisal:_id_problems",
    ),
    Rule("design is one of", "evidence.models:Appraisal"),
    Rule("risk_of_bias is low, some_concerns or high.", "evidence.models:Appraisal"),
    Rule(
        "population_match is true only when the study's population is the review population",
        "content",
    ),
)

SCREENING = (
    Rule(
        "Answer with one decision for every record shown, and no other record",
        "evidence.screening:_problems",
    ),
    Rule(
        "When include is false, reason is required and is exactly one of",
        "evidence.screening:_problems",
    ),
    Rule("When include is true, reason must be null.", "evidence.screening:_problems"),
)

SUPPORT = (
    Rule(
        "The judgments have exactly the ids of the task",
        "evidence.support:_problems",
    ),
    Rule("verdict is supports, partial or no.", "evidence.support:_Judgment"),
    Rule("of at most", "evidence.support:_Judgment"),
)

PRIOR_ART = (
    Rule("quote is a passage of at least four words", "hypotheses:_prior_art"),
    Rule("copied word for word from that paper's abstract", "hypotheses:_prior_art"),
    Rule("paper_id is the id of one paper of the task", "hypotheses:_prior_art"),
)
