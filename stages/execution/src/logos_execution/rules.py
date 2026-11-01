"""Hard rules stated in the engine prompt, each with the code that enforces it.

``tests/unit/test_prompt_rules.py`` asserts every phrase is in the prompt and every ``check``
resolves. ``check`` is ``module:function`` under ``logos_execution``. A rule marked ``content`` is
a judgment of the model that code cannot verify; the prompt gives it as guidance.
"""

from typing import NamedTuple


class Rule(NamedTuple):
    phrase: str
    check: str


ENGINE = (
    Rule("A scan already in the ledger is refused.", "tools.exploration:_same_scan"),
    Rule(
        "an entry of the envelope with an error is repaired with rerun_program; a posted result "
        "is final.",
        "tools.unseal:_rerun",
    ),
    Rule(
        "request_unseal opens the results once the lock, the rehearsal and every posted program "
        "are in order.",
        "tools.unseal:unseal_refusal",
    ),
    Rule("A flag never changes a verdict; it lowers the grade.", "report.grade:grade"),
    Rule("Do not argue with a verdict: report it.", "content"),
    Rule(
        "the streak rule below does not end the exploration before every hypothesis has a scan.",
        "exploration:stop_reason",
    ),
    Rule(
        "Modifiers are categorical columns that are not the exposure, the outcome or a "
        "population filter of the program; only linear families are scanned.",
        "data.subgroups:_refusal",
    ),
    Rule("A scan takes at most explore_max_modifiers modifiers.", "tools.exploration:_explore"),
    Rule(
        "the settings cap the procedures and end the exploration after a streak of procedures "
        "under their bar.",
        "exploration:stop_reason",
    ),
    Rule("Propose every surprising ledger entry as a candidate", "items:check_exploration"),
    Rule(
        "your sentence may hold no number that is not in the entry",
        "tools.exploration:_propose",
    ),
    Rule(
        "Only once the run has as many candidates as the settings allow, set a further surprise "
        "aside with a reason, under the same number rule",
        "tools.exploration:_set_aside",
    ),
    Rule(
        "code tests each candidate on the reserve rows, then on the validation source, and sets "
        "its tier.",
        "tools.exploration:_confirm",
    ),
    Rule(
        "The adjusted p of a candidate is its one-sided p times explore_max_candidates",
        "tools.exploration:_confirm",
    ),
    Rule("It changes the covariates or the population.", "tools.analysis:_post_hoc"),
    Rule(
        "Its reason may hold no number except in a plan identifier such as H1.",
        "tools.common:number_refusal",
    ),
    Rule(
        "Its text may hold no number except in a plan identifier such as H1: numbers come from "
        "code.",
        "tools.analysis:_deviate",
    ),
    Rule("Record every departure from the plan with deviate", "content"),
)
