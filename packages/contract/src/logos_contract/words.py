"""The plain words a researcher reads for each name the code uses for itself.

One dictionary per closed list, keyed by the value that is stored or sent. A question, a report or
a summary that shows one of these values to a researcher looks it up here and shows the words; a
value is never printed as it is stored. The words are English: a reading in another language is a
layer over this one, so no key changes.
"""

from __future__ import annotations

#: The verdict of the dataset on the question (``Fitness``).
VERDICT_WORDS: dict[str, str] = {
    "fit": "fit for the question",
    "fit_with_limits": "usable, with limits",
    "not_fit": "not fit for the question",
}

#: The axes of a pair of columns, in the order a table reads them.
AXIS_LABELS: dict[str, str] = {
    "timing": "Time order",
    "measurement": "Measurement",
    "sample_strength": "Enough rows",
    "missing": "Missing answers",
    "positivity": "Contrast between groups",
    "cluster": "Repeated units",
    "generalisation": "Who it speaks for",
}

#: The predicted direction of a hypothesis.
DIRECTION_WORDS: dict[str, str] = {
    "> 0": "higher exposure, higher outcome",
    "< 0": "higher exposure, lower outcome",
    "!= 0": "a difference in either direction",
    "≈ 0": "no meaningful difference",
}

#: The explanations that compete with a hypothesis (``RivalKind``).
RIVAL_WORDS: dict[str, str] = {
    "direct_effect": "another column acts on the outcome directly",
    "confounder": "a cause of both the exposure and the outcome",
    "reverse_order": "the outcome comes first and shapes the exposure",
    "selection": "who is in the table depends on the exposure and the outcome",
    "measurement_error": "a column measures its concept badly",
    "mediator": "the exposure acts through a third column",
}

#: What the earlier studies say of a hypothesis's pair, by its contribution type
#: (``ContributionType``).
CONTRIBUTION_WORDS: dict[str, str] = {
    "true_gap": "no study was found among the records the search read: at least two sources "
    "answered, no page was full and every record they returned was screened",
    "search_limited": "no study was placed here, but the search cannot show that none exists",
    "conflict_resolution": "studies disagree about the direction of the effect",
    "extension": "studies exist but are weak or are about other populations",
    "replication": "studies exist and a new study would repeat them",
    "user_defined": "the claim you stated",
}

#: What a study of the claim adds to the earlier work, in a few words (``ContributionType``).
CONTRIBUTION_NAMES: dict[str, str] = {
    "true_gap": "a gap that no earlier study fills",
    "search_limited": "a possible gap that the search could not confirm",
    "conflict_resolution": "an attempt to settle a conflict between earlier studies",
    "extension": "an extension of earlier work",
    "replication": "a replication of earlier work",
    "user_defined": "your own claim",
}

#: The claim a hypothesis makes (``claim_type``).
CLAIM_TYPE_WORDS: dict[str, str] = {
    "association": "a link between the columns, not proof of cause",
    "causal": "that the exposure causes the outcome",
}

#: The kind of claim a finding makes (``claim_kind``).
CLAIM_KIND_WORDS: dict[str, str] = {
    "describes": "a description of the data",
    "compares": "a comparison of groups",
    "associates": "a link between two columns, not proof of cause",
    "effect": "an effect of the exposure on the outcome",
}

#: When a column was fixed against the exposure (``TIME_TIERS``).
TIER_WORDS: dict[str, str] = {
    "before": "fixed before the exposure",
    "concurrent": "fixed at the same time as the exposure",
    "after": "fixed after the exposure",
}

#: What a decision record decides, as a phrase that ends where its subject goes (``{subject}``).
DECISION_KIND_WORDS: dict[str, str] = {
    "column_meaning": "what {subject} holds",
    "column_unit": "the unit of {subject}",
    "column_type": "how {subject} is stored",
    "column_measure": "how {subject} measures",
    "column_role": "the part {subject} plays in the question",
    "column_time": "when {subject} was recorded",
    "question_column": "the column that answers {subject}",
    "sensitive": "whether {subject} holds sensitive data",
    "fitness": "whether the data can answer the question",
    "origin_part": "where the data came from ({subject})",
    "hypothesis_aim": "why {subject} is proposed",
    "claim_part": "the {subject} of your claim",
    "question_kind": "what the question of {subject} asks",
    "assignment": "how the exposure of {subject} was assigned",
    "direction": "the expected direction of {subject}",
    "mechanism": "how the exposure of {subject} would change its outcome",
    "covariate_role": "what the third column is to {subject}",
    "unmeasured_cause": "a cause that no column measures ({subject})",
    "gap": "the gaps in earlier studies",
    "margin": "the smallest effect that matters for {subject}",
    "student_forecast": "your forecast that {subject} is supported",
    "adjustment_set": "which other columns to hold steady for {subject}",
    "exposure_form": "how the exposure of {subject} enters the analysis",
    "rows_kept": "which rows {subject} keeps",
    "family": "the kind of model of {subject}",
    "claim": "the claim the result of {subject} allows",
    "next_step": "the next step for {subject}",
    "answer_selected": "which answer you selected for {subject}",
    "exploration_seen": "which exploration results were shown for {subject}",
    "review_finding": "a point of the review ({subject})",
}

#: Names the code gives a state in a reason text, and the words a reader gets. Only these are
#: replaced: any other word with an underscore may be the name of a column.
PLAIN_WORDS: dict[str, str] = {
    "self_selected": "self-selected",
    "cross_section": "cross-section",
    "no_covariates": "no covariates to adjust for",
    "not_read": "not read",
    "fit_with_limits": "usable, with limits",
    "not_fit": "not fit",
    # why a screening check could not judge a pair
    "many_levels": "a column has too many levels to compare",
    "too_few_rows": "too few rows",
    "check_failed": "the check could not run",
    "not_finite": "a number could not be computed",
}
