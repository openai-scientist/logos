"""The research words a person new to it meets on a card or in a message, each said plainly.
The assistant is asked to explain them as it writes, and does not always: the platform says them
here, beside the text, for the screen to open on a tap."""

import re
from typing import Any

#: word → (how it is written, what it means). The first words are the platform's own.
_WORDS: dict[str, tuple[str, str]] = {
    "sealed rows": (
        r"seal(ed|ing)?\b|held[- ]out|holdout|(kept|set) aside|reserved for (later|confirm)",
        "Rows kept aside, unread, until the plan is fixed. They are opened once, for one final "
        "check that nobody could have fitted the plan to.",
    ),
    "lock": (
        r"\b(un)?lock(ed|s|ing)?\b",
        "Fix the plan, so that nobody changes it after seeing a result.",
    ),
    "family": (
        r"\b(the|this|each|one|a) family\b(?! size)|\bfamily of\b",
        "The questions of this study that are judged together. The more you ask, the likelier one "
        "looks true by luck, so the rules allow for it.",
    ),
    "rehearsal": (
        r"\brehears|dry[- ]run|simulated check",
        "A trial of the plan on made-up results, to see that it works before it reads yours.",
    ),
    "hand off": (
        r"\bhand(s|ed|ing)?[- ]?(off|on)\b",
        "Pass what was made here to the next step of the study.",
    ),
    "outcome": (r"\boutcomes?\b", "The result you care about, such as a price or a yes or no."),
    "confirm": (
        r"\bconfirm(ation|atory|s|ed)\b",
        "Test an idea on rows that were not used to find it. Only this can show that it holds.",
    ),
    "exploratory": (
        r"\bexplorat(ory|ion)\b|post-look",
        "Found by looking at the data: a lead to test later, not a proof.",
    ),
    "interval": (
        r"\b(confidence |uncertainty |welch[\w ]* )?intervals?\b|\bCI\b",
        "The range the true number plausibly lies in. The narrower, the surer. When it holds "
        "zero, there may be no difference at all.",
    ),
    "adjusted": (
        r"\b(un)?adjust(ed|ment|s|ing|_for)?\b|accounting for|held equal|covariates?\b",
        "Compared between cases that are alike in the other things known about them, so that "
        "those do not explain the difference. Unadjusted is the plain difference.",
    ),
    "association": (
        r"\bassociat(ion|ions|ed)\b|\bobservational\b",
        "Two things go together in the records. It does not show that one makes the other happen.",
    ),
    "causal": (
        r"\b(non-?)?causa(l|lly|tion)\b",
        "That one thing makes the other happen, not only that they go together.",
    ),
    "confounder": (
        r"\bconfound",
        "Something else that differs between the groups and could be the real reason.",
    ),
    "randomized": (
        r"\brandomi[sz]ed\b|\brandom(ly)? assign",
        "Who gets what is drawn by lot, so the groups differ in nothing else. It is the surest "
        "way to learn what makes a difference.",
    ),
    "estimand": (r"\bestimands?\b", "The exact number the study sets out to find."),
    "estimator": (r"\bestimators?\b", "The way that number is worked out from the rows."),
    "robust": (
        r"\brobust|\bsensitivit(y|ies)\b|model[- ]dependent",
        "Whether the answer stays the same when it is worked out in another reasonable way.",
    ),
    "assumption": (
        r"\bassumptions?\b",
        "Something taken as true that the data cannot show. If it is wrong, so may the answer be.",
    ),
    "rival explanation": (
        r"\brivals?\b",
        "Another reason that would give the same result.",
    ),
    "clustering": (
        r"\bcluster(ed|ing)\b|\bindependen(t|ce)\b[^.]{0,20}\b(rows?|records?|sales?)\b|"
        r"\b(rows?|records?|sales?)\b[^.]{0,24}\bindependen(t|ce)\b|within-\w+ dependence",
        "Rows that belong together, such as sales of one shop, say less than as many unrelated "
        "rows. Ignoring it makes the answer look surer than it is.",
    ),
    "bootstrap": (
        r"\bbootstrap",
        "Drawing the rows again many times to see how much the answer moves by luck.",
    ),
    "regression": (
        r"\bregressions?\b|\bcoefficients?\b",
        "A way to tell apart what several things each add to a result.",
    ),
    "subgroup": (r"\bsub-?groups?\b", "A part of the cases looked at on its own."),
    "p-value": (
        r"\bp[- ]values?\b|\bstatistically significant\b",
        "How often luck alone would give a difference this large. Small means luck is unlikely; "
        "it does not say the difference is large.",
    ),
    "smallest difference that matters": (
        r"\bsesoi\b|smallest (difference|effect|size)",
        "The least difference that would change what you do. Below it, a difference is real "
        "perhaps, but not worth acting on.",
    ),
    "missing values": (
        r"\bcomplete[- ]cases?\b|\bimput",
        "What is done with rows that have an empty cell: left out, or filled in.",
    ),
    "cutoff": (
        r"\bcut-?offs?\b", "The value where one group or decision ends and the next begins.",
    ),  # fmt: skip
    "scale": (
        r"\b(price|unit)?[- ]?scale[- ](anomal|cluster|error|problem)|\bscale cluster",
        "Some values look written in another unit, such as cents among dollars, so they stand a "
        "fixed number of times too high or too low.",
    ),
    "one-sided": (
        r"\bone-sided\b",
        "Asks only whether the number is past the line on one side, such as at least 250; far on "
        "the other side also counts as no.",
    ),
    "flexible model": (
        r"\bflexible model|\bsplines?\b",
        "A way to compare that lets a relation bend, instead of taking it as a straight line.",
    ),
    "overlap": (
        r"\b(adequate|enough|poor|common) (overlap|support)\b",
        "Whether each group holds cases like those of the other, so that there is something to "
        "compare.",
    ),
    "provenance": (r"\bprovenance\b", "Where a number came from and what was done to it."),
}
_FOUND = {word: re.compile(f"(?:{said})", re.IGNORECASE) for word, (said, _) in _WORDS.items()}


def _texts(shown: Any) -> list[str]:
    """The texts in ``shown``; the names of its fields are the code's, not the reader's."""
    if isinstance(shown, str):
        return [shown]
    if isinstance(shown, dict):
        shown = shown.values()
    elif not isinstance(shown, list | tuple):
        return []
    return [text for x in shown for text in _texts(x)]


def terms_in(*shown: Any) -> dict[str, str]:
    """The words of ``_WORDS`` in what is shown (texts, or the values of a card), explained."""
    text = "\n".join(_texts(shown))
    return {word: _WORDS[word][1] for word, said in _FOUND.items() if said.search(text)}
