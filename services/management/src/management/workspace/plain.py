"""What the platform keeps under a code, named as a person would: every summary, title and refusal
a person reads takes its words here. Codes and ids stay in the fields beside the sentence.

``say`` is the one door: whatever a card, a message or a plan says passes it, and a declared code
left in a sentence becomes its words. Each vocabulary is declared beside its codes."""

import re
from collections.abc import Iterable, Mapping
from typing import Any

from logos_data import kinds as finding_kinds
from logos_data.objects import Stored
from logos_dataset.findings import CHECK_WORDS
from logos_dataset.steps import STEP_WORDS
from logos_design.parts import PLATFORM_METHOD, SENSITIVITY
from logos_design.rules import TEXTS
from logos_question.feasibility import OUTCOME_CHECKS

#: the parts of the data a plan reads
PART = {"development": "the rows already open", "sealed": "the rows kept aside"}
#: the kinds whose last word says something else, or nothing
_WHOLE = {
    "question.handed": "approved question",
    "design.handed": "locked study plan",
    "question.protocol": "rules for choosing papers",
    "external": "outside source",
    # requests stored before the core was English only
    "xin_du_lieu": "data request",
    "doi_pham_vi": "scope change",
    "sai_lech_thiet_ke": "design deviation",
}
#: the kinds whose last word does not say what they are
_KINDS = {
    "cleanversion": "clean version of the data",
    "protocol": "study plan",
    "critique": "independent review",
    "blindreview": "independent review",
    "causalsketch": "sketch of causes",
    "challenge": "independent review",
    "challengecheck": "check of the review",
    "columnmeaning": "meaning of a column",
    "datacontext": "note about the data",
    "datasetversion": "version of the data",
    "documentextract": "passage of a document",
    "evidencecomparison": "comparison of papers",
    "evidencefinding": "finding of a paper",
    "extractionlimit": "limit of what a paper tells",
    "fulltext": "paper",
    "handed": "approved question",
    "hypothesiscandidate": "possible hypothesis",
    "lineupchoice": "choice among charts",
    "lineup": "set of charts",
    "look": "look at the data",
    "multiverse": "set of other analyses",
    "numberwarning": "warning about a number",
    "paramschange": "changed setting",
    "phaseentered": "step of the study",
    "phasesummary": "summary of a step",
    "proposedsources": "list of proposed papers",
    "purposeview": "intended use",
    "raisedquestion": "question",
    "screeningdecision": "choice about a paper",
    "seal": "choice of the rows kept aside",
    "searchrun": "search",
    "sourcecard": "paper",
    "stopped": "reason to stop",
    "studygroup": "group of papers",
    "timinganswer": "answer about time",
}


def name(code: str) -> str:
    """A kind, a field or a state in words: "critic.critique" is the independent review."""
    if code in _WHOLE:
        return _WHOLE[code]
    last = code.rsplit(".", 1)[-1]
    return _KINDS.get(last, last.replace("_", " "))


def capital(text: str) -> str:
    return text[:1].upper() + text[1:]


def _lower(text: str) -> str:
    return text[:1].lower() + text[1:]


#: the fixed answers of the stages' own fields, met in a sentence
_STATES = {
    "adjusted_association": "a link with other columns held equal",
    "above_minus_size": "not lower by more than the size that matters",
    "all_rows": "all the rows",
    "at_outcome": "at the time of the outcome",
    "at_time_zero": "at the start",
    "before_time_zero": "before the start",
    "after_time_zero": "after the start",
    "below_size": "smaller than the size that matters",
    "blind_all_rows": "all the rows, read once after the plan is locked",
    "by_group": "whole groups at a time",
    "by_time": "by time",
    "compare_groups": "a comparison of groups",
    "compare_methods": "a comparison of methods",
    "complete_case": "only rows with every value",
    "exploration_rows": "the rows already open",
    "exploratory_only": "good only for finding ideas",
    "fill_covariates": "empty cells of the other columns filled",
    "multiple_imputation": "empty cells drawn many times from what the other columns say",
    "forbidden_column": "a column that must not be used",
    "impute_in_fold": "empty cells filled from the rows each model learns from",
    "in_fold": "learned later, only from the rows each model learns from",
    "keep_row_order": "keep the order of the rows",
    "learn_in_fold": "learn only from the rows each model learns from",
    "more_unclear_size": "on the predicted side, but whether the size matters is not shown",
    "no_difference": "no difference",
    "not_answerable": "not answerable",
    "not_applicable": "does not apply",
    "not_independent": "not made by an independent reviewer",
    "not_settled": "not settled",
    "positive_class": "the answer that counts as yes",
    "proposal_kept": "suggested by the assistant and kept by you",
    "researcher_edited": "suggested by the assistant and changed by you",
    "sealed_part": "the rows kept aside",
    "split_by_group": "keep the rows of one group together",
    "survey_design": "how the survey was drawn",
    "tail_by_order": "the last rows of the file",
    "time_index": "the column that gives the time",
    PLATFORM_METHOD: "the platform's own method",
}
#: every declared code that no person would write, with its words
CODES: dict[str, str] = {
    code: _lower(said)
    for code, said in {
        **_STATES,
        **CHECK_WORDS,
        **OUTCOME_CHECKS,
        **finding_kinds.WORDS,
        **STEP_WORDS,
        **SENSITIVITY,
        **TEXTS,
    }.items()
    if "_" in code
}
#: the fields the interface or the code reads back, never a sentence
_DATA = frozenset({
    "arguments", "basis", "call_id", "code", "column", "columns", "field", "fork", "id", "ids",
    "key", "kind", "options", "ref", "refs", "responses", "tool", "type", "value", "values",
})  # fmt: skip


def _records() -> list[str]:
    found, left = set(), [Stored]
    while left:
        for made in left.pop().__subclasses__():
            found.add(made.__name__.lower())
            left.append(made)
    return sorted(found, key=len, reverse=True)


def _id_pattern() -> str:
    return rf"(?:{'|'.join(map(re.escape, _records()))})-[0-9a-f]{{12,64}}"


def say(shown: Any, *, columns: Iterable[str] = (), more: Mapping[str, str] | None = None) -> Any:
    """``shown`` with each declared code of its sentences in words and no record id. ``more``: the
    words of codes one study declared (its own methods). Left as they are: the names of
    ``columns``, anything in quotes (a value of the table), a field the code reads back, and a
    string that is nothing but a code."""
    words = {**CODES, **{k: v for k, v in (more or {}).items() if "_" in k}}
    for column in columns:
        words.pop(column, None)
    codes = "|".join(re.escape(c) for c in sorted(words, key=len, reverse=True))
    code = re.compile(rf"(?<![\w\"'“‘/.=-])`?({codes})`?(?![\w\"'”’/=-]|\.\w)")
    one = _id_pattern()
    aside = re.compile(rf"\s*[(\[](?:{one}(?:\s*(?:,|;|and)\s*)?)+[)\]]")
    alone = re.compile(rf"\b({one})\b")

    def sentence(text: str) -> str:
        if not text.strip() or " " not in text.strip():
            return text
        text = aside.sub("", text)
        text = alone.sub(lambda m: f"the recorded {name(m[1].rsplit('-', 1)[0])}", text)
        return code.sub(lambda m: words[m[1]], text)

    def walk(value: Any) -> Any:
        if isinstance(value, str):
            return sentence(value)
        if isinstance(value, Mapping):
            return {k: v if k in _DATA else walk(v) for k, v in value.items()}
        if isinstance(value, list | tuple):
            return [walk(v) for v in value]
        return value

    return walk(shown)
