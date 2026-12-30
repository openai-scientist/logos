"""What the platform keeps under a code, named as a person would: every summary, title and refusal
a person reads takes its words here. Codes and ids stay in the fields beside the sentence, and what
an assistant wrote stays as it wrote it."""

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
