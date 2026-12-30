"""Conservative recognition of explicit report creation requests."""

import re

_COMMAND = re.compile(
    r"^\s*(?:(?:please)\s+)?"
    r"(?:create|write|generate|prepare|produce|draft|make|give)\s+"
    r"(?:(?:me|us|a|an|the|detailed|full|short|brief|quick|simple|small|clear|concise|complete|"
    r"comprehensive|one[- ]page|multi[- ]chart|summary|final|new|data|analysis)\s+)*"
    r"report\b",
    re.IGNORECASE,
)


_UNCERTAIN = re.compile(
    r"^\s*(?:i(?:'d| would) like|i (?:want|need)|could you|can you)"
    r".{0,120}\breport\b",
    re.IGNORECASE,
)


def classify(question: str, scope: str) -> dict[str, str]:
    if not _COMMAND.search(question):
        if _UNCERTAIN.search(question):
            return {"intent": "clarify", "reason": "possible_report_request"}
        return {"intent": "answer", "reason": "no_explicit_report_command"}
    if scope == "papers":
        return {"intent": "report_unavailable", "reason": "paper_reports_not_supported"}
    return {"intent": "report", "reason": "explicit_report_command"}
