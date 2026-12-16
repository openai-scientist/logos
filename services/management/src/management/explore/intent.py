"""Conservative recognition of explicit report creation requests."""

import re

_COMMAND = re.compile(
    r"^\s*(?:(?:please|hãy|vui lòng|làm ơn)\s+)?"
    r"(?:create|write|generate|prepare|produce|draft|make|lập|tạo|viết|soạn|làm)\s+"
    r"(?:(?:me|us|a|an|the|một|cho tôi|giúp tôi|giúp mình|chi tiết|detailed|full)\s+)*"
    r"(?:report|báo cáo)\b",
    re.IGNORECASE,
)


_UNCERTAIN = re.compile(
    r"^\s*(?:i(?:'d| would) like|i (?:want|need)|could you|can you|tôi muốn|mình muốn)"
    r".{0,120}\b(?:report|báo cáo)\b",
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
