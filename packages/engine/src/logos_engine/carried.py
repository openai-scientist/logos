"""What the data stage already asked the researcher, and what they answered, at the head of a later
stage's task: every question of that stage with the option they chose (an "I don't know" is an
answer) and the whole list of points they were shown at its end.

A later stage asks a thing again only when it finds a contradiction that was not there when they
answered, and then it says which. A researcher who answered "I don't know" gets the plan built with
the conservative reading and the uncertainty stated; they are not asked again."""

from __future__ import annotations

from typing import Any

#: How much of a question the head quotes; ``read_object("snapshot")`` holds it whole.
_QUOTED = 360

_WORDS = {
    "asked": (
        "The researcher already answered these questions at the data step. Do not ask any of them "
        "again; ask only when you find a contradiction that was not there when they answered, and "
        'say which. When the answer is "unknown", build the conservative plan, state the '
        "uncertainty and say what you did:\n",
        "Người nghiên cứu đã trả lời các câu hỏi này ở bước dữ liệu. Đừng hỏi lại câu nào; chỉ "
        "hỏi khi bạn thấy một mâu thuẫn mới chưa có lúc họ trả lời, và nêu rõ đó là mâu thuẫn "
        'nào. Khi câu trả lời là "chưa rõ", hãy dựng phương án thận trọng, nói rõ điều chưa '
        "chắc và việc bạn đã làm:\n",
    ),
    "points": (
        "The whole list of points the researcher was shown at the end of the data step (the "
        "gate showed only the first few):\n",
        "Toàn bộ các điểm người nghiên cứu đã được xem ở cuối bước dữ liệu (cổng chỉ hiện vài "
        "điểm đầu):\n",
    ),
    "answer": ("answered", "trả lời"),
    "typed": ("typed", "đã gõ"),
}


def _say(key: str, language: str) -> str:
    english, vietnamese = _WORDS[key]
    return vietnamese if language == "vi" else english


def _line(answer: dict[str, Any], language: str) -> str:
    asked = " ".join(str(answer.get("asked", "")).split())
    if len(asked) > _QUOTED:
        asked = asked[:_QUOTED] + "..."
    typed = " ".join(str(answer.get("typed", "")).split())
    gate = f" [{answer['gate_id']}]" if answer.get("gate_id") else ""
    said = f"{_say('answer', language)}: {answer.get('chosen') or '-'}"
    if typed:
        said += f"; {_say('typed', language)}: {typed}"
    return f"- {asked}{gate} -> {said}"


def block(snapshot: dict[str, Any], language: str) -> str:
    """The head of a task for what the data stage asked and the points it showed; empty when the
    snapshot holds neither."""
    parts = []
    if answers := snapshot.get("researcher_answers") or []:
        lines = "\n".join(_line(a, language) for a in answers)
        parts.append(_say("asked", language) + lines + "\n")
    if points := snapshot.get("review_points") or []:
        parts.append(_say("points", language) + "\n".join(f"- {p}" for p in points) + "\n")
    return "\n".join(parts) + "\n" if parts else ""
