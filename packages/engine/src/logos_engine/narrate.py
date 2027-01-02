"""What the researcher reads while the run works: one short plain sentence per activity.

The activity events carry the internal detail in their payload and a ``summary`` for the person
watching. A summary here is a template of a catalog, in the run's language, whose slots code fills
(a count, a round, a word of a closed list): a number in a sentence is a number code computed, never
one a model wrote. A kind with no template, or a template whose slots are not all given, leaves the
text the caller had, so nothing is ever lost or invented.

A stage adds the sentences of its own events with ``add``; a kind is the end of the activity type
(``review``, ``progress``) with a variant after a dot when the sentence differs (``review.clean``).
A leaf module: it imports nothing of the engine.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

__all__ = ["add", "cause_of", "narrate", "note_of", "turn_note"]

DEFAULT = "en"
_NOTE_CHARS = 200
_DIGIT = re.compile(r"\d")
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s")

#: The sentences of the engine and the harness, by language, then kind.
_TEMPLATES: dict[str, dict[str, str]] = {
    "en": {
        "agent.turn": "Looking at what the last action produced and choosing the next step.",
        "agent.compact": "Turn {turn}: the earlier turns were folded into a summary to make room.",
        "agent.tool": "One action finished.",
        "agent.tool.failed": "One action failed ({cause}); the assistant reads the error and tries "
        "another way.",
        "agent.done.finished": "Finished this part after {turns} turns.",
        "agent.done.tokens": "Stopped after {turns} turns: the token budget of this part ran out.",
        "agent.done.turns": "Stopped after {turns} turns: the turn limit was reached.",
        "agent.done.time": "Stopped after {turns} turns: the time limit was reached.",
        "agent.done.rejected": "Stopped after {turns} turns: its answers were turned down again "
        "and again.",
        "agent.done.error": "Stopped after {turns} turns because of an error.",
        "agent.done.other": "Stopped after {turns} turns.",
        "usage.assumed": "The model provider reported no usage, so {tokens} tokens were charged to "
        "stay on the safe side.",
        "action.user": "Your decision was recorded.",
        "action.agent": "A step the assistant took was recorded.",
        "action.queued": "A step is waiting for your approval.",
        "action.refused": "A step was refused and was not applied.",
        "question_data": "The data that goes with the question was sent.",
        "review.clean": "Review round {round}: {findings} remarks, none blocks the next step.",
        "review.blocking": "Review round {round}: {findings} remarks, {blocking} must be fixed "
        "before going on.",
        "review.incomplete": "The independent review did not receive every answer.",
        "review.unavailable": "Provider unavailable.",
        "review.timeout": "The review deadline expired.",
        "review.no_answer": "The review model gave no usable answer.",
        "review.failed_reviewer": "Independent review incomplete ({reviewer}). {reason}",
        "review.stable.clean": "Last review of the settled version: nothing blocks.",
        "review.stable.blocking": "Last review of the settled version: {blocking} must be fixed.",
        "item.green": "Check {key} is met.",
        "item.red": "Check {key} is not met yet and needs work.",
        "item.needs_you": "Check {key} needs your decision.",
        "item.not_applicable": "Check {key} does not apply this time.",
        "answer_kept": "Kept your answer: {topic} of {column} is {word}.",
        "revise.budget": "{count} requested change(s) were not done: no revision turn was left.",
        "step_retry": "A step failed and is being tried once more.",
        "provider_unavailable": "The model service is not answering; waiting {wait} s, then the "
        "run goes on (pause {pauses} of {limit}).",
        "provider_reopens": "The model service is closed for now (most often a usage limit) and "
        "opens again in about {minutes} min; the run waits, then goes on by itself.",
        "run_reused": "Continuing from the earlier run: {count} finished step(s) are reused.",
        "run_reused_checkpoint": "Continuing from the earlier run's saved workspace ({step}).",
        "run_revising": "Revising from the earlier run: {count} finished step(s) are reused and "
        "{findings} remark(s) are to be addressed.",
        "run_revising_workspace": "Revising from the earlier run: its workspace of {count} "
        "object(s) is reused and {findings} remark(s) are to be addressed.",
        "step.work": "Starting the work: writing and repairing each item of this stage.",
        "step.review": "Moving on to the review and the hand-off.",
        "assumption": 'Running on its own, the assistant took "{default}" for the question: '
        "{question}",
        "ask_user": "Asking you: {question}",
        "ask_user_answered.researcher": "You answered: {label}",
        "ask_user_answered.agent": "The assistant took the recommended answer: {label}",
        "content.scope.goal": "Wrote down the research goal.",
        "content.problem.subquestion": "Split off a sub-question.",
        "content.problem.risk": "Noted a risk to the question.",
        "content.topic.evaluated": "Weighed a topic of the field.",
        "content.search.strategy": "Planned how to search the literature.",
        "content.search.query": "Chose a search query.",
        "content.search.sources": "Chose the sources to search.",
        "content.literature.batch": "Received a batch of search results.",
        "content.literature.merged": "Merged the results that were the same paper.",
        "content.literature.collected": "Finished collecting the literature.",
        "content.screen.criteria": "Set the rules for keeping a paper.",
        "content.screen.scored": "Scored a paper against the rules.",
        "content.screen.rejected": "Left a paper out.",
        "content.screen.kept": "Kept a paper.",
        "content.card.extracted": "Read a paper and wrote down its main points.",
        "content.synthesis.cluster": "Grouped papers that say alike.",
        "content.synthesis.set_aside": "Set a group of papers aside.",
        "content.synthesis.overview": "Wrote the overall picture of the literature.",
        "content.synthesis.tension": "Found two sources that disagree.",
        "content.synthesis.gap": "Found a gap in the literature.",
        "content.synthesis.ranked": "Ranked the directions.",
        "content.debate.turn": "A round of challenge to a hypothesis.",
        "content.hypothesis.drafted": "Drafted a hypothesis.",
        "content.idea.set_aside": "Set an idea aside.",
        "content.hypothesis.selected": "Chose a hypothesis.",
        "content.hypothesis.checked": "Checked a hypothesis.",
        "content.rule.checked": "Checked a rule.",
        "content.map.node": "Added a concept to the map.",
        "content.map.edge": "Linked two concepts on the map.",
        "content.canvas.piece": "Added a piece to the overview board.",
    },
    "vi": {
        "agent.turn": "Đang đọc kết quả của bước vừa làm và chọn bước tiếp theo.",
        "agent.compact": "Lượt {turn}: các lượt trước đã được gộp thành bản tóm tắt để lấy chỗ.",
        "agent.tool": "Một thao tác đã chạy xong.",
        "agent.tool.failed": "Một thao tác lỗi ({cause}); trợ lý đọc lỗi và thử cách khác.",
        "agent.done.finished": "Xong phần việc này sau {turns} lượt.",
        "agent.done.tokens": "Dừng sau {turns} lượt: đã hết ngân sách token của phần này.",
        "agent.done.turns": "Dừng sau {turns} lượt: đã hết số lượt cho phép.",
        "agent.done.time": "Dừng sau {turns} lượt: đã hết thời gian cho phép.",
        "agent.done.rejected": "Dừng sau {turns} lượt: các câu trả lời bị từ chối nhiều lần liên "
        "tiếp.",
        "agent.done.error": "Dừng sau {turns} lượt vì có lỗi.",
        "agent.done.other": "Dừng sau {turns} lượt.",
        "usage.assumed": "Nhà cung cấp mô hình không báo mức dùng, nên đã tính {tokens} token để "
        "giữ ngân sách an toàn.",
        "action.user": "Đã ghi lại quyết định của bạn.",
        "action.agent": "Đã ghi lại một bước trợ lý vừa làm.",
        "action.queued": "Một bước đang chờ bạn duyệt.",
        "action.refused": "Một bước bị từ chối nên chưa được áp dụng.",
        "question_data": "Đã gửi dữ liệu đi kèm câu hỏi.",
        "review.clean": "Rà soát lần {round}: {findings} nhận xét, không có điểm nào chặn bước "
        "tiếp theo.",
        "review.blocking": "Rà soát lần {round}: {findings} nhận xét, trong đó {blocking} điểm "
        "cần sửa trước khi đi tiếp.",
        "review.incomplete": "Rà soát độc lập chưa nhận đủ phản hồi.",
        "review.unavailable": "Lỗi nhà cung cấp.",
        "review.timeout": "Đã hết hạn rà soát.",
        "review.no_answer": "Mô hình rà soát chưa đưa ra câu trả lời dùng được.",
        "review.failed_reviewer": "Rà soát độc lập chưa hoàn tất ({reviewer}). {reason}",
        "review.stable.clean": "Rà soát lần cuối khi bản đã ổn định: không có điểm nào chặn.",
        "review.stable.blocking": "Rà soát lần cuối khi bản đã ổn định: còn {blocking} điểm cần "
        "sửa.",
        "item.green": "Mục {key} đã đạt yêu cầu.",
        "item.red": "Mục {key} chưa đạt, cần sửa thêm.",
        "item.needs_you": "Mục {key} cần bạn quyết định.",
        "item.not_applicable": "Mục {key} không áp dụng lần này.",
        "answer_kept": "Đã ghi lại câu trả lời của bạn: {topic} của cột {column} là {word}.",
        "revise.budget": "Chưa làm được {count} yêu cầu sửa vì đã hết lượt chỉnh sửa.",
        "step_retry": "Một bước bị lỗi, đang thử lại một lần.",
        "provider_unavailable": "Dịch vụ mô hình tạm không phản hồi; chờ {wait} giây rồi chạy "
        "tiếp (lần chờ {pauses}/{limit}).",
        "provider_reopens": "Dịch vụ mô hình đang tạm đóng (thường do hết hạn mức), khoảng "
        "{minutes} phút nữa mở lại; lần chạy tự chờ rồi chạy tiếp.",
        "run_reused": "Tiếp tục từ lần chạy trước: dùng lại {count} bước đã xong.",
        "run_reused_checkpoint": "Tiếp tục từ workspace đã lưu của lần chạy trước ({step}).",
        "run_revising": "Sửa lại từ lần chạy trước: dùng lại {count} bước đã xong, còn {findings} "
        "nhận xét cần xử lý.",
        "run_revising_workspace": "Sửa lại từ lần chạy trước: dùng lại không gian làm việc "
        "({count} đối tượng), còn {findings} nhận xét cần xử lý.",
        "step.work": "Bắt đầu làm việc: viết và sửa từng mục của giai đoạn này.",
        "step.review": "Chuyển sang rà soát và bàn giao.",
        "assumption": "Chạy tự động, trợ lý chọn «{default}» cho câu hỏi: {question}",
        "ask_user": "Đang hỏi bạn: {question}",
        "ask_user_answered.researcher": "Bạn đã trả lời: {label}",
        "ask_user_answered.agent": "Trợ lý chọn phương án được đề xuất: {label}",
        "content.scope.goal": "Đã ghi lại mục tiêu nghiên cứu.",
        "content.problem.subquestion": "Đã tách ra một câu hỏi con.",
        "content.problem.risk": "Đã ghi một rủi ro của câu hỏi.",
        "content.topic.evaluated": "Đã cân nhắc một chủ đề của lĩnh vực.",
        "content.search.strategy": "Đã lên cách tìm tài liệu.",
        "content.search.query": "Đã chọn một truy vấn tìm tài liệu.",
        "content.search.sources": "Đã chọn các nguồn để tìm.",
        "content.literature.batch": "Đã nhận một đợt kết quả tìm kiếm.",
        "content.literature.merged": "Đã gộp các kết quả trùng một bài.",
        "content.literature.collected": "Đã thu thập xong tài liệu.",
        "content.screen.criteria": "Đã đặt tiêu chí giữ một bài.",
        "content.screen.scored": "Đã chấm một bài theo tiêu chí.",
        "content.screen.rejected": "Đã loại một bài.",
        "content.screen.kept": "Đã giữ lại một bài.",
        "content.card.extracted": "Đã đọc một bài và ghi lại các ý chính.",
        "content.synthesis.cluster": "Đã gom các bài nói giống nhau thành một nhóm.",
        "content.synthesis.set_aside": "Đã gác một nhóm bài sang bên.",
        "content.synthesis.overview": "Đã viết bức tranh chung của tài liệu.",
        "content.synthesis.tension": "Đã thấy hai nguồn nói trái nhau.",
        "content.synthesis.gap": "Đã thấy một khoảng trống trong tài liệu.",
        "content.synthesis.ranked": "Đã xếp hạng các hướng.",
        "content.debate.turn": "Một vòng phản biện cho một giả thuyết.",
        "content.hypothesis.drafted": "Đã soạn một giả thuyết.",
        "content.idea.set_aside": "Đã gác một ý tưởng sang bên.",
        "content.hypothesis.selected": "Đã chọn một giả thuyết.",
        "content.hypothesis.checked": "Đã kiểm tra một giả thuyết.",
        "content.rule.checked": "Đã kiểm tra một quy tắc.",
        "content.map.node": "Đã thêm một khái niệm vào bản đồ.",
        "content.map.edge": "Đã nối hai khái niệm trên bản đồ.",
        "content.canvas.piece": "Đã thêm một mảnh vào bảng tổng quan.",
    },
}

#: Why an action failed, as a phrase in a sentence, by language, then the cause code.
_CAUSES: dict[str, dict[str, str]] = {
    "en": {
        "invalid_arguments": "it was given the wrong arguments",
        "unknown_tool": "it asked for something that does not exist",
        "refused": "a check refused it",
        "external_source": "an outside source did not answer",
        "reply_cut": "the reply was cut short",
        "tool_exception": "an internal error",
        "undetermined": "the cause is not known",
    },
    "vi": {
        "invalid_arguments": "tham số chưa đúng",
        "unknown_tool": "yêu cầu một thứ không có",
        "refused": "một phép kiểm tra từ chối",
        "external_source": "nguồn bên ngoài không trả lời",
        "reply_cut": "câu trả lời bị cắt ngang",
        "tool_exception": "lỗi bên trong",
        "undetermined": "chưa rõ nguyên nhân",
    },
}


def add(templates: Mapping[str, Mapping[str, str]]) -> None:
    """Register the sentences of a stage, by language then kind. A kind keeps one sentence per
    language: registering it twice with different words is a mistake."""
    for language, kinds in templates.items():
        have = _TEMPLATES.setdefault(language, {})
        for kind, text in kinds.items():
            if have.get(kind, text) != text:
                raise ValueError(f"narration kind {kind!r} is already worded in {language!r}")
            have[kind] = text


def _language(host: Any) -> str:
    language = host if isinstance(host, str) else getattr(host, "language", DEFAULT)
    return language if language in _TEMPLATES else DEFAULT


def narrate(host: Any, kind: str, fallback: str, **slots: Any) -> str:
    """The sentence of ``kind`` in the language of ``host`` (a run context, or a language) with
    ``slots`` filled by code; ``fallback`` when the kind has no template or a slot is missing."""
    template = _TEMPLATES[_language(host)].get(kind)
    if template is None:
        return fallback
    try:
        return template.format(**slots)
    except (KeyError, IndexError, ValueError):
        return fallback


def cause_of(host: Any, cause: str) -> str:
    """The words for a failure cause code in the language of ``host``."""
    words = _CAUSES[_language(host)]
    return words.get(cause, words["undetermined"])


def note_of(text: str) -> str | None:
    """The first sentences of what a model wrote for the researcher, when it holds no digit: a
    number in a summary is never the model's. None when nothing is left to show."""
    text = " ".join(text.split())
    if not text or _DIGIT.search(text):
        return None
    if len(text) <= _NOTE_CHARS:
        return text
    cut = text[:_NOTE_CHARS]
    sentences = _SENTENCE_END.split(cut)
    return sentences[0] if len(sentences) > 1 else cut.rstrip() + "…"


def turn_note(host: Any, turn: int, note: str, fallback: str) -> str:
    """The summary of an agent turn: what the model said it was doing (digit-free), else the
    plain sentence of the turn."""
    return note_of(note) or narrate(host, "agent.turn", fallback, turn=turn)
