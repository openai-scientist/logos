"""The events of a turn: what the researcher sees, in the order it happens.

Every event is a plain dict with ``v`` (the format), ``type``, ``summary`` (one Vietnamese
sentence the frontend shows as it is), ``turn_id``, ``role`` and ``model``. Every event but
``message.delta`` is written to the record before it is sent, so the record rebuilds the sequence.
An event holds only what the model was shown (after ``Disclosure``) or what it wrote, never a raw
tool result and never a key.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

VERSION = 1

AgentEvent = dict[str, Any]


class Role(StrEnum):
    """Who the agent is in this session (D12); the critic runs on another model (D10)."""

    GUIDE = "guide"  # dẫn đường
    DEMO = "demo"  # làm mẫu
    TUTOR = "tutor"  # gia sư
    ASSISTANT = "assistant"  # trợ lý
    CRITIC = "critic"  # phản biện


class Change(StrEnum):
    """How deep a data change goes: the mode decides which tiers wait for the researcher."""

    FORMAT = "format"
    VALUE = "value"
    ROWS = "rows"  # drops or merges rows
    OUTCOME = "outcome"


TURN_STARTED = "turn.started"
TURN_FINISHED = "turn.finished"
MESSAGE_DELTA = "message.delta"
MESSAGE_DONE = "message.done"
TOOL_STARTED = "tool.started"
TOOL_FINISHED = "tool.finished"
SEAL_BLOCKED = "rule.seal_blocked"
LOOK_RECORDED = "rule.look_recorded"
WITHHELD = "rule.withheld"
APPROVAL_REQUESTED = "approval.requested"
APPROVAL_DECIDED = "approval.decided"
FAST_APPROVAL = "nudge.fast_approval"
USAGE = "usage"
CRITIC_ANSWERED = "critic.answered"
CRITIC_UNAVAILABLE = "rule.critic_unavailable"
REASONING = "agent.reasoning"
PLAN_UPDATED = "plan.updated"
USER_MESSAGE_DELIVERED = "user.message.delivered"

#: the argument every tool takes besides its own: why the agent makes this call
WHY = "why"
WHY_DESCRIPTION = "One short sentence, in English: why you make this call now."

PREDICTION_QUESTION = "Bạn đoán điều gì sẽ xảy ra?"

MODE_NAMES = {"guided": "Hướng dẫn", "together": "Cùng làm", "auto": "Tự động"}
FINISHED = {
    "done": "Lượt đã xong.",
    "waiting_approval": "Lượt dừng lại để chờ bạn duyệt.",
    "failed": "Lượt bị lỗi và đã dừng.",
    "cancelled": "Lượt đã bị hủy; không còn việc nào chạy tiếp.",
    "incomplete": "The turn reached the safety net of model calls; send 'continue' to go on.",
    "paused": "The turn is paused: its budget is spent; raise it or send 'continue'.",
    "interrupted": "The turn was interrupted before it ended; send 'continue' to go on.",
}
SEAL_BLOCKED_TEXT = "Chưa niêm phong nên agent chưa được xem outcome."
LOOK_TEXT = "Đã niêm phong; lần agent xem outcome này được ghi vào sổ nhìn."
WITHHELD_TEXT = (
    "Kết quả có dòng dữ liệu thô nên không được gửi cho agent: dữ liệu dòng không rời sandbox."
)
DELTA_TEXT = "Agent đang viết câu trả lời."
CLAIM_NAMES = {"exploratory": "khám phá", "confirmatory": "xác nhận"}
NOT_INDEPENDENT = "chưa phản biện độc lập"
CRITIC_MISSING = {
    "missing": "chưa cấu hình model phản biện",
    "same_model": "model phản biện trùng model trợ lý",
}
CRITIC_TEXT = "Agent phản biện (model khác) đã trả lời."
DELIVERED_TEXT = "Agent đã nhận tin nhắn bạn gửi trong lúc chạy."
RESPONSE_NAMES = {
    "choose": "chọn",
    "answer": "trả lời",
    "clarify": "hỏi lại",
    "delegate": "giao cho hệ thống",
    "defer": "để sau",
}


def response_text(response: str, text: str | None) -> str:
    name = RESPONSE_NAMES.get(response, response)
    return f"Bạn đã {name}: {text}." if text else f"Bạn đã {name}."


def provider_text(provider: dict[str, Any]) -> str:
    code = provider.get("status_code") or "không kết nối"
    return (
        f"Nhà cung cấp model không phản hồi ({code}, {provider.get('attempts') or '?'} lần thử); "
        "lượt dừng lại, gửi 'tiếp tục' để làm tiếp."
    )


def plan_text(done: int, total: int) -> str:
    return f"Kế hoạch: xong {done}/{total} bước."


def critic_unavailable_text(reason: str) -> str:
    return f"Không chạy phản biện: {CRITIC_MISSING[reason]}; giới hạn: {NOT_INDEPENDENT}."


def with_why(schema: dict[str, Any]) -> dict[str, Any]:
    """A tool's parameter schema with ``why`` added as a required string."""
    properties = {**(schema.get("properties") or {}), WHY: {"type": "string",
                  "description": WHY_DESCRIPTION}}  # fmt: skip
    required = [*(r for r in schema.get("required") or [] if r != WHY), WHY]
    return {**schema, "properties": properties, "required": required}


def split_why(arguments: Any) -> tuple[Any, str | None]:
    """The call's arguments without ``why``, and its ``why`` (None when the call gave none)."""
    if not isinstance(arguments, dict) or WHY not in arguments:
        return arguments, None
    rest = {k: v for k, v in arguments.items() if k != WHY}
    why = arguments[WHY]
    return rest, why if isinstance(why, str) else None


class _Blank(dict):
    def __missing__(self, key: str) -> str:
        return "?"


def title_of(template: str | None, name: str, arguments: Any) -> str:
    """The tool's title with the call's arguments filled in, e.g. "Chạy bộ kiểm tra trên d1"."""
    if not template:
        return f"công cụ {name}"
    values = _Blank(arguments) if isinstance(arguments, dict) else _Blank()
    try:
        return template.format_map(values)
    except (ValueError, IndexError, AttributeError):
        return template


def tool_finished_text(title: str, status: str, duration_ms: int, discarded: bool) -> str:
    text = {
        "ran": f"Xong: {title} ({duration_ms} ms).",
        "refused": f"Bị từ chối: {title}.",
        "withheld": f"Đã chạy {title} nhưng giữ lại kết quả.",
        "failed": f"Lỗi khi chạy {title}.",
    }[status]
    if discarded:
        text += " Kết quả bị bỏ vì lượt đã hủy."
    return text


def usage_text(calls: int, input_tokens: int, output_tokens: int) -> str:
    return f"{calls} lần gọi model: {input_tokens} token vào, {output_tokens} token ra."


def fast_approval_text(seconds: float) -> str:
    return (
        f"Bạn duyệt sau {seconds:.1f} giây. Hãy đọc phần xem trước tác động "
        "trước khi duyệt một thay đổi."
    )
