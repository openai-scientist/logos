"""The lines of the plan that state a fact of a hypothesis: which rows a design reads, why a column
is left out of the main set, which set was carried, how two sets differ, and what the timing
question asks.

Code writes each with ``line(key, language, **fields)`` in the language of the run. A field is a
name, a number or a reason the records hold; a reason that code keeps as a constant is shown in
the run's language by ``reason(text, language)``."""

from __future__ import annotations

from typing import Any

#: key -> (English, Vietnamese); ``{name}`` marks a field, the same names in both forms.
TEMPLATES: dict[str, tuple[str, str]] = {
    "complete_cases": (
        "{hid}: complete cases on the exploration rows: the main set reads {used} of {rows} rows",
        "{hid}: số dòng đủ dữ liệu ở phần khám phá: bộ chính dùng {used} trên {rows} dòng",
    ),
    "complete_beside": (
        "; the designs beside it read {beside}",
        "; các thiết kế đặt cạnh nó dùng {beside}",
    ),
    "complete_differ": (
        ". They do not read the same rows: a row missing a covariate leaves that design alone, so "
        "a difference between them may come from the rows. The plan reads the same complete rows "
        "for the main program and its adjustment forks.",
        ". Chúng không dùng cùng các dòng: dòng thiếu một biến điều chỉnh chỉ rời thiết kế đó, "
        "nên chênh lệch giữa chúng có thể đến từ các dòng. Kế hoạch đọc cùng các dòng đủ dữ liệu "
        "cho chương trình chính và các nhánh điều chỉnh của nó.",
    ),
    "complete_same": (".", "."),
    "no_adjustment": ("no adjustment", "không điều chỉnh"),
    "no_column": ("no column", "không cột nào"),
    "left_out_after": (
        "{hid}: {column} is left out of the main set: {why}. A column the exposure could have "
        "changed biases the total effect; to reverse, place it before the exposure in the timing "
        "question.",
        "{hid}: {column} bị loại khỏi bộ chính: {why}. Một cột mà yếu tố nghiên cứu có thể đã "
        "làm thay đổi sẽ làm lệch tác động tổng; muốn đổi, hãy đặt nó trước yếu tố trong câu hỏi "
        "về thời điểm.",
    ),
    "left_out_collinear": (
        "{hid}: {column} is left out of the main set: it is exactly or almost a linear function "
        "of {exposure} and the other columns of the set (variance inflation factor {vif}, at the "
        "cap {cap}), and it comes later in the data card than the columns it copies. To reverse, "
        "leave out a column it copies instead.",
        "{hid}: {column} bị loại khỏi bộ chính: nó đúng hoặc gần đúng là hàm tuyến tính của "
        "{exposure} và các cột còn lại của bộ (hệ số phóng đại phương sai {vif}, ở ngưỡng {cap}), "
        "và nó nằm sau trong thẻ dữ liệu so với các cột mà nó sao chép. Muốn đổi, hãy loại một "
        "cột mà nó sao chép.",
    ),
    "set_carried": (
        "{hid}: the main set is the one you approved at the lock of an earlier run ({columns}); "
        "the agent was not asked to choose again.",
        "{hid}: bộ chính là bộ bạn đã duyệt ở lần khóa trước ({columns}); agent không được hỏi để "
        "chọn lại.",
    ),
    "comparison_adds": (
        "{hid}: the comparison {name} adjusts for {column}, which the main set leaves out ({why})",
        "{hid}: phép so sánh {name} điều chỉnh theo {column}, cột mà bộ chính bỏ ra ({why})",
    ),
    "comparison_drops": (
        "{hid}: the main set adjusts for {column}, which the comparison {name} does not: the "
        "timeline does not place it before the exposure",
        "{hid}: bộ chính điều chỉnh theo {column}, cột mà phép so sánh {name} không dùng: dòng "
        "thời gian không xếp nó trước yếu tố",
    ),
    "no_role": ("the agent gave it no role", "agent chưa gán vai trò cho nó"),
    "order_row": (
        "- {column}: when {outcome} came, relative to {exposure}, in {hids}. {before}: "
        "{outcome} was recorded first, then {exposure}; {after}: {outcome} was recorded after "
        "{exposure} "
        "({exposure} could have changed it); {unknown}: you cannot say. If nobody confirms this "
        "order, the claim stands as an association at most.",
        "- {column}: {outcome} xuất hiện khi nào so với {exposure}, trong {hids}. "
        "{before} (trước): {outcome} được ghi trước, rồi mới đến {exposure}; {after} (sau): "
        "{outcome} được ghi sau "
        "{exposure} ({exposure} có thể đã làm thay đổi {outcome}); {unknown} (chưa rõ): bạn không "
        "thể nói. Nếu không ai xác nhận thứ tự này, kết luận nhiều nhất chỉ là một mối liên quan.",
    ),
    "role_confounder": ("confounder", "yếu tố gây nhiễu"),
    "role_precision": ("precision", "tăng độ chính xác"),
    "role_instrument-excluded": ("instrument-excluded", "công cụ, loại khỏi bộ"),
    "role_mediator-excluded": ("mediator-excluded", "bước trung gian, loại khỏi bộ"),
    "role_not-related": ("not-related", "không liên quan"),
    "reason_key": ("it is a key", "nó là khóa"),
    "reason_outcome_copy": (
        "it is a near copy of the outcome",
        "nó gần như là bản sao của kết quả",
    ),
    "reason_exposure_copy": ("it is a copy of the exposure: ", "nó là bản sao của yếu tố: "),
    "reason_after": ("it came after ", "nó xuất hiện sau "),
    "reason_hide": (
        "; adjusting for it would hide part of the effect",
        "; điều chỉnh theo nó sẽ che mất một phần tác động",
    ),
    "reason_not_placed": (
        "the timeline does not confirm that it came before the exposure",
        "dòng thời gian chưa xác nhận rằng nó có trước yếu tố",
    ),
    "reason_copy": (
        "the exposure is a linear function of it or it of the exposure on the exploration rows "
        "(their variance inflation factor is at its cap), so adjusting for it takes away the "
        "exposure's own variation",
        "yếu tố là hàm tuyến tính của nó hoặc ngược lại trên các dòng khám phá (hệ số phóng đại "
        "phương sai ở ngưỡng), nên điều chỉnh theo nó làm mất chính phần biến thiên của yếu tố",
    ),
    "reason_mediator": (
        "you said it is a step between the exposure and the outcome, and adjusting for it would "
        "hold that path fixed and hide part of the effect",
        "bạn nói nó là bước nằm giữa yếu tố và kết quả, và điều chỉnh theo nó sẽ giữ cố định "
        "con đường đó và che mất một phần tác động",
    ),
    "reason_collider": (
        "you said it is changed by both the exposure and the outcome, and adjusting for it would "
        "open a path between them that is not a cause",
        "bạn nói nó chịu tác động của cả yếu tố và kết quả, và điều chỉnh theo nó sẽ mở ra một "
        "đường giữa hai bên không phải là quan hệ nhân quả",
    ),
}


def line(key: str, language: str, **fields: Any) -> str:
    """The text of ``key`` in ``language`` (``vi``, else English) with its ``fields``."""
    english, vietnamese = TEMPLATES[key]
    return (vietnamese if language == "vi" else english).format(**fields)


def _constants() -> dict[str, str]:
    """The English reasons that other parts keep as constants, by the key of their text."""
    from logos_experiment_design import adjustment, ledger  # noqa: PLC0415
    from logos_experiment_design.tools.dag import NOT_PLACED  # noqa: PLC0415

    return {
        ledger.ROLE_BAR["mediator"]: "reason_mediator",
        ledger.ROLE_BAR["collider"]: "reason_collider",
        NOT_PLACED: "reason_not_placed",
        adjustment.COPY_REASON: "reason_copy",
        "it is a key": "reason_key",
        "it is a near copy of the outcome": "reason_outcome_copy",
    }


def reason(text: str, language: str) -> str:
    """A reason code gave for barring a column, in ``language``; a reason it does not know, and the
    agent's own words after a role, stay as they are."""
    if language != "vi":
        return text
    known = _constants()
    if text in known:
        return line(known[text], language)
    copy = TEMPLATES["reason_exposure_copy"][0]
    if text.startswith(copy):
        return line("reason_exposure_copy", language) + reason(text.removeprefix(copy), language)
    after = TEMPLATES["reason_after"][0]
    if text.startswith(after):
        hide = TEMPLATES["reason_hide"][0]
        body = text.removeprefix(after).removesuffix(hide)
        return (
            line("reason_after", language)
            + body
            + (line("reason_hide", language) if text.endswith(hide) else "")
        )
    role, sep, said = text.partition(": ")
    if sep and f"role_{role}" in TEMPLATES:
        return f"{line(f'role_{role}', language)}: {said}"
    return line(f"role_{text}", language) if f"role_{text}" in TEMPLATES else text
