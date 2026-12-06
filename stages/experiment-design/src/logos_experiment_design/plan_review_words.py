"""The labels of the plan review text, each in the language of the run.

The text is built from the review object and from nothing else: a value or a reason in it is
shown as the object holds it; only these labels and frames are words of code."""

from __future__ import annotations

#: key -> (English, Vietnamese); ``{name}`` marks a field, the same names in both forms.
TEMPLATES: dict[str, tuple[str, str]] = {
    "title": ("Plan review", "Duyệt kế hoạch"),
    "question": ("Question: {text}", "Câu hỏi: {text}"),
    "reading": ("The agent's reading: {text}", "Cách đọc của agent: {text}"),
    "primary": ("Primary hypothesis {hid}: {claim}", "Giả thuyết chính {hid}: {claim}"),
    "supports": (
        "Counts as support: an effect {direction}, at least {margin}",
        "Được tính là ủng hộ: hiệu ứng {direction}, tối thiểu {margin}",
    ),
    "supports_no_margin": (
        "Counts as support: an effect {direction}; no smallest effect is set",
        "Được tính là ủng hộ: hiệu ứng {direction}; chưa đặt hiệu ứng nhỏ nhất",
    ),
    "refutes": ("Counts as refutation: {text}", "Được tính là bác bỏ: {text}"),
    "no_refutation": (
        "No refutation condition is recorded",
        "Chưa ghi điều kiện bác bỏ",
    ),
    "hypothesis": (
        "{hid}{primary}: {claim}",
        "{hid}{primary}: {claim}",
    ),
    "primary_tag": (" (primary)", " (chính)"),
    "estimand": (
        "  Estimand: {exposure} -> {outcome}; {measure}; {summary}; population: {population}",
        "  Estimand: {exposure} -> {outcome}; {measure}; {summary}; tổng thể: {population}",
    ),
    "method": (
        "  Method: {family}; contrast: {contrast}",
        "  Phương pháp: {family}; đối chiếu: {contrast}",
    ),
    "exposure": (
        "  Exposure: {form}; measure: {measure}; order: {order}",
        "  Exposure: {form}; thang đo: {measure}; thứ tự: {order}",
    ),
    "adjusted": ("  Adjusted for: {columns}", "  Có điều chỉnh theo: {columns}"),
    "adjusted_reason": ("    Why: {reason}", "    Vì: {reason}"),
    "not_adjusted": (
        "  Not adjusted for: {column} ({why})",
        "  Không điều chỉnh theo: {column} ({why})",
    ),
    "forks": ("  Comparison designs:", "  Các thiết kế so sánh:"),
    "fork": ("    {name}: {change}. {reason}", "    {name}: {change}. {reason}"),
    "no_forks": ("  Comparison designs: none", "  Các thiết kế so sánh: không có"),
    "margin": (
        "  Smallest effect that matters: {value} (set by {by}; {reason})",
        "  Hiệu ứng nhỏ nhất đáng kể: {value} (do {by} đặt; {reason})",
    ),
    "margin_stated": (
        "{value} {unit} of the share of {event}",
        "{value} {unit} của tỷ lệ {event}",
    ),
    "margin_unset": (
        "  Smallest effect that matters: not set",
        "  Hiệu ứng nhỏ nhất đáng kể: chưa đặt",
    ),
    "power": (
        "  Power: {value} (Monte Carlo error {mcse}) at the smallest effect that matters",
        "  Power: {value} (sai số Monte Carlo {mcse}) tại hiệu ứng nhỏ nhất đáng kể",
    ),
    "power_none": ("  Power: not measured", "  Power: chưa đo"),
    "control": (
        "  Negative control: {variable}. {reason}",
        "  Đối chứng âm: {variable}. {reason}",
    ),
    "control_none": (
        "  Negative control: none. {reason}",
        "  Đối chứng âm: không có. {reason}",
    ),
    "control_unset": ("  Negative control: not chosen", "  Đối chứng âm: chưa chọn"),
    "estimate": (
        "  On the exploration rows, adjusting for {covariates}: {value} [{low}, {high}], {n} rows",
        "  Trên các dòng khám phá, điều chỉnh theo {covariates}: {value} [{low}, {high}], {n} dòng",
    ),
    "no_estimate": (
        "  Exploration-row estimate: not computed",
        "  Ước lượng trên dòng khám phá: chưa tính",
    ),
    "nothing": ("nothing", "không gì"),
    "decisions": ("Decisions, each with its id:", "Các quyết định, mỗi quyết định có id:"),
    "decision": (
        "- {id}: {value}; decided by {by}; {status}; {editable}. {reason}",
        "- {id}: {value}; do {by} quyết; {status}; {editable}. {reason}",
    ),
    "editable": ("you can edit it", "bạn có thể sửa"),
    "not_editable": ("send it back with a reason to change it", "trả lại kèm lý do để đổi"),
    "uncertainties": (
        "Open uncertainties and limits, with the plan for each:",
        "Các bất định và giới hạn còn mở, kèm phương án cho từng cái:",
    ),
    "uncertainty": ("- {id}: {text}", "- {id}: {text}"),
    "plan_for": ("    Plan: {plan}", "    Phương án: {plan}"),
    "no_plan": ("    Plan: none yet", "    Phương án: chưa có"),
    "scope": ("What the lock fixes and what stays open:", "Khóa cố định gì và để mở gì:"),
    "fixed": ("  Fixed: {items}", "  Cố định: {items}"),
    "open": ("  Stays open: {items}", "  Còn mở: {items}"),
    "open_none": ("  Stays open: nothing", "  Còn mở: không gì"),
    "rows": ("  Rows: {text}", "  Các dòng: {text}"),
    "after": (
        "  After the lock the plan changes only if you reopen it or a departure is recorded.",
        "  Sau khi khóa, kế hoạch chỉ đổi khi bạn mở lại hoặc một sai lệch được ghi lại.",
    ),
    "changes": (
        "Changed since the last version you saw:",
        "Đã đổi so với bản bạn xem lần trước:",
    ),
    "change": (
        "- {id}: {before} -> {after} (by {by})",
        "- {id}: {before} -> {after} (do {by})",
    ),
    "change_added": ("- {id}: added: {after} (by {by})", "- {id}: thêm: {after} (do {by})"),
    "change_removed": ("- {id}: removed (was {before})", "- {id}: bỏ (trước là {before})"),
    "pending": (
        "Your edits the agent has not rebuilt yet:",
        "Các chỉnh sửa của bạn mà agent chưa dựng lại:",
    ),
    "pending_line": ("- {id}: {words}", "- {id}: {words}"),
    "how": (
        "You can approve all; edit a decision by naming its id and the new value; ask about an "
        "item; or send the plan back with a reason.",
        "Bạn có thể duyệt tất cả; sửa một quyết định bằng cách nêu id và giá trị mới; hỏi về một "
        "mục; hoặc trả kế hoạch lại kèm lý do.",
    ),
    "scope_exploration": (
        "which directions are tried on the exploration rows",
        "những hướng nào được thử trên các dòng khám phá",
    ),
    "fixed_hypotheses": ("the hypotheses", "các giả thuyết"),
    "fixed_methods": ("the methods", "các phương pháp"),
    "fixed_adjustment": ("the columns adjusted for", "các cột điều chỉnh"),
    "fixed_rows": ("the rows and their split", "các dòng và cách chia"),
    "fixed_rules": ("the decision rules", "các quy tắc quyết định"),
}


def say(key: str, language: str, **fields: object) -> str:
    """The text of ``key`` in ``language`` (``vi``, else English) with its ``fields``."""
    english, vietnamese = TEMPLATES[key]
    return (vietnamese if language == "vi" else english).format(**fields)
