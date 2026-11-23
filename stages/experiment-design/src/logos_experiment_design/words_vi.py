"""The decided lines and gap texts this stage writes about the adjustment set, in Vietnamese.

Code writes each line in English with the hypothesis first (``H1: ...``); the gate shows it through
``CATALOGS["vi"].text`` when no rewrite of the gate passes. A pattern here matches the shape of one
line and keeps the names and numbers it carries; a reason that code builds from a fixed phrase is
translated by ``phrases``. Importing the module registers them.
"""

from __future__ import annotations

import re

from logos_engine.i18n import add_words

from logos_experiment_design import adjustment
from logos_experiment_design.ledger import ROLE_BAR
from logos_experiment_design.timing import AFTER, BEFORE
from logos_experiment_design.tools.dag import NOT_PLACED
from logos_experiment_design.tools.timing import UNKNOWN

_ROLES_VI = {
    "confounder": "yếu tố gây nhiễu",
    "precision": "tăng độ chính xác",
    "instrument-excluded": "công cụ, loại khỏi bộ",
    "mediator-excluded": "bước trung gian, loại khỏi bộ",
    "not-related": "không liên quan",
}


def _role(text: str) -> str:
    """``role: reason`` with the role in Vietnamese; the reason is the agent's own words."""
    role, _, reason = text.partition(": ")
    return f"{_ROLES_VI.get(role, role)}: {reason}" if reason else _ROLES_VI.get(text, text)


def _pattern(text: str) -> re.Pattern[str]:
    return re.compile(rf"^(?:- )?(?P<hid>\w+): {text}$", re.M)


_COMPLETE = _pattern(
    r"complete cases on the exploration rows: the main set reads (?P<used>\d+) of (?P<rows>\S+) "
    r"rows(?:; the designs beside it read (?P<beside>.*?))?"
    r"(?P<differ>\. They do not read the same rows: a row missing a covariate leaves that design "
    r"alone, so a difference between them may come from the rows)?\."
)


def _complete(m: re.Match[str]) -> str:
    beside = (m["beside"] or "").replace("no adjustment", "không điều chỉnh")
    out = (
        f"{m['hid']}: số dòng đủ dữ liệu ở phần khám phá: bộ chính dùng {m['used']} trên "
        f"{m['rows']} dòng"
    )
    if beside:
        out += f"; các thiết kế đặt cạnh nó dùng {beside}"
    if m["differ"]:
        return (
            out + ". Chúng không dùng cùng các dòng: dòng thiếu một biến điều chỉnh chỉ rời "
            "thiết kế đó, nên chênh lệch giữa chúng có thể đến từ các dòng"
        ) + "."
    return out + "."


def _after(m: re.Match[str]) -> str:
    return (
        f"{m['hid']}: {m['column']} bị loại khỏi bộ chính: {m['why']}. Một cột mà yếu tố nghiên "
        "cứu có thể đã làm thay đổi sẽ làm lệch tác động tổng; muốn đổi, hãy đặt nó trước yếu tố "
        "trong câu hỏi về thời điểm."
    )


def _collinear(m: re.Match[str]) -> str:
    return (
        f"{m['hid']}: {m['column']} bị loại khỏi bộ chính: nó đúng hoặc gần đúng là hàm tuyến "
        f"tính của {m['exposure']} và các cột còn lại của bộ (hệ số phóng đại phương sai "
        f"{m['vif']}, ở ngưỡng {m['cap']}), và nó nằm sau trong thẻ dữ liệu so với các cột mà nó "
        "sao chép. Muốn đổi, hãy loại một cột mà nó sao chép."
    )


def _carried(m: re.Match[str]) -> str:
    return (
        f"{m['hid']}: bộ chính là bộ bạn đã duyệt ở lần khóa trước "
        f"({m['columns'].replace('no column', 'không cột nào')}); agent không được hỏi để chọn lại."
    )


def _more(m: re.Match[str]) -> str:
    why = m["why"].replace("the agent gave it no role", "agent chưa gán vai trò cho nó")
    return (
        f"{m['hid']}: phép so sánh {m['name']} điều chỉnh theo {m['column']}, cột mà bộ chính "
        f"bỏ ra ({_role(why)})"
    )


def _less(m: re.Match[str]) -> str:
    return (
        f"{m['hid']}: bộ chính điều chỉnh theo {m['column']}, cột mà phép so sánh {m['name']} "
        "không dùng: dòng thời gian không xếp nó trước yếu tố"
    )


def _few(m: re.Match[str]) -> str:
    return (
        f"{m['hid']}: nhóm nhỏ hơn của yếu tố có khoảng {m['thin']} dòng đủ dữ liệu cho mỗi tham "
        f"số của chương trình chính, ít hơn {m['floor']}; bộ được giữ, ước lượng kém chính xác, "
        f"và kế hoạch thêm phép so sánh {m['name']}"
    )


def _order(m: re.Match[str]) -> str:
    return (
        f"- {m['key']}: {m['outcome']} xuất hiện khi nào so với {m['exposure']}, trong "
        f"{m['hids']}. {BEFORE} (trước): {m['outcome']} được ghi trước, rồi mới đến "
        f"{m['exposure']}; {AFTER} (sau): {m['outcome']} được ghi sau {m['exposure']} "
        f"({m['exposure']} có thể đã làm thay đổi {m['outcome']}); {UNKNOWN} (chưa rõ): bạn không "
        "thể nói. Nếu không ai xác nhận thứ tự này, kết luận nhiều nhất chỉ là một mối liên quan."
    )


_ANCHORED = [
    (
        re.compile(
            rf"^- (?P<key>\S+): when (?P<outcome>\S+) came, relative to (?P<exposure>\S+), in "
            rf"(?P<hids>[^.]+)\. {BEFORE}: (?P=outcome) was recorded first, then (?P=exposure); "
            rf"{AFTER}: (?P=outcome) was recorded after (?P=exposure) \((?P=exposure) could have "
            rf"changed it\); {UNKNOWN}: you cannot say\. If nobody confirms this order, the claim "
            r"stands as an association at most\.",
            re.M,
        ),
        _order,
    ),
    (_COMPLETE, _complete),
    (
        _pattern(
            r"(?P<column>\S+) is left out of the main set: (?P<why>.+?)\. A column the exposure "
            r"could have changed biases the total effect; to reverse, place it before the "
            r"exposure in the timing question\."
        ),
        _after,
    ),
    (
        _pattern(
            r"(?P<column>\S+) is left out of the main set: it is exactly or almost a linear "
            r"function of (?P<exposure>.+?) and the other columns of the set \(variance inflation "
            r"factor (?P<vif>\S+), at the cap (?P<cap>[^)]+)\), and it comes later in the data "
            r"card than the columns it copies\. To reverse, leave out a column it copies "
            r"instead\."
        ),
        _collinear,
    ),
    (
        _pattern(
            r"the main set is the one you approved at the lock of an earlier run "
            r"\((?P<columns>.*)\); the agent was not asked to choose again\."
        ),
        _carried,
    ),
    (
        _pattern(
            r"the comparison (?P<name>\w+) adjusts for (?P<column>\S+), which the main set leaves "
            r"out \((?P<why>.*)\)"
        ),
        _more,
    ),
    (
        _pattern(
            r"the main set adjusts for (?P<column>\S+), which the comparison (?P<name>\w+) does "
            r"not: the timeline does not place it before the exposure"
        ),
        _less,
    ),
    (
        # the gap text, which a line of the plan opens with its kind and field
        re.compile(
            r"(?:few_rows_per_parameter at \S+: )?(?P<hid>\w+): the smaller arm of the exposure "
            r"has about (?P<thin>[\d.]+) complete rows for each parameter of the main program, "
            r"fewer than (?P<floor>\d+); the set is kept, the estimate is imprecise, and the plan "
            r"adds the comparison (?P<name>\w+)"
        ),
        _few,
    ),
]

_PHRASES = {
    ROLE_BAR["mediator"]: (
        "bạn nói nó là bước nằm giữa yếu tố và kết quả, và điều chỉnh theo nó sẽ giữ cố định "
        "con đường đó và che mất một phần tác động"
    ),
    ROLE_BAR["collider"]: (
        "bạn nói nó chịu tác động của cả yếu tố và kết quả, và điều chỉnh theo nó sẽ mở ra một "
        "đường giữa hai bên không phải là quan hệ nhân quả"
    ),
    NOT_PLACED: "dòng thời gian chưa xác nhận rằng nó có trước yếu tố",
    adjustment.COPY_REASON: (
        "yếu tố là hàm tuyến tính của nó hoặc ngược lại trên các dòng khám phá (hệ số phóng đại "
        "phương sai ở ngưỡng), nên điều chỉnh theo nó làm mất chính phần biến thiên của yếu tố"
    ),
    "it is a key": "nó là khóa",
    "it is a near copy of the outcome": "nó gần như là bản sao của kết quả",
    "it is a copy of the exposure: ": "nó là bản sao của yếu tố: ",
    "it came after ": "nó xuất hiện sau ",
    "; adjusting for it would hide part of the effect": (
        "; điều chỉnh theo nó sẽ che mất một phần tác động"
    ),
}

add_words("vi", phrases=_PHRASES, anchored=_ANCHORED)
