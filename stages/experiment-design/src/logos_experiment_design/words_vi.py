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
from logos_experiment_design.checkpoints import DIRECTION
from logos_experiment_design.ledger import ROLE_BAR
from logos_experiment_design.timing import AFTER, BEFORE
from logos_experiment_design.tools.dag import NOT_PLACED
from logos_experiment_design.tools.lock import _SCOPE_DOES, _SCOPE_LABELS, LOCKS_FIRST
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

_SCOPE_VI = {
    "narrow": (
        "Khóa kế hoạch; chỉ thử câu hỏi của tôi",
        "Chỉ câu hỏi của bạn: không nhóm con, không biến thêm; ít phép kiểm nhất.",
    ),
    "wide": (
        "Khóa kế hoạch; thử thêm nhóm con",
        "Câu hỏi của bạn cộng các nhóm con và biến điều biến từ các cột của kế hoạch; nhiều "
        "phép kiểm hơn, hiệu chỉnh BH chặt hơn.",
    ),
    "free": (
        "Khóa kế hoạch; thử mọi hướng",
        "Mọi hướng hợp lý đến giới hạn của cây; nhiều phép kiểm nhất, hiệu chỉnh BH chặt nhất.",
    ),
}
_DIRECTION = {
    DIRECTION.decides: "Khóa kế hoạch và đồng ý hướng sẽ thử trên các dòng khám phá.",
    LOCKS_FIRST: (
        "Đồng ý là khóa kế hoạch: các giả thuyết, phương pháp, các cột điều chỉnh, các dòng và "
        "cách chia, cùng các quy tắc quyết định. Điều còn mở là những hướng sẽ thử trên các "
        "dòng khám phá, bạn chọn ở dưới. Sau khi khóa, kế hoạch chỉ đổi khi bạn mở lại khóa "
        "hoặc khi một sai lệch được ghi nhận."
    ),
    DIRECTION.why: "Agent chỉ thử các cách này trên các dòng khám phá; chưa có gì được xác nhận.",
    DIRECTION.if_approved: (
        "Kế hoạch được khóa. Agent chạy các lần thử và cho bạn xem điều tìm được. Sau đó bạn "
        "chọn kết quả nào, nếu có, để xác nhận trên các dòng niêm phong."
    ),
    DIRECTION.risk: "Một hướng bạn không muốn chỉ tốn một lượt thử, chưa phải một kết quả.",
    DIRECTION.otherwise: "Chưa có gì bắt đầu. Trả lời không và gõ điều cần đổi.",
    "Questions and approaches to try on the exploration rows:": (
        "Câu hỏi và cách tiếp cận sẽ thử trên các dòng khám phá:"
    ),
    "Main limits:": "Hạn chế chính:",
}


def _columns(text: str) -> str:
    """The columns a design adjusts for, as ``direction_words`` lists them."""
    if text == "nothing":
        return "không cột nào"
    names, more = text, ""
    if found := re.search(r" and (\d+) more$", text):
        names, more = text[: found.start()], f" và {found[1]} cột nữa"
    return names + more


_DIRECTION_ANCHORED = [
    (
        re.compile(
            r"^- (\w+)( \(primary\))?: (.+?); (.+?), adjusting for (.+?)"
            r"(?:, with (\d+) comparison designs?)?$",
            re.M,
        ),
        lambda m: (
            f"- {m[1]}{' (chính)' if m[2] else ''}: {m[3]}; {m[4]}, điều chỉnh theo "
            f"{_columns(m[5])}" + (f", kèm {m[6]} thiết kế so sánh" if m[6] else "")
        ),
    ),
    (re.compile(r"^- and (\d+) more questions$", re.M), lambda m: f"- và {m[1]} câu hỏi nữa"),
    (
        re.compile(
            r"^Rows: the exploration rows only(?: \((\d+) rows\))?; no confirmation row is read "
            r"and nothing is confirmed in this round\.$",
            re.M,
        ),
        lambda m: (
            "Dòng dữ liệu: chỉ các dòng khám phá"
            + (f" ({m[1]} dòng)" if m[1] else "")
            + "; không đọc dòng xác nhận nào và chưa xác nhận gì trong lượt này."
        ),
    ),
    (
        re.compile(r"^- and (\d+) more in the stage report$", re.M),
        lambda m: f"- và {m[1]} mục nữa trong báo cáo của bước này",
    ),
    (re.compile(r"^Agent's reading: ", re.M), lambda m: "Cách agent hiểu: "),
]
add_words(
    "vi",
    phrases={
        **{_SCOPE_LABELS[k]: vi[0] for k, vi in _SCOPE_VI.items()},
        **{
            f"{_SCOPE_LABELS[k]} (recommended)": f"{vi[0]} (khuyến nghị)"
            for k, vi in _SCOPE_VI.items()
        },
        **{_SCOPE_DOES[k]: vi[1] for k, vi in _SCOPE_VI.items()},
        **_DIRECTION,
        **_PHRASES,
    },
    anchored=[*_DIRECTION_ANCHORED, *_ANCHORED],
    headers={
        "Margin": "Mức tối thiểu",
        "Comparison": "So sánh",
        "Adjustment": "Điều chỉnh",
        "Neg. control": "Đối chứng âm",
        "Own question": "Câu hỏi riêng",
        "Kept design": "Thiết kế giữ",
        "Extra design": "Thiết kế thêm",
        "Try design": "Thử thiết kế",
        "Power": "Lực kiểm định",
        "Family": "Họ mô hình",
        "Prior look": "Đã xem trước",
        "Forecast": "Dự đoán",
        "Timing": "Thời điểm",
    },
)
